"""Cross-OS LAN discovery (UDP 50550) and TCP worker server (50551)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

DISCOVERY_PORT = 50550
WORKER_PORT = 50551


def find_engine_binary(name: str = "engine_omp") -> Path | None:
    """Resolve a compiled C engine binary cross-platform using pathlib."""
    exe_name = f"{name}.exe" if sys.platform == "win32" else name
    repo_root = Path(__file__).resolve().parent.parent
    roots = [repo_root]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.insert(0, Path(meipass))
    candidates: list[Path] = []
    for root in roots:
        candidates.extend([
            root / "engine" / "build" / exe_name,
            root / "engine" / "build" / "Release" / exe_name,
            root / "engine" / "build" / "Debug" / exe_name,
            root / "build" / exe_name,
            root / "build" / "Release" / exe_name,
            root / "engine" / exe_name,
        ])
    for path in candidates:
        if path.is_file():
            return path
    found = shutil.which(exe_name)
    return Path(found) if found else None


def _run_local_engine(batch_text: str, binary: Path, timeout: float = 15.0) -> str:
    """Run a single planning batch through a local engine binary."""
    if not batch_text.rstrip().endswith("QUIT"):
        payload = batch_text.rstrip() + "\nQUIT\n"
    else:
        payload = batch_text

    proc = subprocess.run(
        [str(binary)],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"engine exited with code {proc.returncode}"
        raise RuntimeError(err)

    lines = []
    in_result = False
    for line in proc.stdout.splitlines():
        if line.startswith("READY "):
            continue
        if line.startswith("TIMING "):
            in_result = True
        if in_result:
            lines.append(line)
            if line.strip() == "END":
                break
    if not lines or lines[-1].strip() != "END":
        raise RuntimeError("incomplete engine output (missing TIMING..END)")
    return "\n".join(lines) + "\n"


def _handle_tcp_client(conn: socket.socket, binary: Path | None) -> None:
    """Handle one newline-delimited JSON request from the coordinator."""
    try:
        conn.settimeout(15.0)
        buf = bytearray()
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk:
                break

        raw = bytes(buf).decode("utf-8", errors="replace").strip()
        if not raw:
            return
        req = json.loads(raw.splitlines()[0])
        if req.get("cmd") != "PLAN":
            resp = {"ok": False, "error": f"unknown cmd: {req.get('cmd')}"}
        elif binary is None or not binary.is_file():
            resp = {"ok": False, "error": "engine_omp binary not found on worker"}
        else:
            batch = req.get("batch", "")
            stdout_text = _run_local_engine(batch, binary)
            resp = {"ok": True, "stdout": stdout_text}
    except json.JSONDecodeError as exc:
        resp = {"ok": False, "error": f"malformed JSON: {exc}"}
    except Exception as exc:
        resp = {"ok": False, "error": str(exc)}

    try:
        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    except OSError:
        pass
    finally:
        conn.close()


def _udp_responder(
    stop_event: threading.Event,
    discovery_port: int,
    worker_port: int,
) -> None:
    """Listen for UDP DISCOVER broadcasts and reply with worker metadata."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.settimeout(0.5)
    sock.bind(("", discovery_port))

    info = json.dumps({
        "host": socket.gethostname(),
        "os": "win32" if sys.platform == "win32" else "linux",
        "cores": os.cpu_count() or 1,
        "port": worker_port,
    }).encode("utf-8")

    try:
        while not stop_event.is_set():
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "DISCOVER":
                try:
                    sock.sendto(info, addr)
                except OSError:
                    pass
    finally:
        sock.close()


def run_worker(
    discovery_port: int = DISCOVERY_PORT,
    worker_port: int = WORKER_PORT,
    binary: Path | None = None,
    stop_event: threading.Event | None = None,
) -> None:
    """Run the UDP discovery responder and TCP worker server."""
    if binary is None:
        binary = find_engine_binary("engine_omp")
    if stop_event is None:
        stop_event = threading.Event()

    udp_thread = threading.Thread(
        target=_udp_responder,
        args=(stop_event, discovery_port, worker_port),
        daemon=True,
    )
    udp_thread.start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.settimeout(0.5)
    srv.bind(("", worker_port))
    srv.listen(16)

    print(
        f"[cluster] worker listening udp={discovery_port} tcp={worker_port} "
        f"binary={binary}",
        flush=True,
    )

    try:
        while not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=_handle_tcp_client,
                args=(conn, binary),
                daemon=True,
            ).start()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        srv.close()


def _local_ipv4_addrs() -> list[str]:
    """Return non-loopback local IPv4 addresses for multi-interface LAN broadcast."""
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


def discover_workers(
    timeout: float = 1.0,
    discovery_port: int = DISCOVERY_PORT,
    broadcast_addr: str = "255.255.255.255",
) -> list[dict[str, Any]]:
    """Broadcast UDP DISCOVER across all local IPv4 interfaces and collect worker replies."""
    payload = json.dumps({"type": "DISCOVER"}).encode("utf-8")
    workers: dict[tuple[str, int], dict[str, Any]] = {}
    sockets: list[socket.socket] = []

    def _make_bcast_sock(bind_ip: str = "") -> socket.socket | None:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.settimeout(0.15)
            if bind_ip:
                s.bind((bind_ip, 0))
            return s
        except OSError:
            return None

    # Default unbound socket + one bound per local IPv4 interface
    default_sock = _make_bcast_sock()
    if default_sock is not None:
        try:
            default_sock.sendto(payload, (broadcast_addr, discovery_port))
            sockets.append(default_sock)
        except OSError:
            default_sock.close()

    for ip in _local_ipv4_addrs():
        s = _make_bcast_sock(ip)
        if s is not None:
            sent = False
            subnet_bcast = ".".join(ip.split(".")[:3]) + ".255"
            for target in (broadcast_addr, subnet_bcast):
                try:
                    s.sendto(payload, (target, discovery_port))
                    sent = True
                except OSError:
                    pass
            if sent:
                sockets.append(s)
            else:
                s.close()

    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline and sockets:
            for sock in list(sockets):
                try:
                    data, addr = sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    continue
                try:
                    info = json.loads(data.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    continue
                port = int(info.get("port", WORKER_PORT))
                host_name = str(info.get("host") or addr[0])
                key = (host_name.lower(), port)
                entry = {
                    "ip": addr[0],
                    "port": port,
                    "host": host_name,
                    "os": info.get("os", "unknown"),
                    "cores": int(info.get("cores", 1)),
                }
                if key not in workers:
                    workers[key] = entry
                elif addr[0].startswith(("192.168.", "10.")) and not workers[key]["ip"].startswith(("192.168.", "10.")):
                    workers[key] = entry
    finally:
        for sock in sockets:
            sock.close()

    return list(workers.values())


def send_plan(
    host: str,
    port: int,
    batch_text: str,
    timeout: float = 15.0,
) -> str:
    """Send a PLAN batch over TCP to a worker and return its TIMING..END stdout."""
    req = json.dumps({"cmd": "PLAN", "batch": batch_text}) + "\n"
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(req.encode("utf-8"))
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            buf.extend(chunk)
            if b"\n" in chunk:
                break

    raw = bytes(buf).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError(f"empty response from worker {host}:{port}")
    resp = json.loads(raw.splitlines()[0])
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "worker returned error"))
    return str(resp["stdout"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel Warehouse LAN cluster worker")
    parser.add_argument("--worker", action="store_true", help="Run as TCP/UDP worker")
    parser.add_argument("--discover", action="store_true", help="Discover LAN workers")
    parser.add_argument("--udp-port", type=int, default=DISCOVERY_PORT)
    parser.add_argument("--tcp-port", type=int, default=WORKER_PORT)
    args = parser.parse_args()

    if args.worker:
        run_worker(discovery_port=args.udp_port, worker_port=args.tcp_port)
    elif args.discover:
        found = discover_workers(discovery_port=args.udp_port)
        print(json.dumps(found, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
