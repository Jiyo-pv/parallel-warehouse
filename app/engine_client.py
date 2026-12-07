"""Unified planning engine client: local C binaries, PyEngine fallback, and LAN cluster."""

from __future__ import annotations

import heapq
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app import cluster


def parse_batch(batch_text: str) -> dict[str, Any]:
    """Parse a GRID..GO protocol batch string into structured fields."""
    lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
    idx = 0
    data: dict[str, Any] = {
        "W": 0,
        "H": 0,
        "grid": [],
        "docks": [],
        "idle": [],
        "busy": [],
        "tasks": [],
        "pick_ticks": 2,
        "drop_ticks": 1,
        "omp_threads": 1,
        "omp_schedule": "static",
    }
    while idx < len(lines):
        parts = lines[idx].split()
        tok = parts[0]
        idx += 1
        if tok == "GRID":
            w, h = int(parts[1]), int(parts[2])
            data["W"], data["H"] = w, h
            data["grid"] = lines[idx : idx + h]
            idx += h
        elif tok == "DOCKS":
            n = int(parts[1])
            for _ in range(n):
                x, y = map(int, lines[idx].split())
                data["docks"].append((x, y))
                idx += 1
        elif tok == "IDLE":
            n = int(parts[1])
            for _ in range(n):
                rid, x, y, hx, hy = map(int, lines[idx].split())
                data["idle"].append((rid, x, y, hx, hy))
                idx += 1
        elif tok == "BUSY":
            n = int(parts[1])
            for _ in range(n):
                vals = list(map(int, lines[idx].split()))
                rid, plen = vals[0], vals[1]
                pts = [(vals[2 + 2 * j], vals[3 + 2 * j]) for j in range(plen)]
                data["busy"].append((rid, pts))
                idx += 1
        elif tok == "TASKS":
            n = int(parts[1])
            for _ in range(n):
                tid, ax, ay = map(int, lines[idx].split())
                data["tasks"].append((tid, ax, ay))
                idx += 1
        elif tok == "CFG":
            data["pick_ticks"] = int(parts[1])
            data["drop_ticks"] = int(parts[2])
            data["omp_threads"] = int(parts[3])
            data["omp_schedule"] = parts[4]
        elif tok in ("GO", "QUIT"):
            break
    return data


def format_batch(data: dict[str, Any]) -> str:
    """Serialize structured batch fields back into GRID..GO protocol text."""
    out = [f"GRID {data['W']} {data['H']}"]
    out.extend(data["grid"])
    out.append(f"DOCKS {len(data['docks'])}")
    out.extend(f"{x} {y}" for x, y in data["docks"])
    out.append(f"IDLE {len(data['idle'])}")
    out.extend(f"{rid} {x} {y} {hx} {hy}" for rid, x, y, hx, hy in data["idle"])
    out.append(f"BUSY {len(data['busy'])}")
    for rid, pts in data["busy"]:
        coords = " ".join(f"{x} {y}" for x, y in pts)
        out.append(f"{rid} {len(pts)}" + (f" {coords}" if coords else ""))
    out.append(f"TASKS {len(data['tasks'])}")
    out.extend(f"{tid} {ax} {ay}" for tid, ax, ay in data["tasks"])
    out.append(
        f"CFG {data['pick_ticks']} {data['drop_ticks']} "
        f"{data['omp_threads']} {data['omp_schedule']}"
    )
    out.append("GO")
    return "\n".join(out) + "\n"


def parse_engine_output(stdout_text: str) -> dict[str, Any]:
    """Parse TIMING..END engine output into the spec section 4 return dict."""
    timing = {
        "k1": 0.0,
        "k3": 0.0,
        "k4": 0.0,
        "total": 0.0,
        "ranks": 1,
        "threads": 1,
        "rounds": 0,
    }
    assign: list[tuple[int, int, int, int, list[tuple[int, int]]]] = []
    workers: dict[int, tuple[int, int]] = {}

    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    idx = 0
    while idx < len(lines):
        parts = lines[idx].split()
        tok = parts[0]
        idx += 1
        if tok == "TIMING":
            timing = {
                "k1": float(parts[1]),
                "k3": float(parts[2]),
                "k4": float(parts[3]),
                "total": float(parts[4]),
                "ranks": int(parts[5]),
                "threads": int(parts[6]),
                "rounds": int(parts[7]),
            }
        elif tok == "ASSIGN":
            count = int(parts[1])
            for _ in range(count):
                vals = list(map(int, lines[idx].split()))
                idx += 1
                rid, tid, pick_t, drop_t, plen = vals[:5]
                pts = [(vals[5 + 2 * j], vals[6 + 2 * j]) for j in range(plen)]
                mpi_rank, omp_thread = vals[5 + 2 * plen], vals[6 + 2 * plen]
                assign.append((rid, tid, pick_t, drop_t, pts))
                workers[rid] = (mpi_rank, omp_thread)
        elif tok == "END":
            break

    return {"timing": timing, "assign": assign, "workers": workers}


class PyEngine:
    """Pure-Python fallback implementing BFS + greedy assignment + A*."""

    def _bfs(self, grid: list[str], w: int, h: int, start: tuple[int, int]) -> dict[tuple[int, int], int]:
        dist: dict[tuple[int, int], int] = {start: 0}
        q: deque[tuple[int, int]] = deque([start])
        while q:
            x, y = q.popleft()
            d = dist[(x, y)] + 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h and grid[ny][nx] == "." and (nx, ny) not in dist:
                    dist[(nx, ny)] = d
                    q.append((nx, ny))
        return dist

    def _astar(
        self,
        grid: list[str],
        w: int,
        h: int,
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[tuple[int, int]]:
        if start == goal:
            return [start]
        pq: list[tuple[int, int, tuple[int, int]]] = [(abs(start[0] - goal[0]) + abs(start[1] - goal[1]), 0, start)]
        came_from: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        g_score: dict[tuple[int, int], int] = {start: 0}
        while pq:
            _, g, cur = heapq.heappop(pq)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = came_from[cur]
                path.reverse()
                return path
            if g > g_score.get(cur, 10**9):
                continue
            cx, cy = cur
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                nxt = (nx, ny)
                if 0 <= nx < w and 0 <= ny < h and grid[ny][nx] == ".":
                    ng = g + 1
                    if ng < g_score.get(nxt, 10**9):
                        g_score[nxt] = ng
                        came_from[nxt] = cur
                        f = ng + abs(nx - goal[0]) + abs(ny - goal[1])
                        heapq.heappush(pq, (f, ng, nxt))
        return []

    def plan(self, batch: str | dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = parse_batch(batch) if isinstance(batch, str) else batch
        w, h = data["W"], data["H"]
        grid = data["grid"]
        docks = data["docks"]
        idle = data["idle"]
        busy = data["busy"]
        tasks = data["tasks"]
        pick_ticks = data["pick_ticks"]
        drop_ticks = data["drop_ticks"]

        if not idle or not tasks or not docks:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "timing": {
                    "k1": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "total": total_ms,
                    "ranks": 1,
                    "threads": 1,
                    "rounds": 0,
                },
                "assign": [],
                "workers": {},
            }

        t_k1_0 = time.perf_counter()
        task_dists = {tid: self._bfs(grid, w, h, (ax, ay)) for tid, ax, ay in tasks}
        k1_ms = (time.perf_counter() - t_k1_0) * 1000.0

        t_k3_0 = time.perf_counter()
        pairs: list[tuple[int, int, int]] = []
        for r_idx, (rid, rx, ry, _, _) in enumerate(idle):
            for t_idx, (tid, _, _) in enumerate(tasks):
                d = task_dists[tid].get((rx, ry))
                if d is not None:
                    pairs.append((d, r_idx, t_idx))
        pairs.sort()
        used_r: set[int] = set()
        used_t: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, r_idx, t_idx in pairs:
            if r_idx not in used_r and t_idx not in used_t:
                used_r.add(r_idx)
                used_t.add(t_idx)
                matches.append((r_idx, t_idx))
        k3_ms = (time.perf_counter() - t_k3_0) * 1000.0

        t_k4_0 = time.perf_counter()
        occ_time: dict[int, dict[tuple[int, int], int]] = {}
        hold_after: dict[int, tuple[int, tuple[int, int]]] = {}

        def reserve_path(tag: int, path: list[tuple[int, int]]) -> None:
            for t_idx_cell, cell in enumerate(path):
                occ_time.setdefault(t_idx_cell, {})[cell] = tag
            if path:
                hold_after[tag] = (len(path), path[-1])

        tag_counter = 1
        for _, b_path in busy:
            if b_path:
                reserve_path(tag_counter, b_path)
                tag_counter += 1

        for r_idx, (_, rx, ry, _, _) in enumerate(idle):
            if r_idx not in used_r:
                hold_after[tag_counter] = (0, (rx, ry))
                tag_counter += 1

        def occupant_at(t_step: int, cell: tuple[int, int]) -> int | None:
            occ = occ_time.get(t_step)
            if occ and cell in occ:
                return occ[cell]
            for tag, (t_from, h_cell) in hold_after.items():
                if t_step >= t_from and cell == h_cell:
                    return tag
            return None

        def cell_free_for_wait(cell: tuple[int, int], t_start: int, wait_n: int) -> bool:
            for off in range(wait_n + 1):
                if occupant_at(t_start + off, cell) is not None:
                    return False
            return True

        def st_astar(
            start: tuple[int, int],
            t_start: int,
            goal: tuple[int, int],
            wait_ticks: int,
            hold_forever: bool = False,
            max_t: int = 300,
        ) -> list[tuple[int, int]] | None:
            pq: list[tuple[int, int, int, int, int]] = []
            h0 = abs(start[0] - goal[0]) + abs(start[1] - goal[1])
            heapq.heappush(pq, (h0, 0, t_start, start[0], start[1]))
            parent: dict[tuple[int, int, int], tuple[int, int, int] | None] = {
                (t_start, start[0], start[1]): None
            }
            best_g: dict[tuple[int, int, int], int] = {(t_start, start[0], start[1]): 0}

            goal_state: tuple[int, int, int] | None = None
            while pq:
                _, g, t_cur, cx, cy = heapq.heappop(pq)
                state = (t_cur, cx, cy)
                if g > best_g.get(state, 10**9):
                    continue
                if (cx, cy) == goal and cell_free_for_wait(goal, t_cur, wait_ticks):
                    if not hold_forever:
                        goal_state = state
                        break
                    future_busy = any(
                        ft >= t_cur and goal in occ for ft, occ in occ_time.items()
                    )
                    if not future_busy:
                        goal_state = state
                        break
                if t_cur + 1 >= max_t:
                    continue

                nt = t_cur + 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < w and 0 <= ny < h) or grid[ny][nx] == "#":
                        continue
                    if occupant_at(nt, (nx, ny)) is not None:
                        continue
                    if (nx, ny) != (cx, cy):
                        a_at_next = occupant_at(t_cur, (nx, ny))
                        if a_at_next is not None and occupant_at(nt, (cx, cy)) == a_at_next:
                            continue
                    nstate = (nt, nx, ny)
                    ng = g + 1
                    if ng < best_g.get(nstate, 10**9):
                        best_g[nstate] = ng
                        parent[nstate] = state
                        nh = abs(nx - goal[0]) + abs(ny - goal[1])
                        heapq.heappush(pq, (ng + nh, ng, nt, nx, ny))

            if goal_state is None:
                return None
            rev: list[tuple[int, int]] = []
            cur: tuple[int, int, int] | None = goal_state
            while cur is not None:
                rev.append((cur[1], cur[2]))
                cur = parent[cur]
            rev.reverse()
            return rev

        assign: list[tuple[int, int, int, int, list[tuple[int, int]]]] = []
        workers: dict[int, tuple[int, int]] = {}
        rounds = 1
        for r_idx, t_idx in matches:
            rid, rx, ry, hx, hy = idle[r_idx]
            tid, ax, ay = tasks[t_idx]
            df = task_dists[tid]
            sorted_docks = sorted(docks, key=lambda d: df.get(d, 10**9))

            leg1 = st_astar((rx, ry), 0, (ax, ay), pick_ticks)
            if leg1 is None:
                rounds += 1
                continue

            pick_t = len(leg1) - 1
            t_after_pick = pick_t + pick_ticks

            chosen_dock = None
            leg2 = None
            for dock in sorted_docks:
                leg2 = st_astar((ax, ay), t_after_pick, dock, drop_ticks)
                if leg2 is not None:
                    chosen_dock = dock
                    break
            if leg2 is None or chosen_dock is None:
                rounds += 1
                continue

            drop_t = t_after_pick + (len(leg2) - 1)
            t_after_drop = drop_t + drop_ticks
            leg3 = st_astar(chosen_dock, t_after_drop, (hx, hy), 0, hold_forever=True)
            if leg3 is None:
                rounds += 1
                continue

            full_path = (
                list(leg1)
                + [(ax, ay)] * pick_ticks
                + list(leg2[1:])
                + [chosen_dock] * drop_ticks
                + list(leg3[1:])
            )
            reserve_path(tag_counter, full_path)
            tag_counter += 1
            assign.append((rid, tid, pick_t, drop_t, full_path))
            workers[rid] = (0, 0)
        k4_ms = (time.perf_counter() - t_k4_0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "timing": {
                "k1": k1_ms,
                "k3": k3_ms,
                "k4": k4_ms,
                "total": total_ms,
                "ranks": 1,
                "threads": 1,
                "rounds": rounds,
            },
            "assign": assign,
            "workers": workers,
        }

    def close(self) -> None:
        pass


class EngineClient:
    """Unified client for local C engines, PyEngine fallback, and remote LAN workers."""

    def __init__(
        self,
        mode: str = "auto",
        ranks: int = 1,
        remote_workers: list[dict[str, Any]] | None = None,
    ) -> None:
        self.mode = mode
        self.ranks = max(1, ranks)
        self.remote_workers = remote_workers or []
        self._proc: subprocess.Popen[str] | None = None
        self._py = PyEngine()
        self.backend_name = "py"
        self.binary: Path | None = None

        if mode == "cluster" and self.remote_workers:
            self.backend_name = "cluster"
        elif mode in ("auto", "omp", "mpi", "serial"):
            order = (
                ["engine_omp", "engine_serial"]
                if mode == "auto"
                else [f"engine_{mode}"]
            )
            for name in order:
                found = cluster.find_engine_binary(name)
                if found is not None:
                    self.binary = found
                    self.backend_name = name
                    break

    def _ensure_proc(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        assert self.binary is not None
        cmd = [str(self.binary)]
        if self.backend_name == "engine_mpi" and self.ranks > 1:
            mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
            if mpirun:
                cmd = [mpirun, "-n", str(self.ranks), str(self.binary)]

        import os
        env = os.environ.copy()
        env.setdefault("OMP_PROC_BIND", "true")
        env.setdefault("OMP_PLACES", "cores")
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        ready = self._proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            raise RuntimeError(f"engine failed to start: {ready!r}")
        return self._proc

    def _plan_local_c(self, batch_text: str) -> dict[str, Any]:
        proc = self._ensure_proc()
        assert proc.stdin is not None and proc.stdout is not None
        if not batch_text.endswith("\n"):
            batch_text += "\n"
        proc.stdin.write(batch_text)
        proc.stdin.flush()

        lines: list[str] = []
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("engine process terminated unexpectedly")
            lines.append(line)
            if line.strip() == "END":
                break
        return parse_engine_output("".join(lines))

    def _plan_cluster(self, batch_text: str) -> dict[str, Any]:
        data = parse_batch(batch_text)
        n_nodes = len(self.remote_workers)
        if n_nodes == 0:
            return self._py.plan(data)

        idle = data["idle"]
        tasks = data["tasks"]
        if not idle or not tasks:
            return self._py.plan(data)

        sub_batches: list[tuple[int, dict[str, Any], str]] = []
        for idx, worker in enumerate(self.remote_workers):
            sub_idle = idle[idx::n_nodes]
            sub_tasks = tasks[idx::n_nodes]
            if not sub_idle or not sub_tasks:
                continue
            sub_data = dict(data)
            sub_data["idle"] = sub_idle
            sub_data["tasks"] = sub_tasks
            sub_batches.append((idx, worker, format_batch(sub_data)))

        if not sub_batches:
            return self._py.plan(data)

        merged_assign: list[tuple[int, int, int, int, list[tuple[int, int]]]] = []
        merged_workers: dict[int, tuple[int, int]] = {}
        k1_max = k3_max = k4_max = total_max = 0.0
        total_threads = 0
        rounds_max = 0

        def _call(item: tuple[int, dict[str, Any], str]) -> tuple[int, dict[str, Any]]:
            node_idx, w_info, b_text = item
            out = cluster.send_plan(w_info["ip"], int(w_info["port"]), b_text)
            return node_idx, parse_engine_output(out)

        with ThreadPoolExecutor(max_workers=len(sub_batches)) as pool:
            for node_idx, res in pool.map(_call, sub_batches):
                t = res["timing"]
                k1_max = max(k1_max, t["k1"])
                k3_max = max(k3_max, t["k3"])
                k4_max = max(k4_max, t["k4"])
                total_max = max(total_max, t["total"])
                total_threads += t["threads"]
                rounds_max = max(rounds_max, t["rounds"])
                merged_assign.extend(res["assign"])
                for rid, (_, omp_thread) in res["workers"].items():
                    merged_workers[rid] = (node_idx, omp_thread)

        return {
            "timing": {
                "k1": k1_max,
                "k3": k3_max,
                "k4": k4_max,
                "total": total_max,
                "ranks": len(sub_batches),
                "threads": total_threads or 1,
                "rounds": rounds_max,
            },
            "assign": merged_assign,
            "workers": merged_workers,
        }

    def plan(self, batch: str | dict[str, Any]) -> dict[str, Any]:
        batch_text = batch if isinstance(batch, str) else format_batch(batch)
        if self.backend_name == "cluster":
            try:
                return self._plan_cluster(batch_text)
            except Exception:
                return self._py.plan(batch_text)
        if self.binary is not None:
            try:
                return self._plan_local_c(batch_text)
            except Exception:
                self.close()
                self.binary = None
                self.backend_name = "py"
                return self._py.plan(batch_text)
        return self._py.plan(batch_text)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin and self._proc.poll() is None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def __del__(self) -> None:
        self.close()
