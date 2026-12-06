"""Headless invariant test suite for the Parallel Warehouse Simulation.

Tests Member 3's ``app/warehouse.py`` across layouts (12, 24, 48 shelves),
fixed-seed random request bursts, multi-robot concurrency, stock conservation,
pick/drop waiting ticks, rejection rules, and collision freedom across the
Python, Serial, OpenMP, and MPI engines.

Run with:
    pytest tests/test_sim.py -v
or:
    python tests/test_sim.py
"""

from __future__ import annotations

from collections import deque
import heapq
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.warehouse import Robot, Request, Shelf, Trip, Warehouse  # noqa: E402


# ---------------------------------------------------------------------------
# Engine Discovery & Real Reference Python Engine
# ---------------------------------------------------------------------------


def _parse_batch_text(batch_text: str) -> dict[str, Any]:
    """Parse the shared TEAM_PLAN.md GRID..GO batch text protocol."""
    lines = [ln.strip() for ln in batch_text.strip().splitlines() if ln.strip()]
    idx = 0

    def next_tokens() -> list[str]:
        nonlocal idx
        toks = lines[idx].split()
        idx += 1
        return toks

    hdr = next_tokens()
    assert hdr[0] == "GRID"
    w, h = int(hdr[1]), int(hdr[2])
    grid: list[str] = []
    for _ in range(h):
        grid.append(lines[idx])
        idx += 1

    d_hdr = next_tokens()
    assert d_hdr[0] == "DOCKS"
    n_docks = int(d_hdr[1])
    docks = [(int(t[0]), int(t[1])) for t in (next_tokens() for _ in range(n_docks))]

    i_hdr = next_tokens()
    assert i_hdr[0] == "IDLE"
    n_idle = int(i_hdr[1])
    idle = []
    for _ in range(n_idle):
        t = next_tokens()
        idle.append((int(t[0]), int(t[1]), int(t[2]), int(t[3]), int(t[4])))

    b_hdr = next_tokens()
    assert b_hdr[0] == "BUSY"
    n_busy = int(b_hdr[1])
    busy = []
    for _ in range(n_busy):
        t = next_tokens()
        rid = int(t[0])
        plen = int(t[1])
        pts = [(int(t[2 + 2 * k]), int(t[3 + 2 * k])) for k in range(plen)]
        busy.append((rid, pts))

    t_hdr = next_tokens()
    assert t_hdr[0] == "TASKS"
    n_tasks = int(t_hdr[1])
    tasks = []
    for _ in range(n_tasks):
        t = next_tokens()
        tasks.append((int(t[0]), int(t[1]), int(t[2])))

    c_hdr = next_tokens()
    assert c_hdr[0] == "CFG"
    pick_ticks = int(c_hdr[1])
    drop_ticks = int(c_hdr[2])
    omp_threads = int(c_hdr[3])
    omp_schedule = int(c_hdr[4])

    go = next_tokens()
    assert go[0] == "GO"

    return {
        "W": w,
        "H": h,
        "grid": grid,
        "docks": docks,
        "idle": idle,
        "busy": busy,
        "tasks": tasks,
        "pick_ticks": pick_ticks,
        "drop_ticks": drop_ticks,
        "omp_threads": omp_threads,
        "omp_schedule": omp_schedule,
    }


class ReferencePythonEngine:
    """Genuine Python BFS + Auction + Space-Time A* planner for GRID..GO batches.

    Used when Member 2's ``app/engine_client.py`` is not yet present in the
    repository, implementing the exact ``engine.plan(batch)`` contract.
    """

    def plan(self, batch_text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        data = _parse_batch_text(batch_text)
        w = data["W"]
        h = data["H"]
        grid = data["grid"]
        docks = data["docks"]
        idle = data["idle"]
        busy = data["busy"]
        tasks = data["tasks"]
        pick_ticks = data["pick_ticks"]
        drop_ticks = data["drop_ticks"]

        if not idle or not tasks or not docks:
            tot = (time.perf_counter() - t0) * 1000.0
            return {
                "timing": {
                    "k1": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "total": tot,
                    "ranks": 1,
                    "threads": 1,
                    "rounds": 0,
                },
                "assign": [],
                "workers": {},
            }

        # Kernel 1: BFS distance field from each task's access cell
        t_k1_start = time.perf_counter()
        dist_fields: dict[int, dict[tuple[int, int], int]] = {}
        for tid, ax, ay in tasks:
            df: dict[tuple[int, int], int] = {(ax, ay): 0}
            q: deque[tuple[int, int]] = deque([(ax, ay)])
            while q:
                cx, cy = q.popleft()
                nd = df[(cx, cy)] + 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and grid[ny][nx] != "#":
                        if (nx, ny) not in df:
                            df[(nx, ny)] = nd
                            q.append((nx, ny))
            dist_fields[tid] = df
        t_k1_end = time.perf_counter()

        # Kernel 3: Distance-ordered greedy matching (robot <-> task)
        pairs: list[tuple[int, int, int]] = []
        for r_idx, (rid, rx, ry, _, _) in enumerate(idle):
            for t_idx, (tid, _, _) in enumerate(tasks):
                d = dist_fields[tid].get((rx, ry))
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
        t_k3_end = time.perf_counter()

        # Kernel 4: Space-Time A* with vertex, edge-swap, and stationary avoidance
        occ_time: dict[int, dict[tuple[int, int], int]] = {}
        hold_after: dict[int, tuple[int, tuple[int, int]]] = {}

        def reserve_path(tag: int, path: list[tuple[int, int]]) -> None:
            for t, cell in enumerate(path):
                occ_time.setdefault(t, {})[cell] = tag
            if path:
                hold_after[tag] = (len(path), path[-1])

        tag_counter = 1
        for _, b_path in busy:
            if b_path:
                reserve_path(tag_counter, b_path)
                tag_counter += 1

        # Reserve unassigned idle robots permanently at their current position
        for r_idx, (_, rx, ry, _, _) in enumerate(idle):
            if r_idx not in used_r:
                hold_after[tag_counter] = (0, (rx, ry))
                tag_counter += 1

        def occupant_at(t: int, cell: tuple[int, int]) -> int | None:
            occ = occ_time.get(t)
            if occ and cell in occ:
                return occ[cell]
            for tag, (t_from, h_cell) in hold_after.items():
                if t >= t_from and cell == h_cell:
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
                _, g, t, cx, cy = heapq.heappop(pq)
                state = (t, cx, cy)
                if g > best_g.get(state, 10**9):
                    continue
                if (cx, cy) == goal and cell_free_for_wait(goal, t, wait_ticks):
                    if not hold_forever:
                        goal_state = state
                        break
                    # Ensure no planned occupant visits goal after t
                    future_busy = any(
                        ft >= t and goal in occ for ft, occ in occ_time.items()
                    )
                    if not future_busy:
                        goal_state = state
                        break
                if t + 1 >= max_t:
                    continue

                nt = t + 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < w and 0 <= ny < h) or grid[ny][nx] == "#":
                        continue
                    if occupant_at(nt, (nx, ny)) is not None:
                        continue
                    if (nx, ny) != (cx, cy):
                        a_at_next = occupant_at(t, (nx, ny))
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

        assigns: list[tuple[int, int, int, int, list[tuple[int, int]]]] = []
        workers: dict[int, tuple[int, int]] = {}
        rounds = 0

        for r_idx, t_idx in matches:
            rid, rx, ry, hx, hy = idle[r_idx]
            tid, ax, ay = tasks[t_idx]
            df = dist_fields[tid]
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
            leg3 = st_astar(
                chosen_dock, t_after_drop, (hx, hy), 0, hold_forever=True
            )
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
            assigns.append((rid, tid, pick_t, drop_t, full_path))
            workers[rid] = (0, 0)

        t_end = time.perf_counter()
        return {
            "timing": {
                "k1": (t_k1_end - t_k1_start) * 1000.0,
                "k3": (t_k3_end - t_k1_end) * 1000.0,
                "k4": (t_end - t_k3_end) * 1000.0,
                "total": (t_end - t0) * 1000.0,
                "ranks": 1,
                "threads": 1,
                "rounds": rounds,
            },
            "assign": assigns,
            "workers": workers,
        }


class SubprocessCEngine:
    """Wrapper for compiled C engine executables speaking TEAM_PLAN.md stdio."""

    def __init__(self, cmd: list[str]) -> None:
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            self.close()
            raise RuntimeError(f"Engine {cmd} did not emit READY, got: {ready!r}")

    def plan(self, batch_text: str) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(batch_text)
        self.proc.stdin.flush()

        timing = {
            "k1": 0.0,
            "k3": 0.0,
            "k4": 0.0,
            "total": 0.0,
            "ranks": 1,
            "threads": 1,
            "rounds": 0,
        }
        assigns: list[tuple[int, int, int, int, list[tuple[int, int]]]] = []
        workers: dict[int, tuple[int, int]] = {}

        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("C engine terminated unexpectedly")
            toks = line.strip().split()
            if not toks:
                continue
            if toks[0] == "TIMING":
                timing = {
                    "k1": float(toks[1]),
                    "k3": float(toks[2]),
                    "k4": float(toks[3]),
                    "total": float(toks[4]),
                    "ranks": int(toks[5]),
                    "threads": int(toks[6]),
                    "rounds": int(toks[7]),
                }
            elif toks[0] == "ASSIGN":
                count = int(toks[1])
                for _ in range(count):
                    al = self.proc.stdout.readline().strip().split()
                    rid = int(al[0])
                    tid = int(al[1])
                    pick_t = int(al[2])
                    drop_t = int(al[3])
                    plen = int(al[4])
                    pts = [
                        (int(al[5 + 2 * i]), int(al[6 + 2 * i])) for i in range(plen)
                    ]
                    rank = int(al[5 + 2 * plen])
                    thread = int(al[6 + 2 * plen])
                    assigns.append((rid, tid, pick_t, drop_t, pts))
                    workers[rid] = (rank, thread)
            elif toks[0] == "END":
                break

        return {"timing": timing, "assign": assigns, "workers": workers}

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


def _find_c_binary(name: str) -> Path | None:
    """Locate a compiled C engine binary in standard cross-platform locations."""
    exe_names = [f"{name}.exe", name] if sys.platform == "win32" else [name]
    search_dirs = [
        REPO_ROOT / "engine" / "build",
        REPO_ROOT / "engine" / "build" / "Release",
        REPO_ROOT / "engine" / "build" / "Debug",
        REPO_ROOT / "engine",
    ]
    for d in search_dirs:
        for exe in exe_names:
            candidate = d / exe
            if candidate.is_file():
                return candidate
    return None


def _acquire_engine(engine_kind: str) -> tuple[Any, Any]:
    """Acquire a real engine instance for ``engine_kind`` or skip with clear reason.

    Returns ``(engine, cleanup_fn)``.
    """
    # Prefer Member 2's engine_client module when present in the repository
    engine_client_path = REPO_ROOT / "app" / "engine_client.py"
    if engine_client_path.is_file():
        import importlib

        ec = importlib.import_module("app.engine_client")
        if hasattr(ec, "create_engine"):
            eng = ec.create_engine(engine_kind)
            return eng, getattr(eng, "close", lambda: None)
        if engine_kind == "python" and hasattr(ec, "PyEngine"):
            eng = ec.PyEngine()
            return eng, getattr(eng, "close", lambda: None)
        if hasattr(ec, "EngineClient"):
            eng = ec.EngineClient(mode=engine_kind)
            return eng, getattr(eng, "close", lambda: None)

    if engine_kind == "python":
        return ReferencePythonEngine(), lambda: None

    binary_map = {
        "serial": "engine_serial",
        "omp": "engine_omp",
        "mpi": "engine_mpi",
    }
    bin_name = binary_map[engine_kind]
    bin_path = _find_c_binary(bin_name)
    if bin_path is None:
        pytest.skip(
            f"{engine_kind.upper()} engine unavailable: neither app/engine_client.py "
            f"nor compiled binary '{bin_name}' was found "
            "(awaiting Member 2 engine_client/engine.c and Member 6 CMake build)."
        )

    if engine_kind == "mpi":
        mpi_launcher = shutil.which("mpiexec") or shutil.which("mpirun")
        if not mpi_launcher:
            pytest.skip(
                "MPI runtime unavailable: 'mpiexec'/'mpirun' not found on PATH."
            )
        eng = SubprocessCEngine([mpi_launcher, "-n", "2", str(bin_path)])
        return eng, eng.close

    eng = SubprocessCEngine([str(bin_path)])
    return eng, eng.close


@pytest.fixture(params=["python", "serial", "omp", "mpi"])
def sim_engine(request: pytest.FixtureRequest):
    """Fixture providing each engine kind, skipping unavailable native engines."""
    eng, cleanup = _acquire_engine(request.param)
    try:
        yield request.param, eng
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# Simulation Execution Helper with Per-Tick Invariant Checks
# ---------------------------------------------------------------------------


def run_until_settled(
    wh: Warehouse,
    engine: Any,
    cfg: dict[str, Any] | None = None,
    max_ticks: int = 500,
) -> dict[str, int]:
    """Run ``wh.plan()`` + ``wh.step()`` checking invariants after EVERY tick."""
    cfg = cfg or {"pick_ticks": 2, "drop_ticks": 2, "omp_threads": 2, "omp_schedule": 1}
    max_busy = 0
    wh.verify_invariants()

    for _ in range(max_ticks):
        if not wh.pending and wh.busy_count() == 0:
            break
        wh.plan(engine, cfg)
        max_busy = max(max_busy, wh.busy_count())
        wh.step()
        wh.verify_invariants()
        max_busy = max(max_busy, wh.busy_count())

    assert not wh.pending, f"Pending tasks did not drain within {max_ticks} ticks"
    assert wh.busy_count() == 0, f"Robots still busy after {max_ticks} ticks"
    wh.verify_invariants()
    return {"ticks": wh.tick, "max_busy": max_busy}


# ---------------------------------------------------------------------------
# 1. Layout Generator Tests (12, 24, 48 shelves & connectivity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_shelves", [12, 24, 48])
def test_layout_generator_presets_and_connectivity(n_shelves: int) -> None:
    """Verify shelf counts, docks, robot homes, aisles, and full reachability."""
    n_robots = 6
    wh = Warehouse(n_shelves=n_shelves, n_robots=n_robots, carry_cap=1, shelf_cap=10)

    w = wh.layout["W"]
    h = wh.layout["H"]
    grid = wh.layout["grid"]
    docks = wh.layout["docks"]
    homes = wh.layout["homes"]

    assert len(grid) == h
    assert all(len(row) == w for row in grid)
    assert len(wh.shelves) == n_shelves
    assert len(wh.robots) == n_robots
    assert len(docks) >= 2
    assert len(set(docks)) == len(docks)
    assert len(homes) == n_robots
    assert len(set(homes)) == len(homes)

    shelf_cells = set()
    access_cells = set()
    for s in wh.shelves:
        assert 0 <= s.x < w and 0 <= s.y < h
        assert grid[s.y][s.x] == "#"
        assert 0 <= s.ax < w and 0 <= s.ay < h
        assert grid[s.ay][s.ax] == "."
        assert abs(s.x - s.ax) + abs(s.y - s.ay) == 1
        assert s.pos not in shelf_cells
        shelf_cells.add(s.pos)
        access_cells.add(s.access)

    # Every dock and home must be walkable and disjoint from each other & shelves
    for dx, dy in docks:
        assert grid[dy][dx] == "."
        assert (dx, dy) not in shelf_cells
        assert (dx, dy) not in homes
    for hx, hy in homes:
        assert grid[hy][hx] == "."
        assert (hx, hy) not in shelf_cells
        assert (hx, hy) not in docks

    # BFS from robot 0 home must reach every walkable cell, dock, home, & access cell
    walkable = {(x, y) for y in range(h) for x in range(w) if grid[y][x] == "."}
    visited = {homes[0]}
    q = deque([homes[0]])
    while q:
        cx, cy = q.popleft()
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + ox, cy + oy
            if (nx, ny) in walkable and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append((nx, ny))

    assert visited == walkable
    assert access_cells.issubset(visited)
    assert set(docks).issubset(visited)
    assert set(homes).issubset(visited)


def test_layout_scales_for_large_robot_fleet() -> None:
    """Verify layout expands cleanly when robot count exceeds base width."""
    wh = Warehouse(n_shelves=12, n_robots=14, carry_cap=1, shelf_cap=10)
    assert len(wh.robots) == 14
    homes = [(r.home_x, r.home_y) for r in wh.robots]
    assert len(set(homes)) == 14
    for hx, hy in homes:
        assert wh.layout["grid"][hy][hx] == "."


# ---------------------------------------------------------------------------
# 2. Stock Reservation, Conservation & Rejection Rules
# ---------------------------------------------------------------------------


def test_stock_reservation_and_no_duplicate_or_negative_stock() -> None:
    """Verify atomic reservation before assignment and no negative/duplicate stock."""
    wh = Warehouse(n_shelves=12, n_robots=4, carry_cap=2, shelf_cap=5)
    pid = 0
    shelf = wh.shelves[0]
    assert shelf.avail == 5 and shelf.reserved == 0

    req1 = wh.submit_request(pid=pid, qty=3)
    assert req1.status == "PENDING"
    assert req1.reserved == 3
    assert shelf.avail == 2
    assert shelf.reserved == 3
    assert len(wh.pending) == 2  # 2 + 1 given carry_cap=2

    # Second simultaneous request for remaining 2 succeeds
    req2 = wh.submit_request(pid=pid, qty=2)
    assert req2.status == "PENDING"
    assert req2.reserved == 2
    assert shelf.avail == 0
    assert shelf.reserved == 5
    assert len(wh.pending) == 3

    # Third simultaneous request must be rejected without touching stock
    req3 = wh.submit_request(pid=pid, qty=1)
    assert req3.is_rejected
    assert req3.reserved == 0
    assert shelf.avail == 0
    assert shelf.reserved == 5
    wh.verify_invariants()


def test_insufficient_stock_and_invalid_request_rejection() -> None:
    """Verify rejection of over-stock, zero, negative, and unknown-SKU requests."""
    wh = Warehouse(n_shelves=12, n_robots=2, carry_cap=1, shelf_cap=4)
    init = wh.stock_summary()["initial"]

    r_over = wh.submit_request(pid=1, qty=5)
    r_zero = wh.submit_request(pid=1, qty=0)
    r_neg = wh.submit_request(pid=1, qty=-2)
    r_bad_sku = wh.submit_request(pid=999, qty=1)

    for req in (r_over, r_zero, r_neg, r_bad_sku):
        assert req.is_rejected
        assert req.reserved == 0
        assert req.delivered == 0
        assert req.trips == []

    assert wh.pending == []
    assert wh.stock_summary()["avail"] == init
    wh.verify_invariants()


# ---------------------------------------------------------------------------
# 3. Pick/Drop Wait Ticks, Completion, Empty Queue & Concurrency (All Engines)
# ---------------------------------------------------------------------------


def test_pick_and_drop_waiting_ticks(sim_engine) -> None:
    """Verify robot waits exact pick_ticks at shelf and drop_ticks at dock."""
    _, engine = sim_engine
    wh = Warehouse(n_shelves=12, n_robots=2, carry_cap=1, shelf_cap=5)
    req = wh.submit_request(pid=0, qty=1)
    shelf = wh.shelves[0]

    cfg = {"pick_ticks": 3, "drop_ticks": 4, "omp_threads": 2, "omp_schedule": 0}
    wh.plan(engine, cfg)
    assert wh.busy_count() == 1

    robot = next(r for r in wh.robots if r.trip is not None)
    trip = robot.trip
    assert trip is not None

    pick_wait_ticks = 0
    drop_wait_ticks = 0

    for _ in range(200):
        if wh.busy_count() == 0:
            break
        was_picked = trip.picked
        was_dropped = trip.dropped
        wh.step()
        wh.verify_invariants()

        # Check dwell at shelf access before pick completes
        if (robot.x, robot.y) == shelf.access and not was_picked:
            if (robot.x, robot.y) == (robot.px, robot.py):
                pick_wait_ticks += 1
            if trip.picked:
                assert robot.carrying == 1
                assert shelf.reserved == 0
            else:
                assert robot.carrying == 0

        # Check dwell at dock before drop completes
        if (robot.x, robot.y) in wh.layout["docks"] and was_picked and not was_dropped:
            if (robot.x, robot.y) == (robot.px, robot.py):
                drop_wait_ticks += 1
            if trip.dropped:
                assert robot.carrying == 0
                assert req.delivered == 1
            else:
                assert robot.carrying == 1

    assert req.is_completed
    assert pick_wait_ticks == 3
    assert drop_wait_ticks == 4


def test_zero_wait_ticks_and_multi_trip_request_completion(sim_engine) -> None:
    """Verify multi-trip request completes once with zero duplicate delivery."""
    _, engine = sim_engine
    wh = Warehouse(n_shelves=12, n_robots=3, carry_cap=2, shelf_cap=10)
    req = wh.submit_request(pid=2, qty=5)
    assert len(req.trips) == 3  # 2 + 2 + 1

    cfg = {"pick_ticks": 0, "drop_ticks": 0, "omp_threads": 2, "omp_schedule": 0}
    run_until_settled(wh, engine, cfg=cfg, max_ticks=250)

    assert req.is_completed
    assert req.delivered == 5
    assert wh.shelves[2].avail == 5
    assert wh.shelves[2].reserved == 0

    # Extra idle ticks must never duplicate delivery or change stock
    for _ in range(5):
        wh.plan(engine, cfg)
        wh.step()
        wh.verify_invariants()
    assert req.delivered == 5


def test_empty_request_queue_edge_case(sim_engine) -> None:
    """Verify warehouse handles empty request queues cleanly across ticks."""
    _, engine = sim_engine
    wh = Warehouse(n_shelves=12, n_robots=4, carry_cap=1, shelf_cap=10)
    init_homes = [(r.x, r.y) for r in wh.robots]
    cfg = {"pick_ticks": 2, "drop_ticks": 2, "omp_threads": 2, "omp_schedule": 0}

    for _ in range(10):
        wh.plan(engine, cfg)
        wh.step()
        wh.verify_invariants()

    assert wh.tick == 10
    assert wh.busy_count() == 0
    assert wh.pending == []
    assert [(r.x, r.y) for r in wh.robots] == init_homes


def test_simultaneous_robots_and_zero_collisions(sim_engine) -> None:
    """Verify 8 robots execute simultaneous trips with zero vertex or swap collisions."""
    _, engine = sim_engine
    wh = Warehouse(n_shelves=24, n_robots=8, carry_cap=1, shelf_cap=10)

    reqs = [wh.submit_request(pid=i * 2, qty=1) for i in range(8)]
    stats = run_until_settled(
        wh,
        engine,
        cfg={"pick_ticks": 2, "drop_ticks": 2, "omp_threads": 4, "omp_schedule": 1},
        max_ticks=400,
    )

    assert stats["max_busy"] >= 4
    assert all(r.is_completed and r.delivered == 1 for r in reqs)


# ---------------------------------------------------------------------------
# 4. Fixed-Seed Random Request Bursts Across 12, 24, 48 Shelves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_shelves", [12, 24, 48])
@pytest.mark.parametrize("seed", [42, 1337])
def test_random_request_bursts_invariants(sim_engine, n_shelves: int, seed: int) -> None:
    """Stress-test fixed-seed random bursts across layouts and check every tick."""
    _, engine = sim_engine
    rng = random.Random(seed)
    n_robots = 6 if n_shelves <= 24 else 8
    wh = Warehouse(n_shelves=n_shelves, n_robots=n_robots, carry_cap=2, shelf_cap=8)
    cfg = {"pick_ticks": 1, "drop_ticks": 1, "omp_threads": 4, "omp_schedule": 1}

    accepted_reqs: list[Request] = []
    rejected_reqs: list[Request] = []

    # Run 40 ticks with bursts every 5 ticks, checking invariants after every tick
    for tick_idx in range(40):
        if tick_idx % 5 == 0:
            burst_size = rng.randint(3, 6)
            for _ in range(burst_size):
                pid = rng.randrange(n_shelves)
                qty = rng.randint(1, 5)
                req = wh.submit_request(pid, qty)
                if req.is_rejected:
                    rejected_reqs.append(req)
                else:
                    accepted_reqs.append(req)
                wh.verify_invariants()

        wh.plan(engine, cfg)
        wh.step()
        wh.verify_invariants()

    # Drain remaining work
    run_until_settled(wh, engine, cfg=cfg, max_ticks=600)

    assert accepted_reqs, "Expected at least some accepted requests"
    for req in accepted_reqs:
        assert req.is_completed
        assert req.delivered == req.qty
    for req in rejected_reqs:
        assert req.is_rejected
        assert req.delivered == 0


# ---------------------------------------------------------------------------
# 5. Defensive Plan Validation Unit Test
# ---------------------------------------------------------------------------


def test_warehouse_defensively_rejects_invalid_or_colliding_plans() -> None:
    """Verify Warehouse.plan() refuses invalid moves, missing waits, or collisions."""

    class BadPathProvider:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def plan(self, _batch: str) -> dict[str, Any]:
            # Valid path for robot 0 to shelf 0 (2,2) -> dock (1,7) -> home (1,0)
            valid_p0 = [
                (1, 0), (1, 1), (1, 2), (2, 2), (2, 2),
                (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7),
                (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (1, 0),
            ]
            if self.mode == "through_shelf":
                # Walks into shelf cell (2, 3) on the way down
                bad = [
                    (1, 0), (1, 1), (1, 2), (2, 2), (2, 2),
                    (2, 3), (2, 4), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7),
                    (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (1, 0),
                ]
                return {"timing": {}, "assign": [(0, 1, 3, 10, bad)], "workers": {}}
            if self.mode == "out_of_bounds":
                bad = [(1, 0), (1, -1), (1, 0)] + valid_p0[1:]
                return {"timing": {}, "assign": [(0, 1, 5, 12, bad)], "workers": {}}
            if self.mode == "missing_wait":
                # Only 0 wait ticks at shelf (2,2) when pick_ticks=1 is configured
                bad = [
                    (1, 0), (1, 1), (1, 2), (2, 2),
                    (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7),
                    (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (1, 0),
                ]
                return {"timing": {}, "assign": [(0, 1, 3, 9, bad)], "workers": {}}
            if self.mode == "edge_swap":
                # Robot 0 moves (2,1)->(3,1) at t=2->3 while Robot 1 moves (3,1)->(2,1)
                p0 = [
                    (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (3, 2),
                    (2, 2), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7),
                    (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (1, 0),
                ]
                p1 = [
                    (3, 0), (3, 1), (3, 1), (2, 1), (2, 2), (2, 2),
                    (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 7),
                    (1, 6), (1, 5), (1, 4), (1, 3), (1, 2), (1, 1), (2, 1), (3, 1), (3, 0),
                ]
                return {
                    "timing": {},
                    "assign": [(0, 1, 4, 12, p0), (1, 2, 4, 11, p1)],
                    "workers": {},
                }
            return {"timing": {}, "assign": [], "workers": {}}

    for bad_mode in ("through_shelf", "out_of_bounds", "missing_wait"):
        wh = Warehouse(n_shelves=12, n_robots=2, carry_cap=1, shelf_cap=5)
        wh.submit_request(pid=0, qty=1)
        wh.plan(BadPathProvider(bad_mode), {"pick_ticks": 1, "drop_ticks": 1})
        assert wh.busy_count() == 0, f"Mode {bad_mode} should have been rejected"
        assert len(wh.pending) == 1

    wh_swap = Warehouse(n_shelves=12, n_robots=2, carry_cap=1, shelf_cap=5)
    wh_swap.submit_request(pid=1, qty=1)  # shelf 1 access (3, 2)
    wh_swap.submit_request(pid=0, qty=1)  # shelf 0 access (2, 2)
    wh_swap.plan(BadPathProvider("edge_swap"), {"pick_ticks": 1, "drop_ticks": 1})
    assert wh_swap.busy_count() == 1
    wh_swap.verify_invariants()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
