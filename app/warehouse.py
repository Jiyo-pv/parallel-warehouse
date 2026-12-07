"""Core warehouse layout generator, state model, and simulation rules.

This module implements Member 3's deliverables for the Parallel Warehouse
Simulation project:
- Cross-platform warehouse layout generation for 12, 24, and 48 shelves
  (plus general shelf counts) with guaranteed reachable aisles, drop zones,
  and robot home bays.
- Core domain classes: ``Shelf``, ``Request``, ``Trip``, ``Robot``, and
  ``Warehouse``.
- Strict enforcement of simulation invariants: atomic stock reservation prior
  to task dispatch, zero negative/duplicate stock, exact stock conservation,
  pick/drop waiting ticks, boundary/shelf collision prevention, and vertex
  plus edge-swap collision prevention.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any


OMP_SCHEDULE_MAP: dict[str, int] = {
    "static": 0,
    "dynamic": 1,
    "guided": 2,
}


class Shelf:
    """Represents a storage shelf with grid position, access cell, and stock.

    Attributes:
        id: Unique 0-based shelf identifier.
        x: Grid x-coordinate of the shelf obstacle cell (``'#'``).
        y: Grid y-coordinate of the shelf obstacle cell (``'#'``).
        ax: Grid x-coordinate of the walkable adjacent access cell (``'.'``).
        ay: Grid y-coordinate of the walkable adjacent access cell (``'.'``).
        pid: Product/SKU identifier stored on this shelf.
        capacity: Maximum stock capacity of the shelf.
        avail: Unreserved stock currently available for new requests.
        reserved: Stock reserved for accepted trips not yet picked from shelf.
    """

    def __init__(
        self,
        id: int,
        x: int,
        y: int,
        ax: int,
        ay: int,
        pid: int,
        capacity: int,
        avail: int | None = None,
    ) -> None:
        if capacity < 0:
            raise ValueError(f"Shelf capacity must be non-negative, got {capacity}")
        initial_avail = capacity if avail is None else avail
        if initial_avail < 0 or initial_avail > capacity:
            raise ValueError(
                f"Shelf initial avail must be in [0, {capacity}], got {initial_avail}"
            )
        self.id = int(id)
        self.x = int(x)
        self.y = int(y)
        self.ax = int(ax)
        self.ay = int(ay)
        self.pid = int(pid)
        self.capacity = int(capacity)
        self.avail = int(initial_avail)
        self.reserved = 0

    @property
    def pos(self) -> tuple[int, int]:
        """Return the ``(x, y)`` shelf cell coordinates."""
        return (self.x, self.y)

    @property
    def access(self) -> tuple[int, int]:
        """Return the ``(ax, ay)`` walkable shelf access cell coordinates."""
        return (self.ax, self.ay)

    @property
    def total_stock(self) -> int:
        """Return total stock currently physically on the shelf."""
        return self.avail + self.reserved

    def reserve(self, qty: int) -> None:
        """Atomically reserve ``qty`` units from ``avail`` into ``reserved``."""
        if qty <= 0:
            raise ValueError(f"Reserve quantity must be positive, got {qty}")
        if qty > self.avail:
            raise ValueError(
                f"Cannot reserve {qty} on shelf {self.id}: only {self.avail} available"
            )
        self.avail -= qty
        self.reserved += qty

    def release(self, qty: int) -> None:
        """Release ``qty`` reserved units back to ``avail``."""
        if qty <= 0:
            raise ValueError(f"Release quantity must be positive, got {qty}")
        if qty > self.reserved:
            raise ValueError(
                f"Cannot release {qty} on shelf {self.id}: only {self.reserved} reserved"
            )
        self.reserved -= qty
        self.avail += qty

    def pick(self, qty: int) -> None:
        """Consume ``qty`` reserved units when a robot completes picking."""
        if qty <= 0:
            raise ValueError(f"Pick quantity must be positive, got {qty}")
        if qty > self.reserved:
            raise ValueError(
                f"Cannot pick {qty} on shelf {self.id}: only {self.reserved} reserved"
            )
        self.reserved -= qty


class Request:
    """Represents a customer order request and its fulfillment lifecycle.

    Status transitions:
        - ``"REJECTED"``: Invalid product/quantity or insufficient stock.
        - ``"PENDING"``: Accepted and stock reserved; trips awaiting assignment.
        - ``"IN_PROGRESS"``: At least one trip assigned to a robot.
        - ``"COMPLETED"``: Exact ``qty`` delivered to drop zone(s).
    """

    def __init__(
        self,
        id: int,
        pid: int,
        qty: int,
        created_tick: int = 0,
    ) -> None:
        self.id = int(id)
        self.pid = int(pid)
        self.qty = int(qty)
        self.reserved = 0
        self.delivered = 0
        self.status = "PENDING"
        self.created_tick = int(created_tick)
        self.completed_tick: int | None = None
        self.reason = ""
        self.trips: list[Trip] = []

    @property
    def is_completed(self) -> bool:
        """Return True if the request has been completely delivered."""
        return self.status == "COMPLETED"

    @property
    def is_rejected(self) -> bool:
        """Return True if the request was rejected."""
        return self.status == "REJECTED"


class Trip:
    """Represents a single robot pick-and-deliver trip for a request chunk."""

    def __init__(
        self,
        id: int,
        request_id: int,
        pid: int,
        shelf_id: int,
        qty: int,
        access_x: int,
        access_y: int,
    ) -> None:
        if qty <= 0:
            raise ValueError(f"Trip quantity must be positive, got {qty}")
        self.id = int(id)
        self.request_id = int(request_id)
        self.pid = int(pid)
        self.shelf_id = int(shelf_id)
        self.qty = int(qty)
        self.access_x = int(access_x)
        self.access_y = int(access_y)

        self.robot_id: int | None = None
        self.path: list[tuple[int, int]] = []
        self.pickT = -1
        self.dropT = -1
        self.pick_ticks = 0
        self.drop_ticks = 0

        self.picked = False
        self.dropped = False
        self.completed = False
        self.status = "PENDING"


class Robot:
    """Represents an autonomous warehouse robot and its motion/task state.

    Exposes the interface fields expected by the UI, DB, and engine layers:
    ``id``, ``x``, ``y``, ``px``, ``py``, ``trip``, ``carrying``, ``k``,
    ``pickT``, ``dropT``, ``cpu_rank``, ``cpu_thread``.
    """

    def __init__(
        self,
        id: int,
        x: int,
        y: int,
        home_x: int | None = None,
        home_y: int | None = None,
    ) -> None:
        self.id = int(id)
        self.x = int(x)
        self.y = int(y)
        self.px = int(x)
        self.py = int(y)
        self.home_x = int(x if home_x is None else home_x)
        self.home_y = int(y if home_y is None else home_y)

        self.trip: Trip | None = None
        self.carrying = 0
        self.k = 0
        self.pickT = -1
        self.dropT = -1
        self.cpu_rank = 0
        self.cpu_thread = 0

    @property
    def is_idle(self) -> bool:
        """Return True when the robot has no active trip."""
        return self.trip is None

    @property
    def pos(self) -> tuple[int, int]:
        """Return the robot's current ``(x, y)`` position."""
        return (self.x, self.y)


def _choose_block_geometry(n_shelves: int) -> tuple[int, int, int]:
    """Return ``(n_blocks, n_islands, island_width)`` for ``n_shelves``.

    Produces balanced warehouse layouts for standard presets (12, 24, 48)
    and scales cleanly for any positive shelf count.
    """
    if n_shelves <= 12:
        # 1 double-row block * 2 islands * 3 shelves = 12 capacity
        return (1, 2, 3)
    if n_shelves <= 24:
        # 2 double-row blocks * 2 islands * 3 shelves = 24 capacity
        return (2, 2, 3)
    if n_shelves <= 48:
        # 3 double-row blocks * 2 islands * 4 shelves = 48 capacity
        return (3, 2, 4)

    n_islands = 2
    island_w = 4
    per_block = 2 * n_islands * island_w
    n_blocks = math.ceil(n_shelves / per_block)
    return (n_blocks, n_islands, island_w)


def generate_warehouse_layout(n_shelves: int, n_robots: int) -> dict[str, Any]:
    """Generate a connected warehouse layout with shelves, aisles, docks, and homes.

    Layout geometry:
    - Row ``y = 0`` hosts robot home cells spaced by 2 columns so parked robots
      never block corridors or shelf access lanes.
    - Rows ``y = 1, 2`` form a 2-cell-wide upper cross-aisle.
    - Each double-row shelf block ``b`` places shelves at ``y = 3 + 4*b``
      (accessed from ``y - 1``) and ``y = 4 + 4*b`` (accessed from ``y + 1``),
      separated horizontally by 2-cell-wide vertical aisles and vertically by
      2-cell-wide horizontal aisles. Every shelf therefore has a unique,
      dedicated walkable access cell.
    - Row ``y = H - 1`` hosts evenly spaced drop zones (docks).

    Args:
        n_shelves: Number of shelves to place (supports 12, 24, 48, and general > 0).
        n_robots: Number of robots requiring unique home cells.

    Returns:
        Dictionary containing ``W``, ``H``, ``grid``, ``docks``, ``homes``,
        and ``shelf_specs`` (list of ``(sx, sy, ax, ay)``).
    """
    if n_shelves <= 0:
        raise ValueError(f"n_shelves must be positive, got {n_shelves}")
    if n_robots <= 0:
        raise ValueError(f"n_robots must be positive, got {n_robots}")

    n_blocks, n_islands, island_w = _choose_block_geometry(n_shelves)
    aisle_w = 2

    base_w = aisle_w + n_islands * (island_w + aisle_w)
    # Ensure sufficient width along y = 0 for 2-spaced robot home cells
    w = max(base_w, 2 * n_robots + 2)
    h = 3 + n_blocks * 4 + 1

    cells = [["." for _ in range(w)] for _ in range(h)]
    shelf_specs: list[tuple[int, int, int, int]] = []

    for b in range(n_blocks):
        top_y = 3 + 4 * b
        bot_y = 4 + 4 * b
        for row_y, acc_y in ((top_y, top_y - 1), (bot_y, bot_y + 1)):
            for isl in range(n_islands):
                start_x = aisle_w + isl * (island_w + aisle_w)
                for dx in range(island_w):
                    if len(shelf_specs) >= n_shelves:
                        break
                    sx = start_x + dx
                    cells[row_y][sx] = "#"
                    shelf_specs.append((sx, row_y, sx, acc_y))
                if len(shelf_specs) >= n_shelves:
                    break
            if len(shelf_specs) >= n_shelves:
                break
        if len(shelf_specs) >= n_shelves:
            break

    # Place robot home cells on y = 0 spaced by 2 columns
    homes: list[tuple[int, int]] = [(1 + 2 * r, 0) for r in range(n_robots)]

    # Place drop zones (docks) evenly along bottom row y = H - 1
    n_docks = max(2, min(6, max(2, n_shelves // 6), w - 2))
    dock_y = h - 1
    docks: list[tuple[int, int]] = []
    if n_docks == 1:
        docks.append((w // 2, dock_y))
    else:
        for i in range(n_docks):
            dx = round(1 + i * (w - 3) / (n_docks - 1))
            while (dx, dock_y) in docks:
                dx += 1
            docks.append((dx, dock_y))

    grid = ["".join(row) for row in cells]
    _validate_layout_connectivity(w, h, grid, docks, homes, shelf_specs)

    return {
        "W": w,
        "H": h,
        "grid": grid,
        "docks": docks,
        "homes": homes,
        "shelf_specs": shelf_specs,
    }


def _validate_layout_connectivity(
    w: int,
    h: int,
    grid: list[str],
    docks: list[tuple[int, int]],
    homes: list[tuple[int, int]],
    shelf_specs: list[tuple[int, int, int, int]],
) -> None:
    """Verify all walkable cells, docks, homes, and shelf access cells connect."""
    walkable_cells: set[tuple[int, int]] = {
        (x, y) for y in range(h) for x in range(w) if grid[y][x] == "."
    }
    if not walkable_cells:
        raise ValueError("Layout has no walkable cells")

    for sx, sy, ax, ay in shelf_specs:
        if grid[sy][sx] != "#":
            raise ValueError(f"Shelf at {(sx, sy)} is not marked '#'")
        if (ax, ay) not in walkable_cells:
            raise ValueError(f"Shelf access cell {(ax, ay)} is not walkable")
        if abs(sx - ax) + abs(sy - ay) != 1:
            raise ValueError(f"Shelf access cell {(ax, ay)} is not adjacent to {(sx, sy)}")

    for dx, dy in docks:
        if (dx, dy) not in walkable_cells:
            raise ValueError(f"Dock {(dx, dy)} is not walkable")
    for hx, hy in homes:
        if (hx, hy) not in walkable_cells:
            raise ValueError(f"Robot home {(hx, hy)} is not walkable")

    start = homes[0]
    visited = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        cx, cy = q.popleft()
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + ox, cy + oy
            if (nx, ny) in walkable_cells and (nx, ny) not in visited:
                visited.add((nx, ny))
                q.append((nx, ny))

    if visited != walkable_cells:
        unreachable = len(walkable_cells) - len(visited)
        raise ValueError(f"Layout contains {unreachable} unreachable walkable cells")


def _normalize_omp_schedule(sched: Any) -> int:
    """Convert schedule name or integer into C kernel ``OmpScheduleKind`` integer."""
    if isinstance(sched, int):
        return sched if sched in (0, 1, 2) else 0
    if isinstance(sched, str):
        key = sched.strip().lower()
        if key in OMP_SCHEDULE_MAP:
            return OMP_SCHEDULE_MAP[key]
        try:
            val = int(key)
            return val if val in (0, 1, 2) else 0
        except ValueError:
            return 0
    return 0


class Warehouse:
    """Manages warehouse layout, inventory, robots, requests, and simulation ticks.

    Exposes the shared project interface:
    ``.layout``, ``.products``, ``.shelves``, ``.robots``, ``.requests``,
    ``.pending``, ``.tick``, ``.last_timing``, ``.submit_request()``,
    ``.plan()``, ``.step()``, and ``.busy_count()``.
    """

    def __init__(
        self,
        n_shelves: int = 24,
        n_robots: int = 4,
        carry_cap: int = 1,
        shelf_cap: int = 20,
    ) -> None:
        if n_shelves <= 0:
            raise ValueError(f"n_shelves must be positive, got {n_shelves}")
        if n_robots <= 0:
            raise ValueError(f"n_robots must be positive, got {n_robots}")
        if carry_cap <= 0:
            raise ValueError(f"carry_cap must be positive, got {carry_cap}")
        if shelf_cap < 0:
            raise ValueError(f"shelf_cap must be non-negative, got {shelf_cap}")

        self.n_shelves = int(n_shelves)
        self.n_robots = int(n_robots)
        self.carry_cap = int(carry_cap)
        self.shelf_cap = int(shelf_cap)

        raw_layout = generate_warehouse_layout(self.n_shelves, self.n_robots)
        self.layout: dict[str, Any] = {
            "W": raw_layout["W"],
            "H": raw_layout["H"],
            "grid": raw_layout["grid"],
            "docks": raw_layout["docks"],
            "homes": raw_layout["homes"],
        }
        self._dock_set: set[tuple[int, int]] = set(raw_layout["docks"])

        self.shelves: list[Shelf] = []
        self.products: dict[int, dict[str, Any]] = {}
        self._pid_to_shelves: dict[int, list[Shelf]] = {}

        for idx, (sx, sy, ax, ay) in enumerate(raw_layout["shelf_specs"]):
            pid = idx
            shelf = Shelf(
                id=idx,
                x=sx,
                y=sy,
                ax=ax,
                ay=ay,
                pid=pid,
                capacity=self.shelf_cap,
            )
            self.shelves.append(shelf)
            self._pid_to_shelves.setdefault(pid, []).append(shelf)
            self.products[pid] = {
                "id": pid,
                "name": f"SKU-{pid:03d}",
                "shelf_ids": [idx],
            }

        self.robots: list[Robot] = [
            Robot(id=r_idx, x=hx, y=hy, home_x=hx, home_y=hy)
            for r_idx, (hx, hy) in enumerate(raw_layout["homes"])
        ]

        self.requests: list[Request] = []
        self.pending: list[Trip] = []
        self.tick = 0
        self.last_timing: dict[str, Any] = {
            "k1": 0.0,
            "k3": 0.0,
            "k4": 0.0,
            "total": 0.0,
            "ranks": 1,
            "threads": 1,
            "rounds": 0,
        }

        self._next_request_id = 1
        self._next_trip_id = 1
        self.initial_total_stock = sum(s.total_stock for s in self.shelves)
        self.initial_stock_by_pid: dict[int, int] = {
            pid: sum(s.total_stock for s in shelves)
            for pid, shelves in self._pid_to_shelves.items()
        }

    def available_stock(self, pid: int | None = None) -> int:
        """Return currently unreserved available stock globally or for ``pid``."""
        if pid is None:
            return sum(s.avail for s in self.shelves)
        return sum(s.avail for s in self._pid_to_shelves.get(pid, ()))

    def stock_summary(self) -> dict[str, int]:
        """Return exact inventory breakdown across shelves, robots, and orders."""
        avail = sum(s.avail for s in self.shelves)
        reserved = sum(s.reserved for s in self.shelves)
        carrying = sum(r.carrying for r in self.robots)
        delivered = sum(req.delivered for req in self.requests)
        return {
            "avail": avail,
            "reserved": reserved,
            "carrying": carrying,
            "delivered": delivered,
            "total": avail + reserved + carrying + delivered,
            "initial": self.initial_total_stock,
        }

    def submit_request(self, pid: int, qty: int) -> Request:
        """Submit a customer request, reserving stock atomically or rejecting.

        Stock is reserved before creating any ``Trip`` tasks so simultaneous
        requests cannot double-book inventory or drive stock negative.
        """
        req = Request(
            id=self._next_request_id,
            pid=pid,
            qty=qty,
            created_tick=self.tick,
        )
        self._next_request_id += 1
        self.requests.append(req)

        if qty <= 0:
            req.status = "REJECTED"
            req.reason = "invalid_quantity"
            return req

        shelves = self._pid_to_shelves.get(pid)
        if not shelves:
            req.status = "REJECTED"
            req.reason = "invalid_product"
            return req

        total_avail = sum(s.avail for s in shelves)
        if total_avail < qty:
            req.status = "REJECTED"
            req.reason = "insufficient_stock"
            return req

        # Reserve stock across matching shelves before creating pending trips
        remaining = qty
        for shelf in shelves:
            if remaining == 0:
                break
            take = min(remaining, shelf.avail)
            if take <= 0:
                continue
            shelf.reserve(take)
            req.reserved += take
            remaining -= take

            chunk_rem = take
            while chunk_rem > 0:
                chunk = min(chunk_rem, self.carry_cap)
                trip = Trip(
                    id=self._next_trip_id,
                    request_id=req.id,
                    pid=pid,
                    shelf_id=shelf.id,
                    qty=chunk,
                    access_x=shelf.ax,
                    access_y=shelf.ay,
                )
                self._next_trip_id += 1
                req.trips.append(trip)
                self.pending.append(trip)
                chunk_rem -= chunk

        return req

    def build_batch_dict(self, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build a structured planning batch dictionary for the current tick."""
        cfg = cfg or {}
        pick_ticks = max(0, int(cfg.get("pick_ticks", 2)))
        drop_ticks = max(0, int(cfg.get("drop_ticks", 1)))
        omp_threads = max(1, int(cfg.get("omp_threads", 1)))
        omp_schedule = _normalize_omp_schedule(cfg.get("omp_schedule", 0))

        only_robot_id = cfg.get("only_robot_id")
        idle = [
            (r.id, r.x, r.y, r.home_x, r.home_y)
            for r in self.robots
            if r.trip is None and (only_robot_id is None or r.id == int(only_robot_id))
        ]
        busy = [
            (r.id, r.trip.path[r.k:])
            for r in self.robots
            if r.trip is not None
        ]
        tasks = [
            (t.id, t.access_x, t.access_y)
            for t in self.pending
        ]

        return {
            "W": self.layout["W"],
            "H": self.layout["H"],
            "grid": list(self.layout["grid"]),
            "docks": list(self.layout["docks"]),
            "idle": idle,
            "busy": busy,
            "tasks": tasks,
            "cfg": {
                "pick_ticks": pick_ticks,
                "drop_ticks": drop_ticks,
                "omp_threads": omp_threads,
                "omp_schedule": omp_schedule,
            },
        }

    def build_batch_text(self, cfg: dict[str, Any] | None = None) -> str:
        """Serialize the current planning state into the shared GRID..GO protocol."""
        b = self.build_batch_dict(cfg)
        lines: list[str] = [f"GRID {b['W']} {b['H']}"]
        lines.extend(b["grid"])

        lines.append(f"DOCKS {len(b['docks'])}")
        for dx, dy in b["docks"]:
            lines.append(f"{dx} {dy}")

        lines.append(f"IDLE {len(b['idle'])}")
        for rid, rx, ry, hx, hy in b["idle"]:
            lines.append(f"{rid} {rx} {ry} {hx} {hy}")

        lines.append(f"BUSY {len(b['busy'])}")
        for rid, rem_path in b["busy"]:
            coords = " ".join(f"{px} {py}" for px, py in rem_path)
            lines.append(f"{rid} {len(rem_path)} {coords}".rstrip())

        lines.append(f"TASKS {len(b['tasks'])}")
        for tid, ax, ay in b["tasks"]:
            lines.append(f"{tid} {ax} {ay}")

        c = b["cfg"]
        lines.append(
            f"CFG {c['pick_ticks']} {c['drop_ticks']} "
            f"{c['omp_threads']} {c['omp_schedule']}"
        )
        lines.append("GO")
        return "\n".join(lines) + "\n"

    def _is_walkable(self, x: int, y: int) -> bool:
        """Return True when ``(x, y)`` is inside warehouse bounds and not a wall."""
        w = self.layout["W"]
        h = self.layout["H"]
        if x < 0 or x >= w or y < 0 or y >= h:
            return False
        return self.layout["grid"][y][x] != "#"

    def _validate_candidate_path(
        self,
        robot: Robot,
        trip: Trip,
        path: list[tuple[int, int]],
        pick_t: int,
        drop_t: int,
        pick_ticks: int,
        drop_ticks: int,
    ) -> bool:
        """Validate path bounds, step continuity, wait ticks, and endpoints."""
        if not path:
            return False
        if path[0] != (robot.x, robot.y):
            return False
        if path[-1] != (robot.home_x, robot.home_y):
            return False

        for idx, (px, py) in enumerate(path):
            if not self._is_walkable(px, py):
                return False
            if idx > 0:
                ox, oy = path[idx - 1]
                if abs(px - ox) + abs(py - oy) > 1:
                    return False

        if pick_t < 0 or pick_t + pick_ticks >= len(path):
            return False
        for w in range(pick_ticks + 1):
            if path[pick_t + w] != (trip.access_x, trip.access_y):
                return False

        if drop_t < pick_t + pick_ticks or drop_t + drop_ticks >= len(path):
            return False
        drop_cell = path[drop_t]
        if drop_cell not in self._dock_set:
            return False
        for w in range(drop_ticks + 1):
            if path[drop_t + w] != drop_cell:
                return False

        return True

    def _path_conflicts(
        self,
        path: list[tuple[int, int]],
        committed_paths: list[list[tuple[int, int]]],
        stationary_cells: set[tuple[int, int]],
    ) -> bool:
        """Check vertex, edge-swap, and stationary-robot conflicts."""
        for cell in path:
            if cell in stationary_cells:
                return True

        for other in committed_paths:
            max_t = max(len(path), len(other))
            for t in range(max_t):
                cur_a = path[t] if t < len(path) else path[-1]
                cur_b = other[t] if t < len(other) else other[-1]
                if cur_a == cur_b:
                    return True
                if t > 0:
                    prev_a = path[t - 1] if t - 1 < len(path) else path[-1]
                    prev_b = other[t - 1] if t - 1 < len(other) else other[-1]
                    if cur_a == prev_b and cur_b == prev_a and cur_a != prev_a:
                        return True
        return False

    def plan(self, engine: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run the planning engine and commit valid, collision-free robot trips."""
        cfg = cfg or {}
        pick_ticks = max(0, int(cfg.get("pick_ticks", 2)))
        drop_ticks = max(0, int(cfg.get("drop_ticks", 1)))
        omp_threads = max(1, int(cfg.get("omp_threads", 1)))

        # Allow dropped-and-returning robots to take new pending tasks immediately
        # without walking all the way back home first.
        only_robot_id = cfg.get("only_robot_id")
        saved_returning: dict[int, tuple[Trip, int, int, int]] = {}
        idle_at_home = [r for r in self.robots if r.trip is None]
        if only_robot_id is not None:
            for r in self.robots:
                if r.id == int(only_robot_id) and r.trip is not None and r.trip.dropped and r.carrying == 0:
                    saved_returning[r.id] = (r.trip, r.k, r.pickT, r.dropT)
                    r.trip = None
                    r.k = 0
                    r.pickT = -1
                    r.dropT = -1
                    break
        else:
            needed = max(0, len(self.pending) - len(idle_at_home))
            if needed > 0:
                for r in self.robots:
                    if needed <= 0:
                        break
                    if r.trip is not None and r.trip.dropped and r.carrying == 0:
                        saved_returning[r.id] = (r.trip, r.k, r.pickT, r.dropT)
                        r.trip = None
                        r.k = 0
                        r.pickT = -1
                        r.dropT = -1
                        needed -= 1

        idle_robots = [
            r for r in self.robots
            if r.trip is None and (only_robot_id is None or r.id == int(only_robot_id))
        ]
        if not idle_robots or not self.pending:
            self.last_timing = {
                "k1": 0.0,
                "k3": 0.0,
                "k4": 0.0,
                "total": 0.0,
                "ranks": 1,
                "threads": omp_threads,
                "rounds": 0,
            }
            return {"timing": self.last_timing, "assign": [], "workers": {}}

        batch_text = self.build_batch_text(cfg)
        result = engine.plan(batch_text)

        timing = result.get("timing")
        if isinstance(timing, dict):
            self.last_timing = {
                "k1": float(timing.get("k1", 0.0)),
                "k3": float(timing.get("k3", 0.0)),
                "k4": float(timing.get("k4", 0.0)),
                "total": float(timing.get("total", 0.0)),
                "ranks": int(timing.get("ranks", 1)),
                "threads": int(timing.get("threads", omp_threads)),
                "rounds": int(timing.get("rounds", 0)),
            }

        workers = result.get("workers", {}) or {}
        raw_assigns = result.get("assign", []) or []

        robots_by_id = {r.id: r for r in self.robots}
        pending_by_id = {t.id: t for t in self.pending}
        req_by_id = {req.id: req for req in self.requests}

        committed_paths: list[list[tuple[int, int]]] = [
            list(r.trip.path[r.k:]) for r in self.robots if r.trip is not None
        ]

        # First pass: validate candidate assignments and track which robots stay idle
        accepted: list[tuple[Robot, Trip, int, int, list[tuple[int, int]]]] = []
        used_robots: set[int] = set()
        used_tasks: set[int] = set()

        for entry in raw_assigns:
            robot_id, task_id, pick_t, drop_t, raw_path = entry
            robot_id = int(robot_id)
            task_id = int(task_id)
            pick_t = int(pick_t)
            drop_t = int(drop_t)

            if robot_id in used_robots or task_id in used_tasks:
                continue
            robot = robots_by_id.get(robot_id)
            trip = pending_by_id.get(task_id)
            if robot is None or trip is None or robot.trip is not None or (only_robot_id is not None and robot.id != int(only_robot_id)):
                continue

            path = [(int(p[0]), int(p[1])) for p in raw_path]
            if not self._validate_candidate_path(
                robot, trip, path, pick_t, drop_t, pick_ticks, drop_ticks
            ):
                continue

            if self._path_conflicts(path, committed_paths, set()):
                continue

            used_robots.add(robot_id)
            used_tasks.add(task_id)
            committed_paths.append(path)
            accepted.append((robot, trip, pick_t, drop_t, path))

        # Second pass: ensure accepted paths do not cross any truly stationary idle robot
        while True:
            assigned_ids = {item[0].id for item in accepted}
            stationary_cells = {
                (r.x, r.y)
                for r in self.robots
                if r.trip is None and r.id not in assigned_ids
            }
            filtered = [
                item
                for item in accepted
                if not any(cell in stationary_cells for cell in item[4])
            ]
            if len(filtered) == len(accepted):
                break
            accepted = filtered

        final_accepted = accepted

        # Restore any returning robot that was not reassigned, and ensure
        # newly accepted paths do not conflict with restored return paths.
        if saved_returning:
            reassigned_ids = {item[0].id for item in final_accepted}
            restored_paths: list[list[tuple[int, int]]] = []
            for rid, (old_trip, old_k, old_pt, old_dt) in saved_returning.items():
                rb = robots_by_id[rid]
                if rid in reassigned_ids:
                    old_trip.completed = True
                    old_trip.status = "COMPLETED"
                else:
                    rb.trip = old_trip
                    rb.k = old_k
                    rb.pickT = old_pt
                    rb.dropT = old_dt
                    restored_paths.append(list(old_trip.path[old_k:]))
            if restored_paths:
                final_accepted = [
                    item
                    for item in final_accepted
                    if not self._path_conflicts(item[4], restored_paths, set())
                ]
                still_reassigned = {item[0].id for item in final_accepted}
                for rid, (old_trip, old_k, old_pt, old_dt) in saved_returning.items():
                    if rid in reassigned_ids and rid not in still_reassigned:
                        rb = robots_by_id[rid]
                        rb.trip = old_trip
                        rb.k = old_k
                        rb.pickT = old_pt
                        rb.dropT = old_dt

        accepted_robot_ids = {robot.id for robot, _, _, _, _ in final_accepted}
        core_load: dict[tuple[int, int], int] = {}
        for r in self.robots:
            if r.trip is not None and r.id not in accepted_robot_ids:
                key = (r.cpu_rank, r.cpu_thread)
                core_load[key] = core_load.get(key, 0) + 1

        accepted_task_ids: set[int] = set()
        for robot, trip, pick_t, drop_t, path in final_accepted:
            trip.robot_id = robot.id
            trip.path = path
            trip.pickT = pick_t
            trip.dropT = drop_t
            trip.pick_ticks = pick_ticks
            trip.drop_ticks = drop_ticks
            trip.status = "ASSIGNED"

            robot.trip = trip
            robot.k = 0
            robot.pickT = pick_t
            robot.dropT = drop_t
            worker_info = workers.get(robot.id, workers.get(str(robot.id), (0, 0)))
            rank = int(worker_info[0])
            thread = int(worker_info[1])
            if omp_threads > 1:
                if thread < 0 or thread >= omp_threads or core_load.get((rank, thread), 0) > 0:
                    free_c = next(
                        (c for c in range(omp_threads) if core_load.get((rank, c), 0) == 0),
                        None,
                    )
                    if free_c is not None:
                        thread = free_c
                    else:
                        thread = min(
                            range(omp_threads),
                            key=lambda c: core_load.get((rank, c), 0),
                        )
                workers[robot.id] = (rank, thread)
            core_load[(rank, thread)] = core_load.get((rank, thread), 0) + 1
            robot.cpu_rank = rank
            robot.cpu_thread = thread

            req = req_by_id.get(trip.request_id)
            if req is not None and req.status == "PENDING":
                req.status = "IN_PROGRESS"

            accepted_task_ids.add(trip.id)

        if accepted_task_ids:
            self.pending = [t for t in self.pending if t.id not in accepted_task_ids]

        return result

    def _complete_pick_if_ready(self, robot: Robot, shelves_by_id: dict[int, Shelf]) -> None:
        """Execute shelf pick once pick waiting ticks complete."""
        trip = robot.trip
        if trip is None or trip.picked:
            return
        if robot.k == robot.pickT + trip.pick_ticks:
            if (robot.x, robot.y) != (trip.access_x, trip.access_y):
                raise RuntimeError(
                    f"Robot {robot.id} pick mismatch at {(robot.x, robot.y)}, "
                    f"expected {(trip.access_x, trip.access_y)}"
                )
            shelf = shelves_by_id[trip.shelf_id]
            shelf.pick(trip.qty)
            robot.carrying += trip.qty
            trip.picked = True
            trip.status = "PICKED"

    def _complete_drop_if_ready(
        self, robot: Robot, req_by_id: dict[int, Request]
    ) -> None:
        """Execute dock drop-off once drop waiting ticks complete."""
        trip = robot.trip
        if trip is None or not trip.picked or trip.dropped:
            return
        if robot.k == robot.dropT + trip.drop_ticks:
            if (robot.x, robot.y) not in self._dock_set:
                raise RuntimeError(
                    f"Robot {robot.id} drop mismatch at {(robot.x, robot.y)}, not a dock"
                )
            if robot.carrying < trip.qty:
                raise RuntimeError(
                    f"Robot {robot.id} carrying {robot.carrying} < trip qty {trip.qty}"
                )
            robot.carrying -= trip.qty
            trip.dropped = True
            trip.status = "DROPPED"

            req = req_by_id[trip.request_id]
            if req.delivered + trip.qty > req.qty:
                raise RuntimeError(
                    f"Duplicate/over-delivery detected on request {req.id}"
                )
            req.delivered += trip.qty
            if req.delivered == req.qty:
                req.status = "COMPLETED"
                req.completed_tick = self.tick

    def step(self) -> None:
        """Advance the simulation by exactly one tick and enforce all invariants."""
        self.tick += 1
        shelves_by_id = {s.id: s for s in self.shelves}
        req_by_id = {req.id: req for req in self.requests}

        for r in self.robots:
            r.px = r.x
            r.py = r.y
            # Handle degenerate 0-wait trip already starting on pick/drop cell
            if r.trip is not None:
                self._complete_pick_if_ready(r, shelves_by_id)
                self._complete_drop_if_ready(r, req_by_id)

        next_positions: dict[int, tuple[int, int]] = {}
        next_k: dict[int, int] = {}

        for r in self.robots:
            if r.trip is None:
                next_positions[r.id] = (r.x, r.y)
                next_k[r.id] = 0
                continue
            if r.k + 1 < len(r.trip.path):
                nk = r.k + 1
                nx, ny = r.trip.path[nk]
            else:
                nk = r.k
                nx, ny = r.x, r.y
            if not self._is_walkable(nx, ny):
                raise RuntimeError(
                    f"Robot {r.id} attempted invalid move to {(nx, ny)} at tick {self.tick}"
                )
            if abs(nx - r.px) + abs(ny - r.py) > 1:
                raise RuntimeError(
                    f"Robot {r.id} attempted illegal jump {(r.px, r.py)} -> {(nx, ny)}"
                )
            next_positions[r.id] = (nx, ny)
            next_k[r.id] = nk

        # Check vertex and edge-swap collisions before committing positions
        occupied: dict[tuple[int, int], int] = {}
        for r in self.robots:
            pos = next_positions[r.id]
            if pos in occupied:
                other_id = occupied[pos]
                raise RuntimeError(
                    f"Vertex collision at {pos} tick {self.tick} between robots {other_id} and {r.id}"
                )
            occupied[pos] = r.id

        for i in range(len(self.robots)):
            ra = self.robots[i]
            na = next_positions[ra.id]
            pa = (ra.px, ra.py)
            if na == pa:
                continue
            for j in range(i + 1, len(self.robots)):
                rb = self.robots[j]
                nb = next_positions[rb.id]
                pb = (rb.px, rb.py)
                if na == pb and nb == pa:
                    raise RuntimeError(
                        f"Edge-swap collision at tick {self.tick} between robots "
                        f"{ra.id} ({pa}->{na}) and {rb.id} ({pb}->{nb})"
                    )

        # Commit movement and process pick / drop / trip completion
        for r in self.robots:
            nx, ny = next_positions[r.id]
            r.x = nx
            r.y = ny
            r.k = next_k[r.id]

            if r.trip is not None:
                self._complete_pick_if_ready(r, shelves_by_id)
                self._complete_drop_if_ready(r, req_by_id)
                if r.trip.dropped and r.k >= len(r.trip.path) - 1:
                    if (r.x, r.y) != (r.home_x, r.home_y):
                        raise RuntimeError(
                            f"Robot {r.id} finished trip at {(r.x, r.y)}, "
                            f"expected home {(r.home_x, r.home_y)}"
                        )
                    if r.carrying != 0:
                        raise RuntimeError(
                            f"Robot {r.id} returned home still carrying {r.carrying}"
                        )
                    r.trip.completed = True
                    r.trip.status = "COMPLETED"
                    r.trip = None
                    r.k = 0
                    r.pickT = -1
                    r.dropT = -1

        self.verify_invariants()

    def busy_count(self) -> int:
        """Return the number of robots currently executing an assigned trip."""
        return sum(1 for r in self.robots if r.trip is not None)

    def verify_invariants(self) -> None:
        """Assert all warehouse safety and conservation invariants hold."""
        # 1. Non-negative stock & shelf bounds
        for s in self.shelves:
            assert s.avail >= 0, f"Negative avail stock on shelf {s.id}"
            assert s.reserved >= 0, f"Negative reserved stock on shelf {s.id}"
            assert s.total_stock <= s.capacity, f"Over-capacity on shelf {s.id}"

        # 2. Robot positions, bounds, step sizes, and carrying bounds
        seen_positions: set[tuple[int, int]] = set()
        for r in self.robots:
            assert self._is_walkable(r.x, r.y), f"Robot {r.id} on blocked cell {(r.x, r.y)}"
            assert abs(r.x - r.px) + abs(r.y - r.py) <= 1, (
                f"Robot {r.id} moved >1 cell in single tick"
            )
            assert (r.x, r.y) not in seen_positions, (
                f"Duplicate robot occupancy at {(r.x, r.y)}"
            )
            seen_positions.add((r.x, r.y))
            assert r.carrying >= 0, f"Robot {r.id} negative carrying {r.carrying}"
            if r.trip is None:
                assert r.carrying == 0, f"Idle robot {r.id} carrying {r.carrying}"
            else:
                assert r.carrying <= self.carry_cap, (
                    f"Robot {r.id} carrying {r.carrying} > carry_cap {self.carry_cap}"
                )

        # 3. Edge-swap check against previous tick positions
        for i, ra in enumerate(self.robots):
            if ra.pos == (ra.px, ra.py):
                continue
            for rb in self.robots[i + 1:]:
                if ra.pos == (rb.px, rb.py) and rb.pos == (ra.px, ra.py):
                    raise AssertionError(
                        f"Swap collision between robots {ra.id} and {rb.id}"
                    )

        # 4. Request consistency
        for req in self.requests:
            if req.is_rejected:
                assert req.reserved == 0 and req.delivered == 0 and not req.trips
            else:
                assert 0 <= req.delivered <= req.qty
                assert req.reserved == req.qty
                if req.is_completed:
                    assert req.delivered == req.qty

        # 5. Exact global stock conservation
        summary = self.stock_summary()
        assert summary["total"] == summary["initial"], (
            f"Stock conservation violated: {summary}"
        )

        # 6. Exact per-product stock conservation
        for pid, init_qty in self.initial_stock_by_pid.items():
            shelves = self._pid_to_shelves[pid]
            p_avail = sum(s.avail for s in shelves)
            p_res = sum(s.reserved for s in shelves)
            p_carry = sum(
                r.carrying for r in self.robots if r.trip is not None and r.trip.pid == pid
            )
            p_deliv = sum(req.delivered for req in self.requests if req.pid == pid)
            assert p_avail + p_res + p_carry + p_deliv == init_qty, (
                f"Per-SKU stock conservation violated for pid={pid}: "
                f"{p_avail + p_res + p_carry + p_deliv} != {init_qty}"
            )
