"""SQLite persistence layer for the Parallel Warehouse Simulation & Benchmarks.

Implements Member 5's database schema and reusable CRUD/query helpers:
- ``runs``: simulation run metadata, configuration, total execution time, status.
- ``metrics``: per-tick kernel timings (``k1_ms``, ``k3_ms``, ``k4_ms``, ``total_ms``),
  MPI ranks, OpenMP threads, and OpenMP schedule.
- ``requests``: customer order requests, status, and completion time.
- ``inventory``: per-shelf initial, remaining, and reserved stock snapshots.

All paths use ``pathlib.Path`` for Windows/Linux compatibility, foreign keys are
enforced on every connection, and all SQL uses parameterized queries inside
explicit transactions.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "data" / "warehouse.db"

VALID_EXECUTION_MODES = ("Serial", "OpenMP", "MPI+OpenMP", "PyEngine")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id               INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    warehouse_size       INTEGER NOT NULL,
    shelf_count          INTEGER NOT NULL,
    robot_count          INTEGER NOT NULL,
    execution_mode       TEXT    NOT NULL,
    mpi_ranks            INTEGER NOT NULL DEFAULT 1,
    omp_threads          INTEGER NOT NULL DEFAULT 1,
    total_execution_time REAL    NOT NULL DEFAULT 0.0,
    status               TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS metrics (
    metric_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL,
    tick         INTEGER NOT NULL,
    k1_ms        REAL    NOT NULL DEFAULT 0.0,
    k3_ms        REAL    NOT NULL DEFAULT 0.0,
    k4_ms        REAL    NOT NULL DEFAULT 0.0,
    total_ms     REAL    NOT NULL DEFAULT 0.0,
    mpi_ranks    INTEGER NOT NULL DEFAULT 1,
    omp_threads  INTEGER NOT NULL DEFAULT 1,
    omp_schedule TEXT    NOT NULL DEFAULT 'static',
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, tick)
);

CREATE TABLE IF NOT EXISTS requests (
    request_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL,
    sim_request_id  INTEGER,
    product_id      INTEGER NOT NULL,
    quantity        INTEGER NOT NULL,
    status          TEXT    NOT NULL,
    completion_time REAL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, sim_request_id)
);

CREATE TABLE IF NOT EXISTS inventory (
    inventory_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL,
    shelf_id        INTEGER NOT NULL,
    product_id      INTEGER NOT NULL,
    initial_stock   INTEGER NOT NULL,
    remaining_stock INTEGER NOT NULL,
    reserved_stock  INTEGER NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    UNIQUE (run_id, shelf_id)
);

CREATE INDEX IF NOT EXISTS idx_metrics_run_id ON metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_requests_run_id ON requests(run_id);
CREATE INDEX IF NOT EXISTS idx_inventory_run_id ON inventory(run_id);
"""


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve and ensure the parent directory of the SQLite database exists."""
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory set."""
    resolved = resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a connection wrapped in an atomic transaction."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> Path:
    """Create the SQLite database and all required tables if they do not exist."""
    resolved = resolve_db_path(db_path)
    with transaction(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
    return resolved


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def insert_run(
    warehouse_size: int,
    shelf_count: int,
    robot_count: int,
    execution_mode: str,
    mpi_ranks: int = 1,
    omp_threads: int = 1,
    total_execution_time: float = 0.0,
    status: str = "RUNNING",
    timestamp: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a new simulation run and return its generated ``run_id``."""
    init_db(db_path)
    ts = timestamp or _utc_now_iso()
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (
                timestamp, warehouse_size, shelf_count, robot_count,
                execution_mode, mpi_ranks, omp_threads, total_execution_time, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                int(warehouse_size),
                int(shelf_count),
                int(robot_count),
                str(execution_mode),
                int(mpi_ranks),
                int(omp_threads),
                float(total_execution_time),
                str(status),
            ),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def update_run_status(
    run_id: int,
    status: str,
    total_execution_time: float | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Update a run's status and optionally its total execution time."""
    with transaction(db_path) as conn:
        if total_execution_time is None:
            cur = conn.execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (str(status), int(run_id)),
            )
        else:
            cur = conn.execute(
                "UPDATE runs SET status = ?, total_execution_time = ? WHERE run_id = ?",
                (str(status), float(total_execution_time), int(run_id)),
            )
        if cur.rowcount == 0:
            raise ValueError(f"run_id {run_id} does not exist")


def insert_metric(
    run_id: int,
    tick: int,
    k1_ms: float,
    k3_ms: float,
    k4_ms: float,
    total_ms: float,
    mpi_ranks: int = 1,
    omp_threads: int = 1,
    omp_schedule: str = "static",
    db_path: str | Path | None = None,
) -> int:
    """Insert or update a per-tick kernel timing metric for ``run_id``."""
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO metrics (
                run_id, tick, k1_ms, k3_ms, k4_ms, total_ms,
                mpi_ranks, omp_threads, omp_schedule
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, tick) DO UPDATE SET
                k1_ms = excluded.k1_ms,
                k3_ms = excluded.k3_ms,
                k4_ms = excluded.k4_ms,
                total_ms = excluded.total_ms,
                mpi_ranks = excluded.mpi_ranks,
                omp_threads = excluded.omp_threads,
                omp_schedule = excluded.omp_schedule
            """,
            (
                int(run_id),
                int(tick),
                float(k1_ms),
                float(k3_ms),
                float(k4_ms),
                float(total_ms),
                int(mpi_ranks),
                int(omp_threads),
                str(omp_schedule),
            ),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def insert_metrics_batch(
    run_id: int,
    rows: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> int:
    """Bulk-insert per-tick metrics inside a single transaction."""
    if not rows:
        return 0
    params = [
        (
            int(run_id),
            int(r["tick"]),
            float(r.get("k1_ms", 0.0)),
            float(r.get("k3_ms", 0.0)),
            float(r.get("k4_ms", 0.0)),
            float(r.get("total_ms", 0.0)),
            int(r.get("mpi_ranks", 1)),
            int(r.get("omp_threads", 1)),
            str(r.get("omp_schedule", "static")),
        )
        for r in rows
    ]
    with transaction(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO metrics (
                run_id, tick, k1_ms, k3_ms, k4_ms, total_ms,
                mpi_ranks, omp_threads, omp_schedule
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, tick) DO UPDATE SET
                k1_ms = excluded.k1_ms,
                k3_ms = excluded.k3_ms,
                k4_ms = excluded.k4_ms,
                total_ms = excluded.total_ms,
                mpi_ranks = excluded.mpi_ranks,
                omp_threads = excluded.omp_threads,
                omp_schedule = excluded.omp_schedule
            """,
            params,
        )
    return len(params)


def insert_request(
    run_id: int,
    product_id: int,
    quantity: int,
    status: str,
    completion_time: float | None = None,
    sim_request_id: int | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert or update a simulation request record for ``run_id``."""
    with transaction(db_path) as conn:
        if sim_request_id is None:
            cur = conn.execute(
                """
                INSERT INTO requests (
                    run_id, sim_request_id, product_id, quantity, status, completion_time
                ) VALUES (?, NULL, ?, ?, ?, ?)
                """,
                (
                    int(run_id),
                    int(product_id),
                    int(quantity),
                    str(status),
                    None if completion_time is None else float(completion_time),
                ),
            )
        else:
            cur = conn.execute(
                """
                INSERT INTO requests (
                    run_id, sim_request_id, product_id, quantity, status, completion_time
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, sim_request_id) DO UPDATE SET
                    product_id = excluded.product_id,
                    quantity = excluded.quantity,
                    status = excluded.status,
                    completion_time = excluded.completion_time
                """,
                (
                    int(run_id),
                    int(sim_request_id),
                    int(product_id),
                    int(quantity),
                    str(status),
                    None if completion_time is None else float(completion_time),
                ),
            )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def insert_requests_batch(
    run_id: int,
    requests_data: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> int:
    """Bulk-insert or update request records for ``run_id``."""
    if not requests_data:
        return 0
    with transaction(db_path) as conn:
        for req in requests_data:
            sim_id = req.get("sim_request_id")
            comp = req.get("completion_time")
            comp_val = None if comp is None else float(comp)
            if sim_id is None:
                conn.execute(
                    """
                    INSERT INTO requests (
                        run_id, sim_request_id, product_id, quantity, status, completion_time
                    ) VALUES (?, NULL, ?, ?, ?, ?)
                    """,
                    (
                        int(run_id),
                        int(req["product_id"]),
                        int(req["quantity"]),
                        str(req["status"]),
                        comp_val,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO requests (
                        run_id, sim_request_id, product_id, quantity, status, completion_time
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, sim_request_id) DO UPDATE SET
                        product_id = excluded.product_id,
                        quantity = excluded.quantity,
                        status = excluded.status,
                        completion_time = excluded.completion_time
                    """,
                    (
                        int(run_id),
                        int(sim_id),
                        int(req["product_id"]),
                        int(req["quantity"]),
                        str(req["status"]),
                        comp_val,
                    ),
                )
    return len(requests_data)


def insert_inventory_snapshot(
    run_id: int,
    shelf_id: int,
    product_id: int,
    initial_stock: int,
    remaining_stock: int,
    reserved_stock: int,
    db_path: str | Path | None = None,
) -> int:
    """Insert or update a shelf inventory snapshot for ``run_id``."""
    with transaction(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO inventory (
                run_id, shelf_id, product_id, initial_stock, remaining_stock, reserved_stock
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, shelf_id) DO UPDATE SET
                product_id = excluded.product_id,
                initial_stock = excluded.initial_stock,
                remaining_stock = excluded.remaining_stock,
                reserved_stock = excluded.reserved_stock
            """,
            (
                int(run_id),
                int(shelf_id),
                int(product_id),
                int(initial_stock),
                int(remaining_stock),
                int(reserved_stock),
            ),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def insert_inventory_batch(
    run_id: int,
    items: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> int:
    """Bulk-insert or update shelf inventory snapshots for ``run_id``."""
    if not items:
        return 0
    params = [
        (
            int(run_id),
            int(it["shelf_id"]),
            int(it["product_id"]),
            int(it["initial_stock"]),
            int(it["remaining_stock"]),
            int(it["reserved_stock"]),
        )
        for it in items
    ]
    with transaction(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO inventory (
                run_id, shelf_id, product_id, initial_stock, remaining_stock, reserved_stock
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, shelf_id) DO UPDATE SET
                product_id = excluded.product_id,
                initial_stock = excluded.initial_stock,
                remaining_stock = excluded.remaining_stock,
                reserved_stock = excluded.reserved_stock
            """,
            params,
        )
    return len(params)


def log_warehouse_run(
    warehouse: Any,
    execution_mode: str,
    total_execution_time: float,
    mpi_ranks: int = 1,
    omp_threads: int = 1,
    omp_schedule: str = "static",
    status: str = "COMPLETED",
    tick_metrics: list[dict[str, Any]] | None = None,
    initial_stock_by_shelf: dict[int, int] | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Persist a complete ``Warehouse`` simulation run, metrics, requests, and inventory.

    Designed for direct integration with Member 3's ``app.warehouse.Warehouse``.
    """
    w = int(warehouse.layout["W"])
    h = int(warehouse.layout["H"])
    warehouse_size = w * h
    run_id = insert_run(
        warehouse_size=warehouse_size,
        shelf_count=len(warehouse.shelves),
        robot_count=len(warehouse.robots),
        execution_mode=execution_mode,
        mpi_ranks=mpi_ranks,
        omp_threads=omp_threads,
        total_execution_time=total_execution_time,
        status=status,
        db_path=db_path,
    )

    _persist_warehouse_details(
        run_id=run_id,
        warehouse=warehouse,
        mpi_ranks=mpi_ranks,
        omp_threads=omp_threads,
        omp_schedule=omp_schedule,
        tick_metrics=tick_metrics,
        initial_stock_by_shelf=initial_stock_by_shelf,
        db_path=db_path,
    )
    return run_id


def _resolve_initial_shelf_stock(
    warehouse: Any,
    shelf: Any,
    initial_stock_by_shelf: dict[int, int] | None = None,
) -> int:
    """Determine accurate initial stock for a shelf without blindly assuming capacity."""
    if initial_stock_by_shelf is not None and int(shelf.id) in initial_stock_by_shelf:
        return int(initial_stock_by_shelf[int(shelf.id)])
    init_by_pid = getattr(warehouse, "initial_stock_by_pid", None)
    shelves = getattr(warehouse, "shelves", [])
    if isinstance(init_by_pid, dict) and int(shelf.pid) in init_by_pid:
        same_pid_count = sum(1 for s in shelves if int(s.pid) == int(shelf.pid))
        if same_pid_count == 1:
            return int(init_by_pid[int(shelf.pid)])
    return int(shelf.capacity)


def _persist_warehouse_details(
    run_id: int,
    warehouse: Any,
    mpi_ranks: int,
    omp_threads: int,
    omp_schedule: str,
    tick_metrics: list[dict[str, Any]] | None = None,
    initial_stock_by_shelf: dict[int, int] | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Persist metrics, requests, and inventory snapshots for an existing ``run_id``."""
    if tick_metrics:
        insert_metrics_batch(run_id, tick_metrics, db_path=db_path)
    elif getattr(warehouse, "last_timing", None):
        lt = warehouse.last_timing
        if float(lt.get("total", 0.0)) > 0.0 or int(lt.get("rounds", 0)) > 0:
            insert_metric(
                run_id=run_id,
                tick=int(getattr(warehouse, "tick", 0)),
                k1_ms=float(lt.get("k1", 0.0)),
                k3_ms=float(lt.get("k3", 0.0)),
                k4_ms=float(lt.get("k4", 0.0)),
                total_ms=float(lt.get("total", 0.0)),
                mpi_ranks=int(lt.get("ranks", mpi_ranks)),
                omp_threads=int(lt.get("threads", omp_threads)),
                omp_schedule=omp_schedule,
                db_path=db_path,
            )

    req_rows = [
        {
            "sim_request_id": int(req.id),
            "product_id": int(req.pid),
            "quantity": int(req.qty),
            "status": str(req.status),
            "completion_time": (
                None
                if getattr(req, "completed_tick", None) is None
                else float(req.completed_tick)
            ),
        }
        for req in getattr(warehouse, "requests", [])
    ]
    if req_rows:
        insert_requests_batch(run_id, req_rows, db_path=db_path)

    inv_rows = [
        {
            "shelf_id": int(shelf.id),
            "product_id": int(shelf.pid),
            "initial_stock": _resolve_initial_shelf_stock(
                warehouse, shelf, initial_stock_by_shelf
            ),
            "remaining_stock": int(shelf.avail),
            "reserved_stock": int(shelf.reserved),
        }
        for shelf in getattr(warehouse, "shelves", [])
    ]
    if inv_rows:
        insert_inventory_batch(run_id, inv_rows, db_path=db_path)


class RunLogger:
    """Incremental simulation logger for Member 4's UI and benchmark loops.

    Captures exact initial shelf stock at start, buffers per-tick kernel
    timings without per-frame disk I/O overhead, and atomically flushes
    metrics, requests, and inventory when ``finish()`` is called (or on
    context-manager exit).
    """

    def __init__(
        self,
        warehouse: Any,
        execution_mode: str,
        mpi_ranks: int = 1,
        omp_threads: int = 1,
        omp_schedule: str = "static",
        db_path: str | Path | None = None,
    ) -> None:
        self.warehouse = warehouse
        self.execution_mode = str(execution_mode)
        self.mpi_ranks = int(mpi_ranks)
        self.omp_threads = int(omp_threads)
        self.omp_schedule = str(omp_schedule)
        self.db_path = db_path
        self.initial_stock_by_shelf: dict[int, int] = {
            int(s.id): int(s.total_stock) for s in getattr(warehouse, "shelves", [])
        }
        self._tick_metrics: list[dict[str, Any]] = []
        self._finished = False

        w = int(warehouse.layout["W"])
        h = int(warehouse.layout["H"])
        self.run_id = insert_run(
            warehouse_size=w * h,
            shelf_count=len(warehouse.shelves),
            robot_count=len(warehouse.robots),
            execution_mode=self.execution_mode,
            mpi_ranks=self.mpi_ranks,
            omp_threads=self.omp_threads,
            total_execution_time=0.0,
            status="RUNNING",
            db_path=self.db_path,
        )

    def record_tick(
        self,
        tick: int | None = None,
        timing: dict[str, Any] | None = None,
    ) -> None:
        """Buffer one planning tick's kernel timings."""
        t_dict = timing if timing is not None else getattr(self.warehouse, "last_timing", {})
        if not t_dict:
            return
        tick_val = int(self.warehouse.tick if tick is None else tick)
        self._tick_metrics.append(
            {
                "tick": tick_val,
                "k1_ms": float(t_dict.get("k1", 0.0)),
                "k3_ms": float(t_dict.get("k3", 0.0)),
                "k4_ms": float(t_dict.get("k4", 0.0)),
                "total_ms": float(t_dict.get("total", 0.0)),
                "mpi_ranks": int(t_dict.get("ranks", self.mpi_ranks)),
                "omp_threads": int(t_dict.get("threads", self.omp_threads)),
                "omp_schedule": self.omp_schedule,
            }
        )

    def finish(
        self,
        status: str = "COMPLETED",
        total_execution_time: float = 0.0,
    ) -> int:
        """Flush buffered metrics, requests, and inventory, and finalize run status."""
        if self._finished:
            return self.run_id
        update_run_status(
            self.run_id,
            status=status,
            total_execution_time=float(total_execution_time),
            db_path=self.db_path,
        )
        _persist_warehouse_details(
            run_id=self.run_id,
            warehouse=self.warehouse,
            mpi_ranks=self.mpi_ranks,
            omp_threads=self.omp_threads,
            omp_schedule=self.omp_schedule,
            tick_metrics=self._tick_metrics,
            initial_stock_by_shelf=self.initial_stock_by_shelf,
            db_path=self.db_path,
        )
        self._finished = True
        return self.run_id

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._finished:
            self.finish(status="FAILED" if exc_type is not None else "COMPLETED")


def get_run(run_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Fetch a single run record by ``run_id``."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (int(run_id),)).fetchone()
        return dict(row) if row is not None else None


def list_runs(
    execution_mode: str | None = None,
    status: str | None = None,
    limit: int = 100,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List simulation runs ordered by newest first, with optional filters."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if execution_mode is not None:
        clauses.append("execution_mode = ?")
        params.append(execution_mode)
    if status is not None:
        clauses.append("status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM runs {where} ORDER BY run_id DESC LIMIT ?"
    params.append(int(limit))

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def get_metrics_for_run(
    run_id: int, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return all per-tick kernel metrics for ``run_id`` ordered by tick."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM metrics WHERE run_id = ? ORDER BY tick ASC",
            (int(run_id),),
        ).fetchall()
        return [dict(r) for r in rows]


def get_requests_for_run(
    run_id: int, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return all request records for ``run_id``."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM requests WHERE run_id = ? ORDER BY request_id ASC",
            (int(run_id),),
        ).fetchall()
        return [dict(r) for r in rows]


def get_inventory_for_run(
    run_id: int, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Return all shelf inventory snapshots for ``run_id``."""
    init_db(db_path)
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT * FROM inventory WHERE run_id = ? ORDER BY shelf_id ASC",
            (int(run_id),),
        ).fetchall()
        return [dict(r) for r in rows]


def get_benchmark_summary(
    shelf_count: int | None = None,
    status: str = "COMPLETED",
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Aggregate average run and kernel timings grouped by mode, ranks, and threads."""
    init_db(db_path)
    clauses = ["r.status = ?"]
    params: list[Any] = [status]
    if shelf_count is not None:
        clauses.append("r.shelf_count = ?")
        params.append(int(shelf_count))

    where = " AND ".join(clauses)
    sql = f"""
        SELECT
            r.execution_mode,
            r.mpi_ranks,
            r.omp_threads,
            MAX(r.warehouse_size) AS warehouse_size,
            r.shelf_count,
            r.robot_count,
            COUNT(DISTINCT r.run_id) AS trial_count,
            AVG(r.total_execution_time) AS avg_total_execution_time,
            AVG(m.k1_ms) AS avg_k1_ms,
            AVG(m.k3_ms) AS avg_k3_ms,
            AVG(m.k4_ms) AS avg_k4_ms,
            AVG(m.total_ms) AS avg_total_ms
        FROM runs r
        LEFT JOIN metrics m ON m.run_id = r.run_id
        WHERE {where}
        GROUP BY r.execution_mode, r.mpi_ranks, r.omp_threads, r.shelf_count, r.robot_count
        ORDER BY r.shelf_count, r.execution_mode, r.mpi_ranks, r.omp_threads
    """
    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def _run_self_test() -> None:
    """Verify schema creation, foreign keys, CRUD, deduplication, and queries."""
    with tempfile.TemporaryDirectory() as tmpdir:
        test_db = Path(tmpdir) / "nested" / "test_warehouse.db"
        init_db(test_db)
        assert test_db.is_file()

        run_id = insert_run(
            warehouse_size=240,
            shelf_count=24,
            robot_count=4,
            execution_mode="OpenMP",
            mpi_ranks=1,
            omp_threads=4,
            total_execution_time=0.0,
            status="RUNNING",
            db_path=test_db,
        )
        insert_metric(run_id, tick=1, k1_ms=1.2, k3_ms=0.5, k4_ms=3.4, total_ms=5.1, omp_threads=4, db_path=test_db)
        # Upsert same tick should not create duplicate rows
        insert_metric(run_id, tick=1, k1_ms=1.0, k3_ms=0.4, k4_ms=3.0, total_ms=4.4, omp_threads=4, db_path=test_db)
        metrics = get_metrics_for_run(run_id, db_path=test_db)
        assert len(metrics) == 1 and metrics[0]["total_ms"] == 4.4

        insert_requests_batch(
            run_id,
            [
                {"sim_request_id": 1, "product_id": 0, "quantity": 2, "status": "COMPLETED", "completion_time": 12.0},
                {"sim_request_id": 2, "product_id": 1, "quantity": 99, "status": "REJECTED", "completion_time": None},
            ],
            db_path=test_db,
        )
        assert len(get_requests_for_run(run_id, db_path=test_db)) == 2

        insert_inventory_batch(
            run_id,
            [{"shelf_id": 0, "product_id": 0, "initial_stock": 20, "remaining_stock": 18, "reserved_stock": 0}],
            db_path=test_db,
        )
        assert len(get_inventory_for_run(run_id, db_path=test_db)) == 1

        update_run_status(run_id, "COMPLETED", total_execution_time=0.125, db_path=test_db)
        run_row = get_run(run_id, db_path=test_db)
        assert run_row is not None and run_row["status"] == "COMPLETED"

        # Foreign key enforcement check
        fk_failed = False
        try:
            insert_metric(999999, tick=0, k1_ms=0.0, k3_ms=0.0, k4_ms=0.0, total_ms=0.0, db_path=test_db)
        except sqlite3.IntegrityError:
            fk_failed = True
        assert fk_failed, "Foreign key constraint should reject invalid run_id"

        summary = get_benchmark_summary(db_path=test_db)
        assert len(summary) == 1 and summary[0]["trial_count"] == 1

        # Verify RunLogger with a lightweight mock Warehouse
        class _FakeShelf:
            def __init__(self, sid: int, pid: int, cap: int, avail: int) -> None:
                self.id, self.pid, self.capacity, self.avail, self.reserved = sid, pid, cap, avail, 0
                self.total_stock = avail

        class _FakeWarehouse:
            layout = {"W": 10, "H": 10}
            shelves = [_FakeShelf(0, 0, 20, 15)]
            robots = [object()]
            requests: list[Any] = []
            tick = 0
            last_timing = {"k1": 0.5, "k3": 0.2, "k4": 0.8, "total": 1.5, "ranks": 1, "threads": 2}

        fake_wh = _FakeWarehouse()
        with RunLogger(fake_wh, "OpenMP", mpi_ranks=1, omp_threads=2, db_path=test_db) as logger:
            fake_wh.shelves[0].avail = 13
            fake_wh.tick = 1
            logger.record_tick()
            logger.finish(status="COMPLETED", total_execution_time=0.05)

        inv_logged = get_inventory_for_run(logger.run_id, db_path=test_db)
        assert len(inv_logged) == 1
        assert inv_logged[0]["initial_stock"] == 15
        assert inv_logged[0]["remaining_stock"] == 13
        print("app/db.py self-test PASSED")


if __name__ == "__main__":
    _run_self_test()
