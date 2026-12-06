# Member 5 — SQLite Database, Benchmarking & Performance Analysis

## 1. SQLite Database (`app/db.py`)

Default database path: `data/warehouse.db` (created automatically with `PRAGMA foreign_keys = ON`).

### Schema
- **`runs`**: `run_id` (PK), `timestamp`, `warehouse_size`, `shelf_count`, `robot_count`, `execution_mode`, `mpi_ranks`, `omp_threads`, `total_execution_time`, `status`
- **`metrics`**: `metric_id` (PK), `run_id` (FK → `runs.run_id`), `tick`, `k1_ms`, `k3_ms`, `k4_ms`, `total_ms`, `mpi_ranks`, `omp_threads`, `omp_schedule` (`UNIQUE(run_id, tick)`)
- **`requests`**: `request_id` (PK), `run_id` (FK → `runs.run_id`), `sim_request_id`, `product_id`, `quantity`, `status`, `completion_time` (`UNIQUE(run_id, sim_request_id)`)
- **`inventory`**: `inventory_id` (PK), `run_id` (FK → `runs.run_id`), `shelf_id`, `product_id`, `initial_stock`, `remaining_stock`, `reserved_stock` (`UNIQUE(run_id, shelf_id)`)

### Key Functions
- `init_db(db_path=None)`: Creates parent directories, database file, and tables/indexes.
- `insert_run(...)` / `update_run_status(...)`: Creates and updates simulation run records.
- `insert_metric(...)` / `insert_metrics_batch(...)`: Upserts per-tick kernel timings (`k1_ms`, `k3_ms`, `k4_ms`, `total_ms`).
- `insert_request(...)` / `insert_requests_batch(...)`: Upserts customer request records.
- `insert_inventory_snapshot(...)` / `insert_inventory_batch(...)`: Upserts per-shelf stock snapshots.
- `log_warehouse_run(warehouse, execution_mode, total_execution_time, ...)`: High-level adapter that logs a completed `app.warehouse.Warehouse` simulation run, its requests, inventory, and metrics in one call.
- `RunLogger(warehouse, execution_mode, ...)`: Context-managed / incremental logger for Member 4's UI loop; captures exact initial shelf stock at start, buffers per-tick timings via `record_tick()`, and flushes atomically on `finish()`.
- `get_run`, `list_runs`, `get_metrics_for_run`, `get_requests_for_run`, `get_inventory_for_run`, `get_benchmark_summary`: Parameterized query helpers for analysis.

## 2. Automated Benchmark Runner (`bench/run_bench.py`)

Sweeps `Serial` (`1x1`), `OpenMP` (`1x1`, `1x2`, `1x4`, `1x8`), and `MPI+OpenMP` (`2x4`, `2x8`), plus optional `PyEngine` (`--include-py`). Missing binaries or missing `mpirun`/`mpiexec` are recorded as `UNAVAILABLE` and never fabricated.

### Speedup & Efficiency Formulas
- **Processing Units ($P$)**: `mpi_ranks * omp_threads`
- **Speedup**: $\text{Speedup} = \frac{T_{\text{serial}}}{T_{\text{parallel}}}$
- **Parallel Efficiency (%)**: $\text{Efficiency} = \frac{\text{Speedup}}{P} \times 100$

### Generated Charts (saved in `bench/`)
1. `chart1_execution_time.png`: Execution time comparison across modes and rank/thread configs.
2. `chart2_speedup.png`: Speedup vs. Serial baseline.
3. `chart3_efficiency.png`: Parallel efficiency (%) vs. ideal 100%.
4. `chart4_thread_scaling.png`: OpenMP thread scaling across 1, 2, 4, 8 threads.
5. `chart5_kernel_performance.png`: Per-tick K1 (BFS), K3 (Auction), and K4 (A*) breakdown.

## 3. Dependencies & Commands

- **Python**: 3.10+ (`sqlite3`, `csv`, `pathlib` from stdlib; `matplotlib` for charts).
- **C Engines (optional, built by Member 6)**: `engine_serial`, `engine_omp`, `engine_mpi` + `mpirun`/`mpiexec` for multi-rank MPI.

```bash
# Run database self-test
python -m app.db

# Run benchmark self-test
python -m bench.run_bench --self-test

# Run full benchmark sweep across multiple warehouse sizes and regenerate CSV + charts
python -m bench.run_bench --shelves 12 24 48 --robots 4 --requests 12 --trials 3 --include-py

# Regenerate CSV and charts from existing SQLite records without running new simulations
python -m bench.run_bench --charts-only
```
