# Parallel Warehouse Project — 6-Member Team Plan (Windows + Linux)

A clear task breakdown for rebuilding the **Parallel Warehouse Management & Multi-Robot Retrieval** project from scratch so it runs cleanly on both **Windows** and **Linux**.

---

## Ground Rules for Everyone (Cross-Platform)

- **Python:** Use `pathlib.Path` or `os.path.join()` everywhere—never hardcode `\` or `.exe`.
- **C:** Use standard C11 (`<stdlib.h>`, `<stdint.h>`, `<time.h>` / `omp_get_wtime()`) and **CMake**—never `<windows.h>`.
- **OS Checks:** Wrap Windows-only code (like `ctypes.windll` DPI scaling or `smpd.exe`) in `if sys.platform == "win32":`.
- **Shared Contract First:** Before coding, agree on the exact text/JSON protocol between Python and the C engine (`stdin` / `stdout` format) so all 6 members can work in parallel without blocking each other.

---

## Member 1 — C Pathfinding & OpenMP Kernels
**Focus:** Core parallel planning algorithms on a single machine.

- **Responsibilities:**
  - Implement the grid representation, shelf access cells, and drop zones.
  - **Kernel 1 (Distance Fields):** BFS from each task's shelf-access cell using `#pragma omp parallel for` (using fixed/dynamic C arrays and a simple ring-buffer queue).
  - **Kernel 2 / 3 (Robot-Task Assignment):** Integer auction / optimal matching using OpenMP.
  - **Kernel 4 (Pathfinding):** Static A* for pick → drop → home legs + space-time A* conflict resolution.
  - Record per-kernel timing (`k1_ms`, `k3_ms`, `k4_ms`, `total_ms`) using `omp_get_wtime()` and which OpenMP thread (`omp_get_thread_num()`) planned each robot.
- **Deliverables:**
  - `engine/kernels.h` and `engine/kernels.c` (BFS, Auction, A* + OpenMP kernels).
  - Unit benchmarks comparing 1 thread vs 2/4/8 threads.

---

## Member 2 — Distributed Cluster Networking & Cross-OS Launcher
**Focus:** Connecting Windows & Linux machines together seamlessly on the same LAN.

- **Responsibilities:**
  - **Same-OS MPI (optional/local):** Support `#ifdef USE_MPI` for local multi-rank testing or all-Windows / all-Linux MPI clusters.
  - **Cross-OS Mixed Cluster (Windows + Linux together):** Because Windows MS-MPI and Linux OpenMPI cannot talk directly to each other, build a lightweight **TCP worker daemon** (`worker_server.py` or C socket server) that runs on every participating Windows or Linux laptop.
    - The coordinator (Main App) discovers Windows & Linux laptops on LAN via UDP broadcast (`cluster.py`).
    - Each laptop runs its local compiled `engine_omp` (using all its CPU cores via OpenMP) and accepts path-planning/BFS batches over TCP from the coordinator.
    - This lets a Windows laptop and a Linux laptop work **together in the exact same simulation** with zero MPI compatibility issues.
  - Build `engine_client.py` to manage both local execution (`engine_omp` / `engine_mpi` / `engine_serial` / Python fallback) and remote TCP workers uniformly.
- **Deliverables:**
  - `engine_mpi` target in CMake + TCP worker protocol.
  - `app/engine_client.py` + `app/cluster.py` (cross-OS LAN discovery + worker execution).

---

## Member 3 — Warehouse Simulation Core & Invariant Tests
**Focus:** Correctness, warehouse state, and automated verification.

- **Responsibilities:**
  - Design the warehouse layout generator (shelves, aisles, drop zones, robot home cells) for different sizes (12, 24, 48 shelves).
  - Implement `Warehouse`, `Robot`, `Trip`, `Request`, and `Shelf` classes.
  - Enforce stock reservation, pick/drop wait ticks, collision-free movement, and completion/rejection rules.
  - Build a headless test suite (`tests/test_sim.py`) that tests random request bursts across Python, serial, OpenMP, and MPI engines and asserts zero collisions and exact stock conservation.
- **Deliverables:**
  - `app/warehouse.py`
  - `tests/test_sim.py`

---

## Member 4 — Pygame UI, 2D/3D Map & Live Benchmark Bar
**Focus:** Interactive visual interface and real-time monitoring.

- **Responsibilities:**
  - Build the **Setup Screen** (warehouse size, robot count, Single PC vs Cluster LAN mode, Advanced MPI ranks × OpenMP threads controls).
  - Build the **Main Simulation View** with 2D top-down and 3D isometric rendering, smooth robot interpolation, shelf stock bars, and drop-zone flash effects.
  - Build the **Bottom Benchmark UI** showing each computer / MPI rank, its CPU threads (`C0`, `C1`, ...), active utilization %, and which robot (`R0`, `R1`, ...) is assigned to each CPU.
  - Ensure window resizing and fonts work cleanly on both Windows and Linux (use cross-platform system fonts with fallback to `pygame.font.SysFont(None, size)`).
- **Deliverables:**
  - `app/main.py`

---

## Member 5 — SQLite Database, Benchmarking & Performance Analysis
**Focus:** Data persistence, speedup graphs, and project report metrics.

- **Responsibilities:**
  - Design SQLite schema (`runs`, `metrics`, `requests`, `inventory`) to log every simulation run, per-tick kernel timings, ranks, threads, and inventory state.
  - Write an automated benchmark runner (`bench/run_bench.py`) that sweeps `1×1`, `1×2`, `1×4`, `1×8`, `2×4`, etc., and exports `results.csv`.
  - Generate speedup & efficiency plots (Serial vs OpenMP vs MPI+OpenMP) for your final presentation/report.
- **Deliverables:**
  - `app/db.py`
  - `bench/run_bench.py` + `bench/results.csv` + charts.

---

## Member 6 — Cross-Platform Build, CI/CD & Packaging
**Focus:** Making sure the project builds and runs out-of-the-box on Windows & Linux.

- **Responsibilities:**
  - Write `engine/CMakeLists.txt` to detect OpenMP and MPI on both MSVC/MinGW (Windows) and GCC/Clang (Linux).
  - Write build scripts: `scripts/build.ps1` (Windows) and `scripts/build.sh` (Linux).
  - Write `requirements.txt` (`pygame-ce`, `psutil`) and a clear `README.md` with Linux (`apt install openmpi-bin libopenmpi-dev cmake gcc`) and Windows setup steps.
  - Set up GitHub Actions (`.github/workflows/ci.yml`) to build C engines and run `tests/test_sim.py` on both `ubuntu-latest` and `windows-latest` on every push.
  - Package releases: `PyInstaller` bundle for Windows (`dist/WarehouseSim-win64.zip`) and a portable launch script / AppImage for Linux.
- **Deliverables:**
  - `engine/CMakeLists.txt`, `scripts/build.ps1`, `scripts/build.sh`, `scripts/package.ps1`
  - `.github/workflows/ci.yml`, `README.md`, `requirements.txt`

---

## 1-Day Sprint Schedule (All 6 Members in Parallel)

| Time | Goal | Who |
| :--- | :--- | :--- |
| **Hour 1** | Create repo, folder structure, `CMakeLists.txt`, and lock the protocol spec | **M6 leads**, all sync |
| **Hours 2–4** | Build core pieces independently:<br>• **M1:** Serial + OpenMP BFS/Auction/A* (`kernels.c`)<br>• **M2:** `engine_client.py` + `PyEngine` fallback + UDP/TCP worker (`engine.c`)<br>• **M3:** `warehouse.py` + `tests/test_sim.py`<br>• **M4:** Setup + 2D Pygame UI (`main.py`)<br>• **M5:** `db.py` + `bench/run_bench.py`<br>• **M6:** `build.ps1` / `build.sh` + GitHub Actions CI | **All 6 in parallel** |
| **Hours 5–6** | **First Integration:** Connect `M4` UI + `M3` Warehouse + `M1` C engine + `M5` DB; run `test_sim.py` | All 6 |
| **Hours 7–8** | **Polish & Cluster:** Add `M2` multi-PC Windows+Linux cluster, `M4` bottom CPU/robot benchmark bar & 3D view, `M5` speedup charts | All 6 |
| **Hours 9–10** | **Final Test & Package:** Test Windows ↔ Linux LAN demo, run `bench/run_bench.py`, build release zip/script, record 30s backup video | **M3, M5, M6** + demo rehearsal |

---

## Project Folder Structure

```text
parallel-warehouse/
├── app/
│   ├── main.py            # Member 4 (UI + Benchmark bar)
│   ├── warehouse.py       # Member 3 (Simulation state + rules)
│   ├── engine_client.py   # Member 2 (Local + TCP worker client)
│   ├── cluster.py         # Member 2 (UDP LAN discovery + TCP worker server)
│   └── db.py              # Member 5 (SQLite persistence)
├── engine/
│   ├── CMakeLists.txt     # Member 6 (Cross-platform CMake)
│   ├── kernels.h          # Member 1 (Kernel declarations & structs)
│   ├── kernels.c          # Member 1 (Kernels + OpenMP)
│   └── engine.c           # Member 2 (main + stdin/stdout + MPI)
├── bench/
│   └── run_bench.py       # Member 5 (Speedup sweeps + CSV/charts)
├── tests/
│   └── test_sim.py        # Member 3 (Headless invariant tests)
├── scripts/
│   ├── build.ps1          # Member 6 (Windows build)
│   ├── build.sh           # Member 6 (Linux build)
│   └── package.ps1        # Member 6 (Windows/Linux release packaging)
├── requirements.txt       # Member 6 (pygame-ce, psutil)
└── README.md              # Member 6 (Windows + Linux setup guide)
```

---

## LAN Ports & Firewall Checklist (Windows + Linux)

- **UDP Discovery Port** (e.g., `50550`): Used by `cluster.py` so Windows and Linux laptops can find each other on the same Wi-Fi/hotspot.
- **TCP Worker Port** (e.g., `50551`): Used by the coordinator to send planning batches to remote Windows/Linux workers.
- **Firewall rules to document in `README.md`:**
  - **Windows:** Allow Python / `WarehouseSim.exe` on Private networks when prompted.
  - **Linux (`ufw`):** `sudo ufw allow 50550/udp && sudo ufw allow 50551/tcp`

---

## How to Use Git (1-Day Team Guide + Antigravity Rules)

### 1. First-Time Setup (Everyone)
```bash
git clone <REPO_URL>
cd parallel-warehouse
git checkout -b m1   # replace m1 with your number: m1, m2, m3, m4, m5, or m6
```

### 2. Rule When Using Antigravity
Tell Antigravity at the start of your prompt:
> *"Read `TEAM_PLAN.md`. I am **Member X**. Build all of my assigned tasks and deliverables, follow the cross-platform Windows + Linux rules and protocol spec, and only edit my assigned files."*

This guarantees zero merge conflicts across the team.

### 3. Saving Your Work & Merging to `main` (Every 1–2 Hours)
1. **Test your code first:**
   ```bash
   python tests/test_sim.py
   ```
2. **Commit on your branch:**
   ```bash
   git add .
   git commit -m "m1: describe what you built"
   ```
3. **Sync with `main` and merge safely:**
   ```bash
   git checkout main
   git pull origin main
   git merge m1        # replace m1 with your branch
   git push origin main
   ```
4. **Go back to your branch for the next task:**
   ```bash
   git checkout m1
   git merge main
   ```

### 4. Getting Teammates' Latest Changes
Whenever someone announces they pushed to `main`:
```bash
git pull origin main
```
*(Run this from your `m1`..`m6` branch, or commit your current changes first before pulling.)*

---

## Shared Engine & Cluster Protocol Spec (Ready-to-Code)

All members code against this exact contract so Python, C, and LAN workers plug together without blockers.

### 1. C Engine Startup (`stdout`)
On launch, Rank 0 prints one line and flushes `stdout`:
```text
READY <ranks> <threads>
```

### 2. Planning Batch Input (`stdin` → Rank 0)
Python sends one batch per planning tick, ending with `GO` (or `QUIT` to exit):
```text
GRID <W> <H>
<H lines of W chars: '.' walkable, '#' wall/shelf>
DOCKS <N>
<x y>  (repeated N times)
IDLE <R>
<robot_id x y home_x home_y>  (repeated R times)
BUSY <B>
<robot_id path_len x0 y0 x1 y1 ...>  (repeated B times)
TASKS <T>
<task_id access_x access_y>  (repeated T times)
CFG <pick_ticks> <drop_ticks> <omp_threads> <omp_schedule>
GO
```

### 3. Planning Batch Output (`stdout` ← Rank 0)
Engine responds with timings, assignments (including which rank and OpenMP thread planned each robot), and `END`:
```text
TIMING <k1_ms> <k3_ms> <k4_ms> <total_ms> <ranks> <threads> <rounds>
ASSIGN <C>
<robot_id task_id pickT dropT path_len x0 y0 ... mpi_rank omp_thread>  (repeated C times)
END
```

### 4. Python Engine Return Dict (`engine.plan(batch)`)
```python
{
    "timing": {"k1": float, "k3": float, "k4": float, "total": float,
               "ranks": int, "threads": int, "rounds": int},
    "assign": [(robot_id, task_id, pickT, dropT, [(x, y), ...]), ...],
    "workers": {robot_id: (rank_or_node_idx, omp_thread), ...},
}
```

### 5. Cross-OS LAN Discovery & TCP Worker Protocol (Windows ↔ Linux)
- **UDP Discovery (port `50550`):**
  - Coordinator broadcasts: `{"type": "DISCOVER"}`
  - Each Windows/Linux laptop replies: `{"host": "<name>", "os": "win32|linux", "cores": 8, "port": 50551}`
- **TCP Worker (port `50551`, newline-delimited JSON):**
  - Coordinator sends subset of tasks/robots to worker `k`: `{"cmd": "PLAN", "batch": "<same GRID..GO text>"}`
  - Worker feeds it to its local `engine_omp` binary and returns: `{"ok": true, "stdout": "<TIMING..END text>"}`

---

## Starter Interfaces (So Anyone Can Start Anytime)

If a member starts before another member has pushed their file, code against these exact names/signatures:

- **M1 (`engine/kernels.h`, `engine/kernels.c`) ↔ M2 (`engine/engine.c`):**
  - `kernels.h` defines `Input`, `PlanPath`, `run_k1_bfs(...)`, `run_k3_auction(...)`, `run_k4_astar(...)`, and `resolve_conflicts(...)`.
  - If `kernels.h` / `kernels.c` don't exist yet when M2 starts, M2 can create a 10-line stub `kernels.h` (or finish `engine_client.py` + `cluster.py` first).
- **M3 (`app/warehouse.py`) ↔ M4 (`app/main.py`) & M5 (`app/db.py`):**
  - `Warehouse(n_shelves, n_robots, carry_cap, shelf_cap)` exposes:
    - `.layout` (`{"W", "H", "grid", "docks"}`), `.products`, `.shelves`, `.robots`, `.requests`, `.pending`, `.tick`, `.last_timing`
    - `.submit_request(pid, qty)`, `.plan(engine, cfg)`, `.step()`, `.busy_count()`
  - `Robot` exposes: `.id`, `.x`, `.y`, `.px`, `.py`, `.trip`, `.carrying`, `.k`, `.pickT`, `.dropT`, `.cpu_rank`, `.cpu_thread`
- **M6 (`CMakeLists.txt`):** If M1/M2 haven't pushed `engine.c` yet, M6 can test `CMakeLists.txt` with a 3-line `int main(void) { return 0; }` placeholder and delete it once M1/M2 push.
