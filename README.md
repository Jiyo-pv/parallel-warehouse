# Parallel Warehouse Management & Multi-Robot Retrieval

Cross-platform (**Windows & Linux**) parallel warehouse simulation combining a Python simulation/UI layer with high-performance C11 pathfinding kernels (`engine_serial`, `engine_omp`, `engine_mpi`) and a LAN TCP/UDP worker cluster.

---

## Quick Start

### 1. Linux Setup (Ubuntu / Debian / Arch)

Install system dependencies (CMake, GCC, Python 3, and optional OpenMPI):

```bash
# Ubuntu / Debian
sudo apt update
sudo apt install -y cmake gcc python3 python3-pip python3-venv openmpi-bin libopenmpi-dev
```

Create a virtual environment, install Python packages, and build the C engines:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

chmod +x scripts/build.sh
./scripts/build.sh
```

> **Note:** If OpenMPI is not installed, `CMakeLists.txt` still builds `engine_serial`, `engine_omp`, and `bench_kernels`, and skips `engine_mpi`.

---

### 2. Windows Setup

Install prerequisites:
- **Python 3.10+** (from python.org or `winget install Python.Python.3.12`)
- **CMake** (`winget install Kitware.CMake`)
- **C Compiler with OpenMP**: Visual Studio 2022 Build Tools ("Desktop development with C++") or MinGW-w64
- *(Optional, for `engine_mpi`)* **Microsoft MPI (MS-MPI)** SDK + Runtime

Create a virtual environment, install Python packages, and build the C engines:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

.\scripts\build.ps1 -Configuration Release
```

If using MinGW instead of MSVC:
```powershell
.\scripts\build.ps1 -Configuration Release -Generator "MinGW Makefiles"
```

---

## Built Targets (`engine/build/`)

| Binary | Description |
| :--- | :--- |
| `engine_serial` | Single-threaded C11 engine |
| `engine_omp` | Multi-threaded OpenMP C11 engine |
| `engine_mpi` | MPI + OpenMP distributed engine (built when MPI is detected) |
| `bench_kernels` | C kernel self-tests and OpenMP thread-scaling benchmark |

---

## Running Tests & Benchmarks

Run the C kernel self-tests:
```bash
# Linux
./engine/build/bench_kernels
```
```powershell
# Windows
.\engine\build\Release\bench_kernels.exe
```

Run the Python simulation & engine invariant test suite:
```bash
python -m pytest tests/test_sim.py -v
```

*(Note: `tests/test_sim.py` requires `pytest`, which is included in `requirements.txt`.)*

---

## Cross-OS LAN Cluster (Windows ↔ Linux)

The cluster mode (`app/cluster.py`) allows Windows and Linux machines on the same Wi-Fi/LAN to share planning batches over TCP using each machine's local `engine_omp` binary.

Start a worker node on any machine:
```bash
python -m app.cluster --worker
```

### Firewall & Ports Checklist

- **UDP `50550`**: LAN worker discovery broadcast
- **TCP `50551`**: Planning batch RPC between coordinator and workers

**Linux (`ufw`):**
```bash
sudo ufw allow 50550/udp
sudo ufw allow 50551/tcp
```

**Windows:**
Allow Python (and `WarehouseSim.exe` if packaged) on **Private networks** when prompted by Windows Defender Firewall.

---

## Packaging Releases

- **Windows** (creates `dist/WarehouseSim-win64.zip`, using PyInstaller when `app/main.py` is present):
  ```powershell
  pip install pyinstaller
  .\scripts\package.ps1
  ```
- **Linux** (creates `dist/WarehouseSim-linux.tar.gz` with a portable `run.sh` launcher):
  ```bash
  chmod +x scripts/package.sh
  ./scripts/package.sh
  ```

---

## Project Layout

```text
parallel-warehouse/
├── .github/workflows/ci.yml   # Cross-platform CI (ubuntu-latest + windows-latest)
├── app/                       # Python simulation, engine client, LAN cluster, UI & DB
├── engine/
│   ├── CMakeLists.txt         # Cross-platform CMake (serial, OpenMP, MPI, bench)
│   ├── engine.c               # stdin/stdout + MPI driver
│   ├── kernels.h / kernels.c  # BFS, Auction, A*, Space-Time conflict resolution
│   └── bench_kernels.c        # C unit tests & scaling benchmark
├── scripts/
│   ├── build.sh               # Linux build script
│   ├── build.ps1              # Windows build script
│   ├── package.sh             # Linux portable tarball packager
│   └── package.ps1            # Windows/Linux release packager
├── tests/
│   └── test_sim.py            # Headless invariant & engine parity tests
├── requirements.txt           # Python dependencies
└── README.md                  # Setup & usage guide
```
