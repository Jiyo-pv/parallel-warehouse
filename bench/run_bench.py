"""Automated benchmark runner and performance chart generator (Member 5).

Sweeps Serial, OpenMP, and MPI+OpenMP configurations (plus optional PyEngine
baseline) across configurable warehouse sizes and repeated trials, persists
all runs and per-tick kernel metrics to SQLite via ``app/db.py``, exports
``bench/results.csv``, and generates 5 matplotlib charts inside ``bench/``.

Usage:
    python -m bench.run_bench
    python -m bench.run_bench --shelves 12 24 48 --robots 4 --requests 12 --trials 3
    python -m bench.run_bench --include-py --trials 2
    python -m bench.run_bench --charts-only
    python -m bench.run_bench --self-test
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import cluster, db  # noqa: E402
from app.engine_client import EngineClient  # noqa: E402
from app.warehouse import Warehouse  # noqa: E402

BENCH_DIR = REPO_ROOT / "bench"
DEFAULT_CSV_PATH = BENCH_DIR / "results.csv"

CSV_COLUMNS = [
    "execution_mode",
    "mpi_ranks",
    "omp_threads",
    "processing_units",
    "warehouse_size",
    "shelf_count",
    "robot_count",
    "trials",
    "avg_total_execution_time_s",
    "avg_k1_ms",
    "avg_k3_ms",
    "avg_k4_ms",
    "avg_total_ms",
    "speedup",
    "efficiency_pct",
    "kernel_speedup",
    "kernel_efficiency_pct",
    "status",
    "notes",
]


@dataclass(frozen=True)
class BenchConfig:
    """Single benchmark sweep configuration."""

    execution_mode: str  # "Serial", "OpenMP", "MPI+OpenMP", "PyEngine"
    engine_mode: str     # "serial", "omp", "mpi", "py"
    mpi_ranks: int
    omp_threads: int

    @property
    def processing_units(self) -> int:
        return max(1, self.mpi_ranks) * max(1, self.omp_threads)


DEFAULT_SWEEP: list[BenchConfig] = [
    BenchConfig("Serial", "serial", 1, 1),
    BenchConfig("OpenMP", "omp", 1, 1),
    BenchConfig("OpenMP", "omp", 1, 2),
    BenchConfig("OpenMP", "omp", 1, 4),
    BenchConfig("OpenMP", "omp", 1, 8),
    BenchConfig("MPI+OpenMP", "mpi", 2, 4),
    BenchConfig("MPI+OpenMP", "mpi", 2, 8),
]


def check_config_availability(cfg: BenchConfig) -> tuple[bool, str]:
    """Verify whether the required binary (and MPI launcher if needed) exists."""
    if cfg.engine_mode == "py":
        return True, "Pure-Python fallback"

    binary_name = f"engine_{cfg.engine_mode}"
    binary = cluster.find_engine_binary(binary_name)
    if binary is None:
        return False, f"{binary_name} binary not found"

    if cfg.engine_mode == "mpi" and cfg.mpi_ranks > 1:
        mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
        if mpirun is None:
            return False, "mpirun/mpiexec not found"

    return True, f"binary={binary.name}"


def _simulation_finished(wh: Warehouse) -> tuple[bool, str]:
    """Check whether all requests, pending trips, and robots are finished."""
    active_reqs = [r for r in wh.requests if r.status in ("PENDING", "IN_PROGRESS")]
    pending_trips = len(wh.pending)
    busy_robots = wh.busy_count()
    if not active_reqs and pending_trips == 0 and busy_robots == 0:
        return True, ""
    return (
        False,
        f"incomplete at tick={wh.tick}: {len(active_reqs)} active requests, "
        f"{pending_trips} pending trips, {busy_robots} busy robots",
    )


def run_single_trial(
    cfg: BenchConfig,
    shelf_count: int,
    robot_count: int,
    request_count: int,
    omp_schedule: str = "static",
    max_ticks: int = 400,
    seed: int = 42,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one deterministic warehouse simulation trial and log to SQLite."""
    wh = Warehouse(n_shelves=shelf_count, n_robots=robot_count, carry_cap=1, shelf_cap=20)
    rng = random.Random(seed)
    n_products = len(wh.products)
    for _ in range(request_count):
        pid = rng.randrange(n_products)
        qty = rng.randint(1, 2)
        wh.submit_request(pid, qty)

    warehouse_size = int(wh.layout["W"]) * int(wh.layout["H"])
    logger = db.RunLogger(
        warehouse=wh,
        execution_mode=cfg.execution_mode,
        mpi_ranks=cfg.mpi_ranks,
        omp_threads=cfg.omp_threads,
        omp_schedule=omp_schedule,
        db_path=db_path,
    )

    client = EngineClient(mode=cfg.engine_mode, ranks=cfg.mpi_ranks)
    if cfg.engine_mode != "py" and client.binary is None:
        logger.finish(status="UNAVAILABLE", total_execution_time=0.0)
        client.close()
        raise RuntimeError(f"engine_{cfg.engine_mode} binary unavailable")

    # PyEngine in app/engine_client.py does not insert wait-in-place cells for
    # pick_ticks/drop_ticks > 0, so Warehouse._validate_candidate_path rejects
    # its paths unless pick_ticks=0 and drop_ticks=0.
    wait_ticks = 0 if cfg.engine_mode == "py" else 1
    plan_cfg = {
        "pick_ticks": wait_ticks,
        "drop_ticks": wait_ticks,
        "omp_threads": cfg.omp_threads,
        "omp_schedule": omp_schedule,
    }

    planner_samples: list[dict[str, float]] = []
    t_start = time.perf_counter()
    try:
        while wh.tick < max_ticks:
            done, _ = _simulation_finished(wh)
            if done:
                break

            res = wh.plan(client, plan_cfg)
            timing = res.get("timing", {})
            if res.get("assign") or float(timing.get("total", 0.0)) > 0.0:
                logger.record_tick(tick=wh.tick, timing=timing)
                planner_samples.append(
                    {
                        "k1_ms": float(timing.get("k1", 0.0)),
                        "k3_ms": float(timing.get("k3", 0.0)),
                        "k4_ms": float(timing.get("k4", 0.0)),
                        "total_ms": float(timing.get("total", 0.0)),
                    }
                )
            wh.step()

        elapsed_s = time.perf_counter() - t_start
        done, reason = _simulation_finished(wh)
        status = "COMPLETED" if done else "INCOMPLETE"
        logger.finish(status=status, total_execution_time=elapsed_s)

        n_m = len(planner_samples)
        return {
            "run_id": logger.run_id,
            "status": status,
            "reason": reason,
            "warehouse_size": warehouse_size,
            "elapsed_s": elapsed_s,
            "k1_ms": sum(m["k1_ms"] for m in planner_samples) / n_m if n_m else 0.0,
            "k3_ms": sum(m["k3_ms"] for m in planner_samples) / n_m if n_m else 0.0,
            "k4_ms": sum(m["k4_ms"] for m in planner_samples) / n_m if n_m else 0.0,
            "total_ms": sum(m["total_ms"] for m in planner_samples) / n_m if n_m else 0.0,
        }
    except Exception:
        logger.finish(status="FAILED", total_execution_time=0.0)
        raise
    finally:
        client.close()


def run_benchmark_suite(
    shelf_counts: list[int],
    robot_count: int = 4,
    request_count: int = 12,
    trials: int = 3,
    max_ticks: int = 400,
    omp_schedule: str = "static",
    include_py: bool = False,
    db_path: str | Path | None = None,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    charts_dir: str | Path = BENCH_DIR,
) -> list[dict[str, Any]]:
    """Run all configured sweeps, export CSV, and generate performance charts."""
    db.init_db(db_path)
    configs = list(DEFAULT_SWEEP)
    if include_py:
        configs.append(BenchConfig("PyEngine", "py", 1, 1))

    rows: list[dict[str, Any]] = []

    for shelf_count in shelf_counts:
        tmp_wh = Warehouse(n_shelves=shelf_count, n_robots=robot_count)
        wh_size = int(tmp_wh.layout["W"]) * int(tmp_wh.layout["H"])

        for cfg in configs:
            available, reason = check_config_availability(cfg)
            if not available:
                rows.append(
                    _empty_summary_row(
                        cfg=cfg,
                        wh_size=wh_size,
                        shelf_count=shelf_count,
                        robot_count=robot_count,
                        status="UNAVAILABLE",
                        notes=reason,
                    )
                )
                continue

            completed_trials: list[dict[str, Any]] = []
            incomplete_reasons: list[str] = []
            errors: list[str] = []
            for t_idx in range(trials):
                try:
                    res = run_single_trial(
                        cfg=cfg,
                        shelf_count=shelf_count,
                        robot_count=robot_count,
                        request_count=request_count,
                        omp_schedule=omp_schedule,
                        max_ticks=max_ticks,
                        seed=42 + t_idx,
                        db_path=db_path,
                    )
                    if res["status"] == "COMPLETED":
                        completed_trials.append(res)
                    else:
                        incomplete_reasons.append(res["reason"])
                except Exception as exc:
                    errors.append(str(exc))

            if not completed_trials:
                if incomplete_reasons and not errors:
                    row_status = "INCOMPLETE"
                    note = incomplete_reasons[0]
                else:
                    row_status = "FAILED"
                    note = "; ".join((errors + incomplete_reasons)[:2]) or "all trials failed"
                rows.append(
                    _empty_summary_row(
                        cfg=cfg,
                        wh_size=wh_size,
                        shelf_count=shelf_count,
                        robot_count=robot_count,
                        status=row_status,
                        notes=note,
                    )
                )
                continue

            n_ok = len(completed_trials)
            notes_parts = [reason]
            if incomplete_reasons:
                notes_parts.append(f"{len(incomplete_reasons)} incomplete trial(s) excluded")
            if errors:
                notes_parts.append(f"{len(errors)} failed trial(s) excluded")

            rows.append(
                {
                    "execution_mode": cfg.execution_mode,
                    "mpi_ranks": cfg.mpi_ranks,
                    "omp_threads": cfg.omp_threads,
                    "processing_units": cfg.processing_units,
                    "warehouse_size": completed_trials[0]["warehouse_size"],
                    "shelf_count": shelf_count,
                    "robot_count": robot_count,
                    "trials": n_ok,
                    "avg_total_execution_time_s": sum(r["elapsed_s"] for r in completed_trials) / n_ok,
                    "avg_k1_ms": sum(r["k1_ms"] for r in completed_trials) / n_ok,
                    "avg_k3_ms": sum(r["k3_ms"] for r in completed_trials) / n_ok,
                    "avg_k4_ms": sum(r["k4_ms"] for r in completed_trials) / n_ok,
                    "avg_total_ms": sum(r["total_ms"] for r in completed_trials) / n_ok,
                    "speedup": None,
                    "efficiency_pct": None,
                    "kernel_speedup": None,
                    "kernel_efficiency_pct": None,
                    "status": "COMPLETED",
                    "notes": "; ".join(notes_parts),
                }
            )

    _compute_speedup_and_efficiency(rows)
    export_results_csv(rows, csv_path)
    generate_all_charts(rows, charts_dir)
    return rows


def _empty_summary_row(
    cfg: BenchConfig,
    wh_size: int,
    shelf_count: int,
    robot_count: int,
    status: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "execution_mode": cfg.execution_mode,
        "mpi_ranks": cfg.mpi_ranks,
        "omp_threads": cfg.omp_threads,
        "processing_units": cfg.processing_units,
        "warehouse_size": wh_size,
        "shelf_count": shelf_count,
        "robot_count": robot_count,
        "trials": 0,
        "avg_total_execution_time_s": None,
        "avg_k1_ms": None,
        "avg_k3_ms": None,
        "avg_k4_ms": None,
        "avg_total_ms": None,
        "speedup": None,
        "efficiency_pct": None,
        "kernel_speedup": None,
        "kernel_efficiency_pct": None,
        "status": status,
        "notes": notes,
    }


def load_rows_from_db(
    shelf_counts: list[int] | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load aggregated COMPLETED benchmark rows from SQLite for ``--charts-only``."""
    db.init_db(db_path)
    summary_rows: list[dict[str, Any]] = []
    targets = shelf_counts if shelf_counts else [None]
    for sc in targets:
        summary_rows.extend(db.get_benchmark_summary(shelf_count=sc, status="COMPLETED", db_path=db_path))

    rows: list[dict[str, Any]] = []
    for s in summary_rows:
        pu = max(1, int(s["mpi_ranks"])) * max(1, int(s["omp_threads"]))
        rows.append(
            {
                "execution_mode": s["execution_mode"],
                "mpi_ranks": int(s["mpi_ranks"]),
                "omp_threads": int(s["omp_threads"]),
                "processing_units": pu,
                "warehouse_size": int(s.get("warehouse_size") or 0),
                "shelf_count": int(s["shelf_count"]),
                "robot_count": int(s["robot_count"]),
                "trials": int(s["trial_count"]),
                "avg_total_execution_time_s": (
                    None
                    if s["avg_total_execution_time"] is None
                    else float(s["avg_total_execution_time"])
                ),
                "avg_k1_ms": None if s["avg_k1_ms"] is None else float(s["avg_k1_ms"]),
                "avg_k3_ms": None if s["avg_k3_ms"] is None else float(s["avg_k3_ms"]),
                "avg_k4_ms": None if s["avg_k4_ms"] is None else float(s["avg_k4_ms"]),
                "avg_total_ms": None if s["avg_total_ms"] is None else float(s["avg_total_ms"]),
                "speedup": None,
                "efficiency_pct": None,
                "kernel_speedup": None,
                "kernel_efficiency_pct": None,
                "status": "COMPLETED",
                "notes": "loaded from SQLite",
            }
        )

    _compute_speedup_and_efficiency(rows)
    return rows


def _compute_speedup_and_efficiency(rows: list[dict[str, Any]]) -> None:
    """Compute wall-clock and kernel-only Speedup & Efficiency separately."""
    serial_wall_by_shelves: dict[int, float] = {}
    serial_kern_by_shelves: dict[int, float] = {}
    for r in rows:
        if r["status"] != "COMPLETED" or r["execution_mode"] != "Serial":
            continue
        sc = int(r["shelf_count"])
        if r["avg_total_execution_time_s"] and r["avg_total_execution_time_s"] > 0:
            serial_wall_by_shelves[sc] = float(r["avg_total_execution_time_s"])
        if r["avg_total_ms"] and r["avg_total_ms"] > 0:
            serial_kern_by_shelves[sc] = float(r["avg_total_ms"])

    for r in rows:
        if r["status"] != "COMPLETED":
            continue
        sc = int(r["shelf_count"])
        pu = max(1, int(r["processing_units"]))

        t_wall = r["avg_total_execution_time_s"]
        t_ser_wall = serial_wall_by_shelves.get(sc)
        if t_ser_wall and t_wall and t_wall > 0:
            sp = t_ser_wall / float(t_wall)
            r["speedup"] = sp
            r["efficiency_pct"] = (sp / pu) * 100.0

        t_kern = r["avg_total_ms"]
        t_ser_kern = serial_kern_by_shelves.get(sc)
        if t_ser_kern and t_kern and t_kern > 0:
            ksp = t_ser_kern / float(t_kern)
            r["kernel_speedup"] = ksp
            r["kernel_efficiency_pct"] = (ksp / pu) * 100.0


def export_results_csv(rows: list[dict[str, Any]], csv_path: str | Path = DEFAULT_CSV_PATH) -> Path:
    """Write benchmark summary rows to CSV using pathlib."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            formatted = {}
            for col in CSV_COLUMNS:
                val = row.get(col)
                if isinstance(val, float):
                    formatted[col] = f"{val:.6f}"
                elif val is None:
                    formatted[col] = ""
                else:
                    formatted[col] = val
            writer.writerow(formatted)
    return out


def _save_placeholder_chart(out_path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=11,
        wrap=True,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f5f5f5", "edgecolor": "#999999"},
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _generate_charts_for_subset(
    subset: list[dict[str, Any]],
    out_dir: Path,
    shelf_label: str,
    suffix: str = "",
) -> list[Path]:
    """Generate the 5 required charts for a single warehouse size."""
    created: list[Path] = []

    # Chart 1: Execution Time Comparison (Wall-Clock vs Pure Planner Time in separate panels)
    c1 = out_dir / f"chart1_execution_time{suffix}.png"
    if not subset:
        _save_placeholder_chart(c1, f"Chart 1: Execution Time Comparison ({shelf_label})", "No benchmark data recorded.")
    else:
        fig, (ax_wall, ax_kern) = plt.subplots(1, 2, figsize=(13, 5.2))
        labels = [f"{r['execution_mode']}\n({r['mpi_ranks']}r x {r['omp_threads']}t)" for r in subset]
        wall_ms = [
            float(r["avg_total_execution_time_s"]) * 1000.0
            if r["status"] == "COMPLETED" and r["avg_total_execution_time_s"] is not None
            else 0.0
            for r in subset
        ]
        kern_ms = [
            float(r["avg_total_ms"])
            if r["status"] == "COMPLETED" and r["avg_total_ms"] is not None
            else 0.0
            for r in subset
        ]
        colors = ["#2e7d32" if r["status"] == "COMPLETED" else "#bdbdbd" for r in subset]

        for ax, vals, title_str, ylabel in (
            (ax_wall, wall_ms, "Wall-Clock Simulation Time", "Total Wall-Clock Time (ms)"),
            (ax_kern, kern_ms, "Pure Planner / Kernel Time (avg_total_ms)", "Mean Per-Tick Planner Time (ms)"),
        ):
            bars = ax.bar(range(len(subset)), vals, color=colors, edgecolor="#333333")
            for idx, (bar, r) in enumerate(zip(bars, subset)):
                if r["status"] != "COMPLETED":
                    ax.text(idx, 0.02, r["status"], ha="center", va="bottom", fontsize=7.5, rotation=90, color="#616161")
                else:
                    ax.text(idx, bar.get_height(), f"{vals[idx]:.1f}", ha="center", va="bottom", fontsize=8)
            ax.set_xticks(range(len(subset)))
            ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
            ax.set_ylabel(ylabel)
            ax.set_title(title_str, fontsize=10.5)
            ax.grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle(f"Chart 1: Execution Time Comparison ({shelf_label})", fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(c1, dpi=150)
        plt.close(fig)
    created.append(c1)

    # Chart 2: Speedup Analysis (Wall-Clock & Kernel-Only separated)
    c2 = out_dir / f"chart2_speedup{suffix}.png"
    speedup_rows = [r for r in subset if r["status"] == "COMPLETED" and r.get("speedup") is not None]
    if not speedup_rows:
        _save_placeholder_chart(
            c2,
            f"Chart 2: Speedup Analysis ({shelf_label})",
            "Speedup unavailable: requires a completed Serial baseline and parallel runs.",
        )
    else:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels = [f"{r['execution_mode']}\n({r['mpi_ranks']}r x {r['omp_threads']}t)" for r in speedup_rows]
        wall_sp = [float(r["speedup"]) for r in speedup_rows]
        kern_sp = [float(r.get("kernel_speedup") or 0.0) for r in speedup_rows]
        x = list(range(len(speedup_rows)))
        w = 0.35
        b1 = ax.bar([i - w / 2 for i in x], wall_sp, width=w, color="#1565c0", edgecolor="#222222", label="Wall-Clock Speedup")
        b2 = ax.bar([i + w / 2 for i in x], kern_sp, width=w, color="#00838f", edgecolor="#222222", label="Kernel-Only Speedup")
        ax.axhline(1.0, color="#c62828", linestyle="--", linewidth=1.2, label="Serial Baseline (1.0x)")
        for bar, val in list(zip(b1, wall_sp)) + list(zip(b2, kern_sp)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.2f}x", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Speedup (T_serial / T_parallel)")
        ax.set_xlabel("Configuration (ranks x threads)")
        ax.set_title(f"Chart 2: Speedup Analysis ({shelf_label})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c2, dpi=150)
        plt.close(fig)
    created.append(c2)

    # Chart 3: Parallel Efficiency
    c3 = out_dir / f"chart3_efficiency{suffix}.png"
    eff_rows = [r for r in subset if r["status"] == "COMPLETED" and r.get("efficiency_pct") is not None]
    if not eff_rows:
        _save_placeholder_chart(
            c3,
            f"Chart 3: Parallel Efficiency ({shelf_label})",
            "Parallel efficiency unavailable: requires a completed Serial baseline.",
        )
    else:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels = [f"{r['execution_mode']}\n(P={r['processing_units']})" for r in eff_rows]
        wall_ef = [float(r["efficiency_pct"]) for r in eff_rows]
        kern_ef = [float(r.get("kernel_efficiency_pct") or 0.0) for r in eff_rows]
        x = list(range(len(eff_rows)))
        w = 0.35
        b1 = ax.bar([i - w / 2 for i in x], wall_ef, width=w, color="#6a1b9a", edgecolor="#222222", label="Wall-Clock Efficiency (%)")
        b2 = ax.bar([i + w / 2 for i in x], kern_ef, width=w, color="#ad1457", edgecolor="#222222", label="Kernel-Only Efficiency (%)")
        ax.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="Ideal (100%)")
        for bar, val in list(zip(b1, wall_ef)) + list(zip(b2, kern_ef)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Parallel Efficiency (%) = (Speedup / P) x 100")
        ax.set_xlabel("Configuration (P = MPI ranks x OpenMP threads)")
        ax.set_title(f"Chart 3: Parallel Efficiency ({shelf_label})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c3, dpi=150)
        plt.close(fig)
    created.append(c3)

    # Chart 4: Thread Scaling (1, 2, 4, 8 OpenMP threads)
    c4 = out_dir / f"chart4_thread_scaling{suffix}.png"
    omp_rows = sorted(
        [
            r
            for r in subset
            if r["execution_mode"] == "OpenMP"
            and r["status"] == "COMPLETED"
            and r["avg_total_execution_time_s"] is not None
        ],
        key=lambda r: int(r["omp_threads"]),
    )
    if not omp_rows:
        _save_placeholder_chart(
            c4,
            f"Chart 4: OpenMP Thread Scaling ({shelf_label})",
            "No completed OpenMP thread-scaling measurements available (engine_omp not built/found).",
        )
    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        threads = [int(r["omp_threads"]) for r in omp_rows]
        wall_ms = [float(r["avg_total_execution_time_s"]) * 1000.0 for r in omp_rows]
        kern_ms = [float(r["avg_total_ms"] or 0.0) for r in omp_rows]
        ax.plot(threads, wall_ms, marker="o", linewidth=2, color="#ef6c00", label="Wall-Clock Time (ms)")
        ax.plot(threads, kern_ms, marker="s", linewidth=2, linestyle="--", color="#0277bd", label="Planner Kernel Time (ms/tick)")
        for t_cnt, w_ms in zip(threads, wall_ms):
            ax.annotate(f"{w_ms:.1f}", (t_cnt, w_ms), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_xticks(threads)
        ax.set_xlabel("OpenMP Thread Count")
        ax.set_ylabel("Execution Time (ms)")
        ax.set_title(f"Chart 4: OpenMP Thread Scaling ({shelf_label})")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c4, dpi=150)
        plt.close(fig)
    created.append(c4)

    # Chart 5: Kernel Performance (K1 BFS, K3 Auction, K4 A*)
    c5 = out_dir / f"chart5_kernel_performance{suffix}.png"
    kernel_rows = [r for r in subset if r["status"] == "COMPLETED"]
    if not kernel_rows:
        _save_placeholder_chart(
            c5,
            f"Chart 5: Kernel Performance ({shelf_label})",
            "No completed runs available to compare K1 (BFS), K3 (Auction), and K4 (A*) timings.",
        )
    else:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels = [f"{r['execution_mode']}\n({r['mpi_ranks']}r x {r['omp_threads']}t)" for r in kernel_rows]
        k1 = [float(r["avg_k1_ms"] or 0.0) for r in kernel_rows]
        k3 = [float(r["avg_k3_ms"] or 0.0) for r in kernel_rows]
        k4 = [float(r["avg_k4_ms"] or 0.0) for r in kernel_rows]
        x = list(range(len(kernel_rows)))
        w = 0.26
        ax.bar([i - w for i in x], k1, width=w, label="K1: BFS Distance Fields", color="#0277bd")
        ax.bar(x, k3, width=w, label="K3: Auction Assignment", color="#f9a825")
        ax.bar([i + w for i in x], k4, width=w, label="K4: A* Pathfinding", color="#c62828")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Average Per-Tick Kernel Time (ms)")
        ax.set_xlabel("Configuration")
        ax.set_title(f"Chart 5: Kernel Performance Breakdown ({shelf_label})")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c5, dpi=150)
        plt.close(fig)
    created.append(c5)

    return created


def generate_all_charts(
    rows: list[dict[str, Any]], charts_dir: str | Path = BENCH_DIR
) -> list[Path]:
    """Generate all 5 charts, supporting single or multiple warehouse sizes."""
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shelf_sizes = sorted({int(r["shelf_count"]) for r in rows})

    if not shelf_sizes:
        return _generate_charts_for_subset([], out_dir, "No Data", suffix="")

    if len(shelf_sizes) == 1:
        sc = shelf_sizes[0]
        subset = [r for r in rows if int(r["shelf_count"]) == sc]
        return _generate_charts_for_subset(subset, out_dir, f"{sc} Shelves", suffix="")

    created: list[Path] = []
    # 1. Generate dedicated chart set per warehouse size so none are omitted
    for sc in shelf_sizes:
        subset = [r for r in rows if int(r["shelf_count"]) == sc]
        created.extend(
            _generate_charts_for_subset(
                subset, out_dir, f"{sc} Shelves", suffix=f"_{sc}shelves"
            )
        )

    # 2. Generate grouped multi-size summary charts at the canonical 5 filenames
    created.extend(_generate_multi_size_summary_charts(rows, shelf_sizes, out_dir))
    return created


def _generate_multi_size_summary_charts(
    rows: list[dict[str, Any]],
    shelf_sizes: list[int],
    out_dir: Path,
) -> list[Path]:
    """Generate grouped comparison charts across all warehouse sizes."""
    created: list[Path] = []
    completed = [r for r in rows if r["status"] == "COMPLETED"]
    configs = []
    seen_cfg: set[tuple[str, int, int]] = set()
    for r in rows:
        key = (r["execution_mode"], int(r["mpi_ranks"]), int(r["omp_threads"]))
        if key not in seen_cfg:
            seen_cfg.add(key)
            configs.append(key)

    # Chart 1: Multi-size Wall-Clock Execution Time
    c1 = out_dir / "chart1_execution_time.png"
    if not completed:
        _save_placeholder_chart(c1, "Chart 1: Execution Time Comparison (All Sizes)", "No completed runs across any warehouse size.")
    else:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        x = list(range(len(configs)))
        w = 0.8 / max(1, len(shelf_sizes))
        for s_idx, sc in enumerate(shelf_sizes):
            vals = []
            for mode, mr, ot in configs:
                match = next(
                    (
                        r
                        for r in completed
                        if int(r["shelf_count"]) == sc
                        and r["execution_mode"] == mode
                        and int(r["mpi_ranks"]) == mr
                        and int(r["omp_threads"]) == ot
                    ),
                    None,
                )
                vals.append(
                    float(match["avg_total_execution_time_s"]) * 1000.0
                    if match and match["avg_total_execution_time_s"] is not None
                    else 0.0
                )
            offset = (s_idx - (len(shelf_sizes) - 1) / 2) * w
            ax.bar([i + offset for i in x], vals, width=w, label=f"{sc} Shelves")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}\n({mr}r x {ot}t)" for m, mr, ot in configs], fontsize=8)
        ax.set_ylabel("Wall-Clock Simulation Time (ms)")
        ax.set_title("Chart 1: Wall-Clock Execution Time Across Warehouse Sizes")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c1, dpi=150)
        plt.close(fig)
    created.append(c1)

    # Chart 2: Multi-size Speedup
    c2 = out_dir / "chart2_speedup.png"
    sp_rows = [r for r in completed if r.get("speedup") is not None]
    if not sp_rows:
        _save_placeholder_chart(c2, "Chart 2: Speedup Analysis (All Sizes)", "Speedup unavailable: requires a completed Serial baseline.")
    else:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for sc in shelf_sizes:
            sub = [r for r in sp_rows if int(r["shelf_count"]) == sc]
            if sub:
                ax.plot(
                    [f"{r['execution_mode']} {r['mpi_ranks']}x{r['omp_threads']}" for r in sub],
                    [float(r["speedup"]) for r in sub],
                    marker="o",
                    label=f"{sc} Shelves",
                )
        ax.axhline(1.0, color="#c62828", linestyle="--", linewidth=1.2, label="Serial Baseline (1.0x)")
        ax.set_ylabel("Wall-Clock Speedup (T_serial / T_parallel)")
        ax.set_title("Chart 2: Speedup Analysis Across Warehouse Sizes")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c2, dpi=150)
        plt.close(fig)
    created.append(c2)

    # Chart 3: Multi-size Efficiency
    c3 = out_dir / "chart3_efficiency.png"
    ef_rows = [r for r in completed if r.get("efficiency_pct") is not None]
    if not ef_rows:
        _save_placeholder_chart(c3, "Chart 3: Parallel Efficiency (All Sizes)", "Parallel efficiency unavailable: requires a completed Serial baseline.")
    else:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        for sc in shelf_sizes:
            sub = [r for r in ef_rows if int(r["shelf_count"]) == sc]
            if sub:
                ax.plot(
                    [f"{r['execution_mode']} (P={r['processing_units']})" for r in sub],
                    [float(r["efficiency_pct"]) for r in sub],
                    marker="s",
                    label=f"{sc} Shelves",
                )
        ax.axhline(100.0, color="#2e7d32", linestyle="--", linewidth=1.2, label="Ideal (100%)")
        ax.set_ylabel("Parallel Efficiency (%)")
        ax.set_title("Chart 3: Parallel Efficiency Across Warehouse Sizes")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c3, dpi=150)
        plt.close(fig)
    created.append(c3)

    # Chart 4: Multi-size OpenMP Thread Scaling
    c4 = out_dir / "chart4_thread_scaling.png"
    omp_all = [r for r in completed if r["execution_mode"] == "OpenMP" and r["avg_total_execution_time_s"] is not None]
    if not omp_all:
        _save_placeholder_chart(c4, "Chart 4: OpenMP Thread Scaling (All Sizes)", "No completed OpenMP runs available.")
    else:
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for sc in shelf_sizes:
            sub = sorted([r for r in omp_all if int(r["shelf_count"]) == sc], key=lambda r: int(r["omp_threads"]))
            if sub:
                ax.plot(
                    [int(r["omp_threads"]) for r in sub],
                    [float(r["avg_total_execution_time_s"]) * 1000.0 for r in sub],
                    marker="o",
                    label=f"{sc} Shelves",
                )
        ax.set_xlabel("OpenMP Thread Count")
        ax.set_ylabel("Wall-Clock Execution Time (ms)")
        ax.set_title("Chart 4: OpenMP Thread Scaling Across Warehouse Sizes")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c4, dpi=150)
        plt.close(fig)
    created.append(c4)

    # Chart 5: Multi-size Kernel Breakdown (averaged per shelf size across completed configs)
    c5 = out_dir / "chart5_kernel_performance.png"
    if not completed:
        _save_placeholder_chart(c5, "Chart 5: Kernel Performance (All Sizes)", "No completed runs available.")
    else:
        fig, ax = plt.subplots(figsize=(10, 5.2))
        x = list(range(len(shelf_sizes)))
        w = 0.25
        k1_vals, k3_vals, k4_vals = [], [], []
        for sc in shelf_sizes:
            sub = [r for r in completed if int(r["shelf_count"]) == sc]
            n_sub = max(1, len(sub))
            k1_vals.append(sum(float(r["avg_k1_ms"] or 0.0) for r in sub) / n_sub)
            k3_vals.append(sum(float(r["avg_k3_ms"] or 0.0) for r in sub) / n_sub)
            k4_vals.append(sum(float(r["avg_k4_ms"] or 0.0) for r in sub) / n_sub)
        ax.bar([i - w for i in x], k1_vals, width=w, label="K1: BFS Distance Fields", color="#0277bd")
        ax.bar(x, k3_vals, width=w, label="K3: Auction Assignment", color="#f9a825")
        ax.bar([i + w for i in x], k4_vals, width=w, label="K4: A* Pathfinding", color="#c62828")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{sc} Shelves" for sc in shelf_sizes])
        ax.set_ylabel("Average Per-Tick Kernel Time (ms)")
        ax.set_title("Chart 5: Kernel Performance Across Warehouse Sizes")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(c5, dpi=150)
        plt.close(fig)
    created.append(c5)

    return created


def _run_self_test() -> None:
    """Test availability checks, incomplete run exclusion, multi-size charts, and --charts-only."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        test_db = tmp / "bench_test.db"
        test_csv = tmp / "results.csv"
        test_charts = tmp / "charts"

        # 1. Incomplete simulation test (max_ticks=1 forces INCOMPLETE)
        inc_res = run_single_trial(
            cfg=BenchConfig("PyEngine", "py", 1, 1),
            shelf_count=12,
            robot_count=2,
            request_count=4,
            max_ticks=1,
            db_path=test_db,
        )
        assert inc_res["status"] == "INCOMPLETE"
        assert db.get_run(inc_res["run_id"], db_path=test_db)["status"] == "INCOMPLETE"

        # 2. Multi-size suite test (12 and 24 shelves)
        rows = run_benchmark_suite(
            shelf_counts=[12, 24],
            robot_count=4,
            request_count=2,
            trials=1,
            include_py=True,
            db_path=test_db,
            csv_path=test_csv,
            charts_dir=test_charts,
        )
        assert test_db.is_file()
        assert test_csv.is_file()
        for idx in range(1, 6):
            assert len(list(test_charts.glob(f"chart{idx}_*.png"))) >= 3  # canonical + 12 + 24
        py_rows = [r for r in rows if r["execution_mode"] == "PyEngine"]
        assert len(py_rows) == 2 and all(r["status"] == "COMPLETED" for r in py_rows)

        # 3. --charts-only regeneration from DB (incomplete run must remain excluded)
        charts_only_csv = tmp / "charts_only.csv"
        charts_only_dir = tmp / "charts_only"
        loaded_rows = load_rows_from_db(db_path=test_db)
        assert len(loaded_rows) == 2  # only the 2 COMPLETED PyEngine rows
        export_results_csv(loaded_rows, charts_only_csv)
        generate_all_charts(loaded_rows, charts_only_dir)
        assert charts_only_csv.is_file()
        for idx in range(1, 6):
            assert len(list(charts_only_dir.glob(f"chart{idx}_*.png"))) >= 3

        print("bench/run_bench.py self-test PASSED")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated benchmark runner & performance chart generator."
    )
    parser.add_argument(
        "--shelves",
        type=int,
        nargs="+",
        default=[24],
        help="Warehouse shelf counts to benchmark (e.g. 12 24 48).",
    )
    parser.add_argument("--robots", type=int, default=4, help="Number of robots.")
    parser.add_argument("--requests", type=int, default=12, help="Number of requests per trial.")
    parser.add_argument("--trials", type=int, default=3, help="Repeated trials per config.")
    parser.add_argument("--max-ticks", type=int, default=400, help="Max simulation ticks per trial.")
    parser.add_argument(
        "--schedule",
        choices=["static", "dynamic", "guided"],
        default="static",
        help="OpenMP schedule passed to the engine.",
    )
    parser.add_argument(
        "--include-py",
        action="store_true",
        help="Also run PyEngine fallback as a reference row.",
    )
    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="Regenerate results.csv and charts from existing SQLite records without running simulations.",
    )
    parser.add_argument("--db", type=Path, default=None, help="Path to SQLite database.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Output CSV path.")
    parser.add_argument("--charts-dir", type=Path, default=BENCH_DIR, help="Output charts directory.")
    parser.add_argument("--self-test", action="store_true", help="Run isolated self-test.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        _run_self_test()
        return 0

    if args.charts_only:
        rows = load_rows_from_db(db_path=args.db)
        export_results_csv(rows, args.csv)
        generate_all_charts(rows, args.charts_dir)
        print(f"Regenerated {args.csv} and charts from SQLite ({len(rows)} completed config row(s)).")
        return 0

    rows = run_benchmark_suite(
        shelf_counts=args.shelves,
        robot_count=args.robots,
        request_count=args.requests,
        trials=args.trials,
        max_ticks=args.max_ticks,
        omp_schedule=args.schedule,
        include_py=args.include_py,
        db_path=args.db,
        csv_path=args.csv,
        charts_dir=args.charts_dir,
    )
    for r in rows:
        t_str = (
            f"{r['avg_total_execution_time_s']:.4f}s"
            if r["avg_total_execution_time_s"] is not None
            else "N/A"
        )
        print(
            f"[{r['status']:11s}] {r['execution_mode']:10s} "
            f"{r['mpi_ranks']}r x {r['omp_threads']}t "
            f"shelves={r['shelf_count']} time={t_str} ({r['notes']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
