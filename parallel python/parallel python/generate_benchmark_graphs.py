"""Generate report-ready charts from benchmark_all_runs.csv.

The performance figures include only datasets with PASSED results for all four
implementations. Speedup is recomputed from the recorded seconds rather than
using a precomputed column from a separate file.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("Sequential", "OpenMP", "MPI", "CUDA")
COLORS = {
    "Sequential": "#34495e",
    "OpenMP": "#2878B5",
    "MPI": "#E07A25",
    "CUDA": "#2A9D69",
}


def load_complete_passed(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    grouped = defaultdict(dict)
    sizes = {}
    for row in rows:
        if row.get("status", "").strip().upper() != "PASSED":
            continue
        name = row["dataset"].strip()
        method = row["method"].strip()
        if method not in METHODS:
            continue
        grouped[name][method] = float(row["seconds"])
        sizes[name] = int(row["size"])

    complete = {
        name: measurements
        for name, measurements in grouped.items()
        if set(measurements) == set(METHODS)
    }
    if not complete:
        raise ValueError("No datasets passed in all four methods.")
    return rows, complete, sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=r"C:\Users\USER\Downloads\benchmark_all_runs.csv",
        help="Path to benchmark_all_runs.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent.parent / "outputs"),
        help="Directory for the generated PNG files",
    )
    args = parser.parse_args()
    source = Path(args.csv_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, datasets, sizes = load_complete_passed(source)
    points = sorted(datasets, key=lambda name: sizes[name])
    orders = [sizes[name] for name in points]
    sequential = [datasets[name]["Sequential"] for name in points]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.6), layout="constrained")
    for method in METHODS:
        ax.scatter(
            orders,
            [datasets[name][method] for name in points],
            s=27,
            alpha=0.82,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.45,
            label=method,
            zorder=3,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix order (n × n)")
    ax.set_ylabel("Execution time (seconds, log scale)")
    ax.set_title("Execution time across passed SuiteSparse matrices", loc="left", pad=12)
    ax.grid(True, which="major", color="#D9E0E7", linewidth=0.8)
    ax.grid(True, which="minor", color="#EDF1F4", linewidth=0.45)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.text(
        0,
        -0.19,
        f"Each point is one matrix; {len(points)} complete datasets, one run per method. "
        "Log scales are used on both axes.",
        transform=ax.transAxes,
        color="#52616B",
        fontsize=8.5,
    )
    fig.savefig(out / "execution_time_by_matrix_order.png", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.6), layout="constrained")
    for method in METHODS[1:]:
        speedups = [
            datasets[name]["Sequential"] / datasets[name][method]
            for name in points
        ]
        ax.scatter(
            orders,
            speedups,
            s=27,
            alpha=0.82,
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.45,
            label=method,
            zorder=3,
        )
    ax.axhline(1, color="#34495e", linewidth=1.1, linestyle="--", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix order (n × n)")
    ax.set_ylabel("Speedup (Sequential time / method time, log scale)")
    ax.set_title("Speedup relative to Sequential", loc="left", pad=12)
    ax.grid(True, which="major", color="#D9E0E7", linewidth=0.8)
    ax.grid(True, which="minor", color="#EDF1F4", linewidth=0.45)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.text(
        0,
        -0.19,
        "Values above 1 indicate a faster method than Sequential; below 1 indicate slower. "
        f"Each point is one of {len(points)} complete datasets.",
        transform=ax.transAxes,
        color="#52616B",
        fontsize=8.5,
    )
    fig.savefig(out / "speedup_by_matrix_order.png", facecolor="white")
    plt.close(fig)

    failed = sum(row.get("status", "").strip().upper() != "PASSED" for row in rows)
    print(f"Input rows: {len(rows)}")
    print(f"Non-passed rows excluded from the charts: {failed}")
    print(f"Complete passed datasets included: {len(points)}")
    print(f"PNG files saved in: {out.resolve()}")


if __name__ == "__main__":
    main()
