"""
Measures the real speedup of MPI, OpenMP and both together on synthetic files.

    python run_benchmark.py --files 100000

It starts itself again under `mpiexec` for each configuration. Reported times cover sending the
files to the processes, classifying them and collecting the scores.
"""

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

# (name, processes, threads per process)
CONFIGURATIONS = [
    ("Sequential", 1, 1),
    ("MPI", 2, 1), ("MPI", 4, 1), ("MPI", 8, 1),
    ("OpenMP", 1, 2), ("OpenMP", 1, 4), ("OpenMP", 1, 8),
    ("Hybrid", 2, 2), ("Hybrid", 2, 4), ("Hybrid", 4, 2),
]


def measure(files: int, threads: int, repeats: int) -> None:
    from mpi4py import MPI

    from src.parallel import Batch, classify_batch
    from src.utils import generate_synthetic_dataset

    comm = MPI.COMM_WORLD
    root = comm.rank == 0
    batch = Batch.from_files(generate_synthetic_dataset(files)) if root else None
    # the first call compiles, so it is not timed
    classify_batch(comm, batch, threads)
    seconds = []
    for _ in range(repeats):
        comm.Barrier()
        start = time.perf_counter()
        classify_batch(comm, batch, threads)
        seconds.append(time.perf_counter() - start)
    if root:
        print(json.dumps({"seconds": statistics.median(seconds), "bytes": len(batch.content)}))


def launch(processes: int, threads: int, args: argparse.Namespace) -> dict:
    beside_python = Path(sys.executable).with_name("mpiexec")
    mpiexec = str(beside_python) if beside_python.exists() else shutil.which("mpiexec")
    if not mpiexec:
        sys.exit("mpiexec not found: run `pip install -r requirements.txt` first")
    command = [
        mpiexec, "-n", str(processes), sys.executable, __file__, "--worker",
        "--threads", str(threads), "--files", str(args.files), "--repeats", str(args.repeats),
    ]
    # Open MPI would otherwise tie each process, and all its threads, to one core
    env = {**os.environ, "PRTE_MCA_hwloc_default_binding_policy": "none", "NUMBA_NUM_THREADS": str(threads)}
    run = subprocess.run(command, capture_output=True, text=True, env=env)
    if run.returncode != 0:
        sys.exit(f"{processes} processes x {threads} threads failed:\n{run.stderr}")
    return json.loads(run.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=9, help="the median run is reported")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        measure(args.files, args.threads, args.repeats)
        return

    rows, baseline = [], None
    for name, processes, threads in CONFIGURATIONS:
        result = launch(processes, threads, args)
        if baseline is None:
            baseline = result["seconds"]
            print(f"{args.files:,} files, {result['bytes'] / 1e6:.0f} MB, {os.cpu_count()} cores\n")
            print(f"{'Mode':<12}{'Processes':>10}{'Threads':>9}{'Time':>11}{'Speedup':>9}{'Efficiency':>12}")
        speedup = baseline / result["seconds"]
        efficiency = speedup / (processes * threads)
        print(f"{name:<12}{processes:>10}{threads:>9}{result['seconds'] * 1000:>8.1f} ms{speedup:>8.2f}x{efficiency:>12.0%}", flush=True)
        rows.append([name, processes, threads, result["seconds"], speedup, efficiency])

    output = Path("results/benchmark.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["mode", "processes", "threads", "seconds", "speedup", "efficiency"])
        writer.writerows(rows)
    print(f"\nSaved to {output}")


if __name__ == "__main__":
    main()
