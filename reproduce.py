"""Rebuild paper exhibits or run new experiments in isolated directories."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "vendor" / "DIRU"
ARCHIVE = ROOT / "results"


def run(folder, script, *args):
    print("Running", script, *args, flush=True)
    subprocess.run(
        [sys.executable, ROOT / script, *map(str, args)],
        cwd=folder,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg"),
        check=True,
    )


def train_lorenz(work):
    """Preserve seed order within each study. Serial execution avoids CPU contention."""
    run(work, "reference.py", *range(10))
    for seed in range(10):
        run(work, "bench.py", seed)
    for script in ("equivalence", "control", "saturation", "memory"):
        run(work, script + ".py")
    for seed in range(10):
        run(work, "holdout.py", seed)
    run(work, "delay.py")
    for width in (64, 144):
        run(work, "leak.py", width)
    for seed in range(10, 20):
        run(work, "confirm.py", seed)
    for first in range(0, 20, 5):
        run(work, "lstm.py", *range(first, first + 5))


def train_eeg(folder, data):
    folder.mkdir()
    run(folder, "eeg/prepare.py", data)
    run(folder, "eeg/check_reference.py", SOURCE, data)
    run(folder, "eeg/run.py", "aligned", 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        default="report",
        choices=["report", "lorenz", "eeg", "all"],
        help="report checks archived tables. Other tasks retrain from scratch.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Prepared Helsinki EDF directory with corrected annotations",
    )
    args = parser.parse_args()
    if args.task in ("eeg", "all"):
        if not args.data or not (args.data / "annotations_2017_A_fixed.csv").is_file():
            parser.error("Provide --data as described in eeg/README.md")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    dest = Path(mkdtemp(prefix=args.task + "-", dir=runs))
    print("Output directory", dest, flush=True)
    paper = dest / "paper"
    paper.mkdir()
    work = dest / "results"
    work.mkdir()
    eeg = work / "eeg"
    if args.task == "report":
        for path in (ARCHIVE / "lorenz").glob("*.csv"):
            shutil.copy(path, work)
        shutil.copytree(ROOT / "eeg" / "aligned", eeg / "aligned")
        shutil.copy(ROOT / "eeg" / "labels.csv", eeg)
    if args.task in ("lorenz", "all"):
        train_lorenz(work)
    if args.task != "eeg":
        run(work, "report.py")
    if args.task in ("eeg", "all"):
        train_eeg(eeg, args.data.resolve())
    if args.task != "lorenz":
        run(eeg, "eeg/analyze.py")
    if args.task == "report":
        for name in ("mse", "held", "confirmation", "eeg_performance", "eeg_cost"):
            table = name + ".tex"
            if (paper / table).read_text() != (ARCHIVE / "paper" / table).read_text():
                raise SystemExit(f"Paper mismatch in {table}. Inspect {paper}")
            print("Matched", table)
    print("Tables and figures", paper)


if __name__ == "__main__":
    main()
