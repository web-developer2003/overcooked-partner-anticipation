"""Run the experiment grid sequentially (resumable: finished runs are skipped).

Order: main comparison seed 0 -> ablations -> remaining main seeds, so partial results are usable.

    python scripts/run_grid.py                 # everything
    python scripts/run_grid.py --dry           # list jobs
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = [0, 1, 2, 3]


def jobs(epochs: int):
    out = []
    for f in FOLDS:  # main comparison, first seed
        out += [("vision", 8, f, 0), ("rule", 8, f, 0)]
    for f in FOLDS:  # ablations (one seed)
        out += [("film", 8, f, 0), ("cons", 8, f, 0), ("rule", 1, f, 0)]
    for s in (1, 2):  # remaining seeds of the main comparison
        for f in FOLDS:
            out += [("vision", 8, f, s), ("rule", 8, f, s)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--extra", default="--aux 1 --aug 0 --pool flatten",
                    help="settings shared by every run (fixed after the fold-0 design check)")
    a = ap.parse_args()
    todo = jobs(a.epochs)
    for i, (v, T, f, s) in enumerate(todo):
        name = f"{v}_T{T}_f{f}_s{s}"
        done = (ROOT / "runs" / name / "metrics.json").exists()
        print(f"[{i + 1}/{len(todo)}] {name} {'(done)' if done else ''}", flush=True)
        if done or a.dry:
            continue
        t = time.time()
        cmd = [sys.executable, "-m", "pa.train", "--variant", v, "--T", str(T), "--fold", str(f), "--seed", str(s),
               "--epochs", str(a.epochs), "--name", name] + a.extra.split()
        if (v, T, s) == ("rule", 8, 0) or (v, T, s) == ("vision", 8, 0):
            cmd.append("--save_model")  # kept for the demo
        with open(ROOT / "logs" / f"{name}.log", "w") as log:
            r = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"    exit {r.returncode} in {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
