"""Failure-case pictures for the poster: real model-input frames from counter_circuit test games.

The same frame is read by vision-only models that never trained on this kitchen (fold 1) and by ones that did
(fold 2), both seed 0. Needs runs/ and data/cache/. Other numbers come from slides/data.json and
results/error_analysis.json (python slides/make_assets.py, python scripts/error_analysis.py).

    python poster/make_assets.py   ->  poster/assets/fail_*.png, poster/assets/examples.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.events import HELD, SUBGOALS  # noqa: E402
from pa.paths import CACHE, RUNS  # noqa: E402

OUT = ROOT / "poster" / "assets"
EXAMPLES = [(22575, 0), (49617, 0)]  # (frame row, chef): one misread hand, one wrong goal


def prediction(run, split, row, chef):
    z = np.load(RUNS / run / f"preds_{split}.npz", allow_pickle=True)
    i = np.flatnonzero((z["row"] == row) & (z["chef"] == chef))[0]
    k = int(z["probs"][i].argmax())
    return dict(goal=SUBGOALS[k], p=float(z["probs"][i][k]), true=SUBGOALS[int(z["label"][i])], lead=int(z["lead"][i]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(CACHE / "index.parquet")
    frames = np.load(CACHE / "frames.npy", mmap_mode="r")
    out = []
    for n, (row, chef) in enumerate(EXAMPLES):
        img = Image.fromarray(np.asarray(frames[row])[:, :120])  # counter_circuit is 8x5 tiles; crop the padding
        img.resize((img.width * 8, img.height * 8), Image.NEAREST).save(OUT / f"fail_{n}.png")
        out.append(dict(row=row, chef="blue" if chef == 0 else "green", held=HELD[int(index[f"held_{chef}"].iloc[row])],
                        unseen=prediction("vision_T8_f1_s0", "test_unseen", row, chef),
                        seen=prediction("vision_T8_f2_s0", "test_seen", row, chef)))
    (OUT / "examples.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
