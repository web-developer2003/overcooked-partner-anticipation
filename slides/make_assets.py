"""Collect the numbers and pictures the slide deck uses → slides/assets/ and slides/data.json.

    python slides/make_assets.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"  # render off-screen
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import pygame  # noqa: E402

import live  # noqa: E402
from pa.data.events import SUBGOALS  # noqa: E402
from pa.data.splits import FOLDS, SHORT  # noqa: E402
from pa.train import load_cache  # noqa: E402

OUT = ROOT / "slides" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
LEADS = ["0", "1-2", "3-5", "6-10", "11-20", "21-40", ">40"]


def numbers():
    df = pd.read_csv(ROOT / "results" / "all_runs.csv")
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    diag = json.loads((ROOT / "results" / "diagnostics.json").read_text())
    index, frames, _, _ = load_cache()

    main = {}
    for k in ("frequency", "markov", "symbolic", "vision", "rule"):
        for split in ("seen", "unseen"):
            d = df[(df.key == k) & (df.split == split)]
            main[f"{k}|{split}"] = dict(acc=d.acc.mean(), std=d.acc.std(ddof=0), nll=d.nll.mean(), ece=d.ece.mean(),
                                        runs=len(d), lead=[d[f"lead_{b}"].mean() for b in LEADS])
    labels = pd.concat([index.label_0, index.label_1])
    labels = labels[labels >= 0]
    balance = (labels.value_counts(normalize=True).sort_index()).tolist()
    return dict(
        main=main, leads=LEADS, tests=summary["tests"], per_kitchen=summary["per_kitchen_unseen"], diag=diag,
        subgoals=[s.replace("_", " ") for s in SUBGOALS], balance=balance,
        folds=[[SHORT[k] for k in f] for f in FOLDS], kitchens={k: SHORT[k] for k in SHORT},
        counts=dict(frames=len(index), games=int(index.game.nunique()), pairs=int(index.pair.nunique()),
                    chef_frames=int(len(labels)), kitchens=len(SHORT)),
    )


def save_surface(surf, path):
    pygame.image.save(surf, str(path))


def model_frames(layout="counter_circuit", start=400):
    """8 consecutive model-input frames (75×195), upscaled ×4 with nearest neighbour."""
    index, frames, _, _ = load_cache()
    g = index[index.layout == layout].sort_values(["game", "frame"])
    g = g[g.game == g.game.iloc[0]]
    rows = g.frame.to_numpy()[len(g) // 2: len(g) // 2 + 8]  # 8 frames from the middle of the game
    for i, r in enumerate(rows):
        img = Image.fromarray(np.asarray(frames[r]))
        img.resize((img.width * 4, img.height * 4), Image.NEAREST).save(OUT / f"frame_{i}.png")


def demo_shots():
    """A screenshot of the live demo in watch mode at a moment where both chefs' next subgoal is shown."""
    shots = {}
    for seen in (False, True):
        app = live.Live("counter_circuit", ["vision", "rule"], watch=True, seen=seen)
        best = None
        while not app.finished:
            app.tick()
            if app.step % 2 or app.step < 120:
                continue
            truth = [int(app.truth[p][0][app.step]) for p in range(2)]
            hits = sum(int(app.probs[m][p].argmax() == truth[p]) for m in app.models for p in range(2) if truth[p] >= 0)
            if best is None or hits > best[0]:
                best = (hits, app.step)
        # replay to the chosen step and draw it
        app.reset()
        while app.step < best[1]:
            app.tick()
        app.draw()
        name = "demo_seen.png" if seen else "demo_unseen.png"
        save_surface(app.screen, OUT / name)
        shots[name] = dict(step=best[1], hits=best[0])
        if not seen:  # a large clean render of the same kitchen for the title slide
            from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
            vis = StateVisualizer(tile_size=72, is_rendering_hud=False, cooking_timer_font_size=30)
            save_surface(vis.render_state(app.state_obj(), app.grid), OUT / "kitchen_big.png")
    return shots


if __name__ == "__main__":
    data = numbers()
    model_frames()
    data["demo_shots"] = demo_shots()
    (ROOT / "slides" / "data.json").write_text(json.dumps(data, indent=1, default=float))
    print(json.dumps(data["counts"]), data["demo_shots"])
