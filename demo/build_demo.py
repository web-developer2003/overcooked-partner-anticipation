"""Build the self-contained replay demo (demo/index.html) from trained fold models.

For every kitchen, one game of a test pair (never used for training) is replayed twice: with the models of
the fold in which that kitchen was held out (unseen kitchen) and with the models of a fold that trained on
other pairs' games in that kitchen (seen kitchen).

    python demo/build_demo.py [--seed 0]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.splits import FOLDS, SHORT  # noqa: E402
from pa.infer import load_run, predict_frames  # noqa: E402
from pa.train import get_assign, load_cache  # noqa: E402


def webp_uri(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="WEBP", lossless=True, quality=100, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def pick_game(index, layout, assign):
    """The test-pair game of this kitchen with the median number of labelled frames."""
    g = index[(index.layout == layout) & (index.pair.map(assign) == "test")]
    n = g.groupby("game").size()
    return int(n.sort_values().index[len(n) // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    index, frames, rule_feats, _ = load_cache()
    names = np.load(ROOT / "data" / "cache" / "rules.npz")["names"]
    assign = get_assign(index)
    games = []
    models = {f: {m: load_run(f"{m}_T8_f{f}_s{a.seed}") for m in ("vision", "rule")} for f in range(len(FOLDS))}
    for fold, held in enumerate(FOLDS):
        seen_fold = (fold + 1) % len(FOLDS)  # a fold whose models trained on this kitchen (other pairs' games)
        for layout in held:
            gid = pick_game(index, layout, assign)
            g = index[index.game == gid].sort_values("frame")
            fr = np.asarray(frames[g.frame.to_numpy()])
            rid = int(g.rule_id.iloc[0])
            pred = {mode: {m: np.round(predict_frames(net, fr, rule_feats[rid]), 3).tolist()
                           for m, net in models[f].items()}
                    for mode, f in (("unseen", fold), ("seen", seen_fold))}
            rules = json.loads(str(names[rid]))
            games.append(dict(
                kitchen=layout, short=SHORT[layout], folds={"unseen": fold, "seen": seen_fold},
                trial=str(g.trial_id.iloc[0]), rules=rules, steps=g.step.tolist(),
                label=g[["label_0", "label_1"]].to_numpy().tolist(), lead=g[["lead_0", "lead_1"]].to_numpy().tolist(),
                frames=[webp_uri(f) for f in fr], pred=pred,
            ))
            print(layout, len(fr), "frames", flush=True)
    order = [l for l in SHORT]  # alphabetical kitchen order for the tabs
    games.sort(key=lambda d: order.index(d["kitchen"]))
    payload = json.dumps({"games": games}, separators=(",", ":"))
    body = (ROOT / "demo" / "template.html").read_text().replace("/*__DATA__*/null", payload)
    (ROOT / "demo" / "artifact.html").write_text(body)  # page content only (Artifact publishing)
    (ROOT / "demo" / "index.html").write_text("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                                             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">"
                                             "</head><body>\n" + body + "\n</body></html>\n")
    print(f"demo/index.html: {len(body) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
