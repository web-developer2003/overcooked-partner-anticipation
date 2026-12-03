"""Why do rules not help? Two diagnostics on the seed-0 models of every fold.

1. Kitchen probe: can a linear classifier read *which kitchen* (and therefore which recipe set) a frame
   comes from out of the vision-only model's GRU state? Games are split 50/50 for the probe, so the
   probe is tested on games it never saw. If yes, the recipe input is redundant on seen kitchens.
2. Rule sensitivity: how much do the rule-conditioned model's predictions move when the kitchen's
   recipe set is replaced by another kitchen's (total variation distance), and how different are the
   FiLM parameters of different recipe sets compared with their common part?

    python scripts/diagnostics.py   ->  results/diagnostics.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.dataset import ChunkDataset  # noqa: E402
from pa.data.rules import derangement  # noqa: E402
from pa.data.splits import FOLDS, fold_masks  # noqa: E402
from pa.infer import device, load_run  # noqa: E402
from pa.train import get_assign, load_cache  # noqa: E402


@torch.no_grad()
def states(model, ds, dev, every=4):
    """GRU state h (before FiLM) for every `every`-th position, with the row it belongs to."""
    H, rows = [], []
    for i in range(len(ds)):
        b = ds[i]
        h = model.temporal(b["frames"][None].to(dev))[0]
        keep = b["pos_valid"].numpy() & (np.arange(len(h)) % every == 0)
        H.append(h.cpu().numpy()[keep])
        rows.append(b["row"].numpy()[keep])
    return np.concatenate(H), np.concatenate(rows)


@torch.no_grad()
def rule_sensitivity(model, ds, dev, shuffle):
    tv = []
    feats = torch.from_numpy(ds.rule_feats).to(dev)
    for i in range(len(ds)):
        b = ds[i]
        h = model.temporal(b["frames"][None].to(dev))
        rid = int(b["rule_id"])
        p = model.heads(h, feats[rid][None])[0].softmax(-1)
        q = model.heads(h, feats[shuffle[rid]][None])[0].softmax(-1)
        valid = b["labels"][None].to(dev) >= 0
        tv.append((0.5 * (p - q).abs().sum(-1))[valid].cpu().numpy())
    return float(np.concatenate(tv).mean())


def main():
    dev = device()
    index, frames, rule_feats, rule_mats = load_cache()
    assign = get_assign(index)
    shuffle = derangement(list(range(len(rule_feats))), seed=0)
    out = {}
    for fold in range(4):
        m = fold_masks(index, fold, assign)
        mk = lambda rows: ChunkDataset(index, rows, frames, rule_feats, rule_mats, T=8, L=64, train=False)  # noqa: E731
        seen_ds, unseen_ds = mk(m["test_seen"]), mk(m["test_unseen"])
        res = {}
        vis = load_run(f"vision_T8_f{fold}_s0", dev)
        H, rows = states(vis, seen_ds, dev)
        kitchen = index["layout"].to_numpy()[rows]
        games = index["game"].to_numpy()[rows]
        ug = np.unique(games)
        rng = np.random.default_rng(0)
        train_games = set(rng.choice(ug, len(ug) // 2, replace=False))
        tr = np.array([g in train_games for g in games])
        probe = LogisticRegression(max_iter=2000).fit(H[tr], kitchen[tr])
        res["kitchen_probe_acc"] = float(probe.score(H[~tr], kitchen[~tr]))
        res["kitchen_probe_chance"] = float(np.max(np.unique(kitchen[~tr], return_counts=True)[1]) / (~tr).sum())
        rule = load_run(f"rule_T8_f{fold}_s0", dev)
        res["rule_tv_seen"] = rule_sensitivity(rule, seen_ds, dev, shuffle)
        res["rule_tv_unseen"] = rule_sensitivity(rule, unseen_ds, dev, shuffle)
        with torch.no_grad():
            g, b = rule.rules(torch.from_numpy(rule_feats).to(dev))
            film = torch.cat([g, b], 1).cpu().numpy()
        res["film_common_norm"] = float(np.linalg.norm(film.mean(0) - np.r_[np.ones(g.shape[1]), np.zeros(b.shape[1])]))
        res["film_between_set_std"] = float(np.linalg.norm(film.std(0)))
        out[f"fold{fold}"] = res
        print(fold, FOLDS[fold], {k: round(v, 3) for k, v in res.items()}, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "diagnostics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
