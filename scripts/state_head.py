"""Does the model read the chefs' hands and the pots correctly in a kitchen it has never seen?

Every variant trains a state head that reads, from the same visual-history state h as the forecast, what each
chef holds (5 classes) and what is in each pot (13 classes). This script measures that reading directly on the
test games, for seen and unseen kitchens (seed-0 models), next to always answering the most common class.

    python scripts/state_head.py   ->  results/state_head.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.dataset import ChunkDataset  # noqa: E402
from pa.data.rules import POT_ABSENT  # noqa: E402
from pa.data.splits import fold_masks  # noqa: E402
from pa.infer import device, load_run  # noqa: E402
from pa.train import get_assign, load_cache  # noqa: E402


@torch.no_grad()
def read(model, ds, dev):
    """Arrays over labelled chef-frames: held prediction, held truth, forecast hit; and over real pots."""
    hp, ht, hit, pp, pt = [], [], [], [], []
    for i in range(len(ds)):
        b = ds[i]
        logits, aux = model.heads(model.temporal(b["frames"][None].to(dev)), b["rule_feats"][None].to(dev))
        valid = (b["labels"] >= 0).numpy()
        held = aux["held"][0].argmax(-1).cpu().numpy()
        hp.append(held[valid])
        ht.append(b["held"].numpy()[valid])
        hit.append((logits[0].argmax(-1).cpu() == b["labels"]).numpy()[valid])
        pots, true = aux["pots"][0].argmax(-1).cpu().numpy(), b["pots"].numpy()
        ok = b["pos_valid"].numpy()[:, None] & (true != POT_ABSENT)
        pp.append(pots[ok])
        pt.append(true[ok])
    return [np.concatenate(x) for x in (hp, ht, hit, pp, pt)]


def main():
    dev = device()
    index, frames, rule_feats, rule_mats = load_cache()
    assign = get_assign(index)
    acc = {}
    for name in ("vision", "rule"):
        for split in ("seen", "unseen"):
            parts = []
            for fold in range(4):
                m = fold_masks(index, fold, assign)[f"test_{split}"]
                ds = ChunkDataset(index, m, frames, rule_feats, rule_mats, T=8, L=64, train=False)
                parts.append(read(load_run(f"{name}_T8_f{fold}_s0", dev), ds, dev))
            hp, ht, hit, pp, pt = [np.concatenate(x) for x in zip(*parts)]
            right = hp == ht
            acc[f"{name}|{split}"] = dict(
                held_acc=float(right.mean()), held_majority=float(np.bincount(ht).max() / len(ht)),
                pot_acc=float((pp == pt).mean()), pot_majority=float(np.bincount(pt).max() / len(pt)),
                forecast_acc=float(hit.mean()), forecast_acc_when_held_right=float(hit[right].mean()),
                forecast_acc_when_held_wrong=float(hit[~right].mean()), n=int(len(ht)))
            print(name, split, {k: round(v, 3) for k, v in acc[f"{name}|{split}"].items()}, flush=True)
    (ROOT / "results" / "state_head.json").write_text(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()
