"""Non-visual baselines, written in the same prediction format as pa.train.

    frequency  train-set class frequencies (constant prediction)
    markov     P(next subgoal | the same chef's previous subgoal), Laplace-smoothed
    symbolic   behaviour cloning [3]: MLP on overcooked_ai's 96-d featurize_state of the chef
               (privileged: reads the simulator state, not pixels)

    python -m pa.baselines            # all folds, 3 seeds for the symbolic MLP
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pa.data.splits import fold_masks
from pa.evaluate import K, metrics
from pa.paths import CACHE, RUNS
from pa.train import get_assign


def rows_for(index: pd.DataFrame, mask: np.ndarray) -> dict:
    """Flatten (row, chef) pairs with a label into arrays."""
    out = {k: [] for k in ("row", "chef", "label", "lead", "prev")}
    for c in (0, 1):
        m = mask & (index[f"label_{c}"].to_numpy() >= 0)
        r = np.flatnonzero(m)
        out["row"].append(r)
        out["chef"].append(np.full(len(r), c))
        out["label"].append(index[f"label_{c}"].to_numpy()[r])
        out["lead"].append(index[f"lead_{c}"].to_numpy()[r])
        out["prev"].append(index[f"prev_{c}"].to_numpy()[r])
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["game"] = index["game"].to_numpy()[out["row"]]
    out["layout"] = index["layout"].to_numpy()[out["row"]]
    out["step"] = index["step"].to_numpy()[out["row"]]
    return out


def frequency(train, test):
    f = np.bincount(train["label"], minlength=K) + 1.0
    return np.tile(f / f.sum(), (len(test["label"]), 1))


def markov(train, test):
    counts = np.ones((K + 1, K))  # prev = -1 (no subgoal yet) maps to row K
    np.add.at(counts, (np.where(train["prev"] < 0, K, train["prev"]), train["label"]), 1)
    P = counts / counts.sum(1, keepdims=True)
    return P[np.where(test["prev"] < 0, K, test["prev"])]


def symbolic(train, val, test, sym, seed, epochs=40):
    torch.manual_seed(seed)
    X = lambda d: sym[d["row"], d["chef"]]  # noqa: E731
    mu, sd = X(train).mean(0), X(train).std(0) + 1e-6
    to_t = lambda d: torch.from_numpy((X(d) - mu) / sd).float()  # noqa: E731
    xtr, ytr = to_t(train), torch.from_numpy(train["label"])
    xva, yva = to_t(val), torch.from_numpy(val["label"])
    net = nn.Sequential(nn.Linear(xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.1),
                        nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, K))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]
            loss = nn.functional.cross_entropy(net(xtr[j]), ytr[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.cross_entropy(net(xva), yva).item()
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    with torch.no_grad():
        return net(to_t(test)).softmax(-1).numpy()


def save(name, split, test, probs):
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    p = {k: test[k] for k in ("row", "chef", "label", "lead", "game", "layout", "step")}
    p["probs"] = probs.astype(np.float32)
    np.savez_compressed(out / f"preds_{split}.npz", **p)
    return metrics(p)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    index = pd.read_parquet(CACHE / "index.parquet")
    sym = np.load(CACHE / "symbolic.npy")
    assign = get_assign(index)
    for fold in a.folds:
        m = fold_masks(index, fold, assign)
        tr, va = rows_for(index, m["train"]), rows_for(index, m["val"])
        runs = {"frequency_f{f}": lambda te, s: frequency(tr, te), "markov_f{f}": lambda te, s: markov(tr, te)}
        for split in ("test_seen", "test_unseen"):
            te = rows_for(index, m[split])
            for tmpl, fn in runs.items():
                name = tmpl.format(f=fold)
                r = save(name, split, te, fn(te, 0))
                _dump(name, split, r)
            for seed in a.seeds:
                name = f"symbolic_f{fold}_s{seed}"
                r = save(name, split, te, symbolic(tr, va, te, sym, seed))
                _dump(name, split, r)


def _dump(name, split, r):
    path = RUNS / name / "metrics.json"
    d = json.load(open(path)) if path.exists() else {"results": {}}
    d["results"][split] = r
    json.dump(d, open(path, "w"), indent=1)
    print(name, split, {k: round(r[k], 4) for k in ("acc", "macro_f1", "nll")}, flush=True)


if __name__ == "__main__":
    main()
