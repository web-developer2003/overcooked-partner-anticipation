"""Metrics for next-subgoal anticipation: accuracy, macro-F1, NLL, ECE, lead-time curves, bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from pa.data.events import SUBGOALS

K = len(SUBGOALS)
# lead time is measured in environment steps (~6.6 steps per second)
LEAD_BINS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]
LEAD_NAMES = ["0", "1-2", "3-5", "6-10", "11-20", "21-40", ">40"]


def accuracy(probs, labels):
    return float((probs.argmax(1) == labels).mean()) if len(labels) else float("nan")


def macro_f1(probs, labels):
    if not len(labels):
        return float("nan")
    return float(f1_score(labels, probs.argmax(1), labels=list(range(K)), average="macro", zero_division=0))


def nll(probs, labels):
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-8, None)).mean())


def ece(probs, labels, n_bins: int = 15):
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def lead_curve(probs, labels, lead):
    out = {}
    for (lo, hi), name in zip(LEAD_BINS, LEAD_NAMES):
        m = (lead >= lo) & (lead <= hi)
        out[name] = {"acc": accuracy(probs[m], labels[m]), "n": int(m.sum())}
    return out


def bootstrap_ci(probs, labels, games, fn, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of fn over resampled test games (the independent unit)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(games)
    by_game = {g: np.flatnonzero(games == g) for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_game[g] for g in pick])
        vals.append(fn(probs[idx], labels[idx]))
    return [float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))]


def confusion(probs, labels):
    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (labels, probs.argmax(1)), 1)
    return cm


def metrics(p: dict, ci: bool = True, n_boot: int = 1000) -> dict:
    """p: dict with probs [N,K], label [N], lead [N], game [N] (as saved by pa.train)."""
    probs, labels, lead, games = p["probs"].astype(np.float64), p["label"], p["lead"], p["game"]
    out = {
        "n": int(len(labels)),
        "n_games": int(len(np.unique(games))),
        "acc": accuracy(probs, labels),
        "macro_f1": macro_f1(probs, labels),
        "nll": nll(probs, labels),
        "ece": ece(probs, labels),
        "lead": lead_curve(probs, labels, lead),
        "confusion": confusion(probs, labels).tolist(),
    }
    if ci and len(labels):
        out["acc_ci"] = bootstrap_ci(probs, labels, games, accuracy, n_boot)
        out["macro_f1_ci"] = bootstrap_ci(probs, labels, games, macro_f1, n_boot)
    return out
