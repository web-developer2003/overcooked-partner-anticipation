"""What kind of mistakes do the pixel models make, and does the main result hold by kitchen and by pair?

1. Error types. A chef's hands limit what it can do next (an empty-handed chef cannot add to a pot).
   Every prediction is therefore one of: correct; wrong but possible with what the chef holds;
   impossible with what the chef holds (the hands were misread).
2. Kitchen level. Rule minus vision-only accuracy in each held-out kitchen, with a bootstrap over the
   8 kitchens, plus how many of the 12 fold x seed runs favour the rule model.
3. Pair level. Games of one pair are not independent of each other, so the main difference is bootstrapped again
   over the 11 test pairs instead of the 63 test games.

    python scripts/error_analysis.py   ->  results/error_analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.events import HELD, SG, SUBGOALS  # noqa: E402
from pa.paths import CACHE, RUNS  # noqa: E402

FOLDS, SEEDS = range(4), range(3)
# subgoals that are possible with each held object (same held-object constraints as pa.data.rules.feasibility)
POSSIBLE = {
    "none": ["fetch_onion", "fetch_tomato", "fetch_dish", "start_cooking", "pick_up_soup"],
    "onion": ["add_to_pot", "place_on_counter"],
    "tomato": ["add_to_pot", "place_on_counter"],
    "dish": ["pick_up_soup", "place_on_counter"],
    "soup": ["serve", "place_on_counter"],
}


def load(model, fold, seed, split):
    z = np.load(RUNS / f"{model}_T8_f{fold}_s{seed}" / f"preds_{split}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    index = pd.read_parquet(CACHE / "index.parquet")
    held = index[["held_0", "held_1"]].to_numpy()
    ok = np.zeros((len(HELD), len(SUBGOALS)), dtype=bool)
    for h, goals in POSSIBLE.items():
        ok[HELD.index(h), [SG[g] for g in goals]] = True

    out = {"error_types": {}, "recall": {}, "kitchens": {}}
    for model in ("vision", "rule"):
        for split in ("seen", "unseen"):
            runs = [load(model, f, s, f"test_{split}") for f in FOLDS for s in SEEDS]
            pred = np.concatenate([r["probs"].argmax(1) for r in runs])
            true = np.concatenate([r["label"] for r in runs])
            h = np.concatenate([held[r["row"], r["chef"]] for r in runs])
            right, possible = pred == true, ok[h, pred]
            out["error_types"][f"{model}|{split}"] = dict(
                correct=float(right.mean()), possible_but_wrong=float((~right & possible).mean()),
                impossible=float((~right & ~possible).mean()), label_possible=float(ok[h, true].mean()))
            out["recall"][f"{model}|{split}"] = {g: float(right[true == i].mean()) for i, g in enumerate(SUBGOALS)}

    pair = index["pair"].to_numpy()
    out["pairs"] = {}
    for split in ("seen", "unseen"):
        d, who = [], []
        for f in FOLDS:
            a, b = ([load(m, f, s, f"test_{split}") for s in SEEDS] for m in ("rule", "vision"))
            hit = [np.mean([r["probs"].argmax(1) == r["label"] for r in runs], 0) for runs in (a, b)]
            d.append(hit[0] - hit[1])
            who.append(pair[a[0]["row"]])
        d, who = np.concatenate(d), np.concatenate(who)
        by = {q: d[who == q] for q in np.unique(who)}
        rng = np.random.default_rng(0)
        boot = [np.concatenate([by[q] for q in rng.choice(list(by), len(by))]).mean() for _ in range(2000)]
        out["pairs"][split] = dict(diff=float(d.mean()), ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                                   n_pairs=len(by), pairs_rule_better=int(sum(v.mean() > 0 for v in by.values())))

    wins = {}
    rows = []
    for split in ("seen", "unseen"):
        d = []
        for f in FOLDS:
            for s in SEEDS:
                a, b = load("rule", f, s, f"test_{split}"), load("vision", f, s, f"test_{split}")
                ra, rb = a["probs"].argmax(1) == a["label"], b["probs"].argmax(1) == b["label"]
                d.append(ra.mean() - rb.mean())
                if split == "unseen":
                    for k in np.unique(a["layout"]):
                        m = a["layout"] == k
                        rows.append(dict(kitchen=k, rule=ra[m].mean(), vision=rb[m].mean(),
                                         most_common_class=np.bincount(a["label"][m], minlength=8).max() / m.sum()))
        wins[split] = int((np.array(d) > 0).sum())
    k = pd.DataFrame(rows).groupby("kitchen").mean()
    diff = (k.rule - k.vision).to_numpy()
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(10_000)]
    out["kitchens"] = dict(
        per_kitchen=k.assign(diff=diff).to_dict("index"), mean_diff=float(diff.mean()),
        mean_diff_ci=[float(v) for v in np.percentile(boot, [2.5, 97.5])], runs_rule_better_of_12=wins)
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"error_types": out["error_types"], "pairs": out["pairs"], "kitchens": out["kitchens"]}, indent=1))


if __name__ == "__main__":
    main()
