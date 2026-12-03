"""Pair-disjoint train/val/test split and leave-two-kitchens-out folds.

The independent unit is the game and the human pair: every game of a pair lands in one split.
Unseen-kitchen tests hold out whole kitchens (both from training and from validation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAYOUTS = [
    "asymmetric_advantages_tomato",
    "counter_circuit",
    "cramped_corridor",
    "inverse_marshmallow_experiment",
    "marshmallow_experiment",
    "marshmallow_experiment_coordination",
    "soup_coordination",
    "you_shall_not_pass",
]
# each kitchen is held out exactly once; the two marshmallow kitchens share a recipe set and are split
FOLDS = [
    ["asymmetric_advantages_tomato", "marshmallow_experiment_coordination"],
    ["counter_circuit", "marshmallow_experiment"],
    ["cramped_corridor", "inverse_marshmallow_experiment"],
    ["soup_coordination", "you_shall_not_pass"],
]
SHORT = {
    "asymmetric_advantages_tomato": "asym_adv",
    "counter_circuit": "counter_circ",
    "cramped_corridor": "cramped_corr",
    "inverse_marshmallow_experiment": "inv_marsh",
    "marshmallow_experiment": "marsh",
    "marshmallow_experiment_coordination": "marsh_coord",
    "soup_coordination": "soup_coord",
    "you_shall_not_pass": "ysnp",
}


def pair_split(games: pd.DataFrame, seed: int = 0, n_test: int = 11, n_val: int = 4,
               min_test_games: int = 6, min_val_games: int = 2) -> dict[str, str]:
    """games: one row per game with columns pair, layout. Returns {pair: 'train'|'val'|'test'}.

    Redraws until every kitchen has at least min_test_games test games and min_val_games val games.
    """
    pairs = sorted(games["pair"].unique())
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        perm = [pairs[i] for i in rng.permutation(len(pairs))]
        assign = {p: "test" for p in perm[:n_test]}
        assign.update({p: "val" for p in perm[n_test:n_test + n_val]})
        assign.update({p: "train" for p in perm[n_test + n_val:]})
        split = games["pair"].map(assign)
        counts = pd.crosstab(games["layout"], split)
        if (counts.get("test", 0) >= min_test_games).all() and (counts.get("val", 0) >= min_val_games).all():
            return assign
    raise RuntimeError("could not find a balanced pair split")


def fold_masks(index: pd.DataFrame, fold: int, assign: dict[str, str]) -> dict[str, np.ndarray]:
    """Boolean row masks over the frame index for one fold (fold=-1: every kitchen is seen)."""
    held_out = set(FOLDS[fold]) if fold >= 0 else set()
    split = index["pair"].map(assign).to_numpy()
    unseen = index["layout"].isin(held_out).to_numpy()
    return {
        "train": (split == "train") & ~unseen,
        "val": (split == "val") & ~unseen,
        "val_unseen": (split == "val") & unseen,  # model-design checks only; never the test pairs
        "test_seen": (split == "test") & ~unseen,
        "test_unseen": (split == "test") & unseen,
    }
