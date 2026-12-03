import itertools

import numpy as np
import pandas as pd

from pa.data.splits import FOLDS, LAYOUTS, fold_masks, pair_split


def toy_index():
    rows = []
    for p in range(43):
        for layout in LAYOUTS:
            for step in range(0, 6, 2):
                rows.append(dict(pair=f"pair{p}", layout=layout, game=p * 8 + LAYOUTS.index(layout), step=step))
    return pd.DataFrame(rows)


def test_every_kitchen_held_out_exactly_once():
    flat = list(itertools.chain(*FOLDS))
    assert sorted(flat) == sorted(LAYOUTS) and len(flat) == len(set(flat))


def test_pair_split_is_disjoint_and_balanced():
    idx = toy_index()
    games = idx.drop_duplicates("game")
    assign = pair_split(games)
    assert set(assign) == set(idx.pair)
    assert sum(v == "test" for v in assign.values()) == 11 and sum(v == "val" for v in assign.values()) == 4
    for fold in range(-1, 4):
        m = fold_masks(idx, fold, assign)
        pairs = {k: set(idx.pair[v]) for k, v in m.items()}
        assert not pairs["train"] & (pairs["test_seen"] | pairs["test_unseen"] | pairs["val"])
        assert not pairs["val"] & (pairs["test_seen"] | pairs["test_unseen"])


def test_held_out_kitchens_never_in_train_or_val():
    idx = toy_index()
    assign = pair_split(idx.drop_duplicates("game"))
    for fold in range(4):
        m = fold_masks(idx, fold, assign)
        assert set(idx.layout[m["train"]]).isdisjoint(FOLDS[fold])
        assert set(idx.layout[m["val"]]).isdisjoint(FOLDS[fold])
        assert set(idx.layout[m["test_unseen"]]) == set(FOLDS[fold])
        assert set(idx.layout[m["test_seen"]]).isdisjoint(FOLDS[fold])
        # every row belongs to at most one split
        assert (np.sum([v.astype(int) for v in m.values()], axis=0) <= 1).all()
    assert fold_masks(idx, -1, assign)["test_unseen"].sum() == 0
