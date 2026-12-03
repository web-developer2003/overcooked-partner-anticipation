import numpy as np
import pandas as pd

from pa.data.dataset import ChunkDataset, window_frame_index


def toy(n_games=3, lens=(10, 23, 5)):
    rows, f = [], 0
    for g in range(n_games):
        for t in range(lens[g]):
            rows.append(dict(frame=f, game=g, step=2 * t, rule_id=g % 2, label_0=t % 8, label_1=-1,
                             lead_0=1, lead_1=-1, held_0=0, held_1=0, pot_0=0, pot_1=12))
            f += 1
    idx = pd.DataFrame(rows)
    # frame k is filled with the value k (mod 256) so we can read back which frame a window used
    frames = np.zeros((f, 2, 2, 3), dtype=np.uint8)
    for k in range(f):
        frames[k] = k % 256
    feats = np.zeros((2, 9, 5), np.float32)
    mats = np.zeros((2, 13, 3), np.float32)
    return idx, frames, feats, mats


def test_windows_never_see_the_future_or_other_games():
    idx, frames, feats, mats = toy()
    T, L = 4, 6
    for train in (False, True):
        ds = ChunkDataset(idx, np.ones(len(idx), bool), frames, feats, mats, T=T, L=L, train=train)
        seen = []
        for i in range(len(ds)):
            item = ds[i]
            vals = item["frames"][:, 0, 0, 0].numpy().astype(int)  # frame ids in the chunk
            win = vals[window_frame_index(0, L, T)]  # [L, T]
            rows = item["row"].numpy()
            for j in range(L):
                if not item["pos_valid"][j]:
                    assert (item["labels"][j] == -1).all()
                    continue
                r = rows[j]
                game_first = idx.frame[idx.game == idx.game[r]].min()
                assert win[j, -1] == r  # window ends exactly at its own position
                assert (win[j] <= r).all()  # nothing from the future
                assert (win[j] >= game_first).all()  # nothing from the previous game
                assert (np.diff(win[j]) >= 0).all()
                seen.append(r)
        if not train:
            assert sorted(seen) == list(range(len(idx)))  # eval tiling covers every row exactly once


def test_rule_override_changes_features_not_consistency_rules():
    idx, frames, feats, mats = toy()
    feats[0, 0, 0], feats[1, 0, 0] = 0.0, 1.0
    mats[0, 0, 0], mats[1, 0, 0] = 0.0, 1.0
    ds = ChunkDataset(idx, (idx.game == 0).to_numpy(), frames, feats, mats, T=2, L=4, train=False,
                      rule_override={0: 1})
    item = ds[0]
    assert item["rule_feats"][0, 0] == 1.0 and item["rule_mats"][0, 0] == 0.0


def test_augmentation_moves_the_kitchen_but_keeps_its_content():
    from pa.data.dataset import augment_chunk
    from pa.data.render import BACKGROUND

    rng = np.random.default_rng(0)
    fr = np.zeros((3, 10, 20, 3), np.uint8)
    fr[:] = BACKGROUND
    fr[:, 2:6, 1:5] = [10, 200, 30]  # a 4x4 object near the left edge
    fr[:, 3, 2] = [1, 2, 3]  # one distinct pixel to detect flips
    seen_flip = seen_shift = False
    for _ in range(30):
        out, flipped = augment_chunk(fr, rng)
        assert out.shape == fr.shape
        # same multiset of non-background pixels -> nothing cut off or wrapped into view
        assert (out != BACKGROUND).any(-1).sum() == (fr != BACKGROUND).any(-1).sum()
        ys, xs = np.nonzero((out[0] == [1, 2, 3]).all(-1))
        assert len(xs) == 1
        seen_flip |= flipped
        seen_shift |= not np.array_equal(out if not flipped else out[:, :, ::-1], fr)
        assert np.array_equal(out[0], out[2])  # one draw per chunk: every frame moves together
    assert seen_flip and seen_shift


def test_flip_swaps_same_row_pots():
    idx, frames, feats, mats = toy()
    idx["layout"] = "k"
    idx["pot_0"], idx["pot_1"] = 1, 5
    ds = ChunkDataset(idx, np.ones(len(idx), bool), frames, feats, mats, T=2, L=4, train=True,
                      augment=True, flip_swaps_pots={"k": True}, seed=0)
    orders = {tuple(ds[i]["pots"][0].tolist()) for i in range(len(ds)) for _ in range(3)}
    assert orders == {(1, 5), (5, 1)}
