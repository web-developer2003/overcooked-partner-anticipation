"""Chunked dataset: L consecutive prediction positions of one game plus T-1 frames of history.

Every frame in a chunk is encoded once; the model then forms the T-frame window of each position.
Position j of a chunk starting at s predicts from frames s+j-T+1 .. s+j (never later). Frames before
the first frame of a game are replaced by that first frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class ChunkDataset(Dataset):
    def __init__(self, index: pd.DataFrame, rows: np.ndarray, frames: np.ndarray, rule_feats: np.ndarray,
                 rule_mats: np.ndarray, T: int = 8, L: int = 32, train: bool = True,
                 rule_override: dict[int, int] | None = None, augment: bool = False,
                 flip_swaps_pots: dict[str, bool] | None = None, seed: int = 0):
        """index: full frame index (sorted by frame); rows: boolean mask of the games to use.

        augment: random horizontal flip and random shift of the kitchen inside the padded canvas (one draw
        per chunk). flip_swaps_pots[layout] says whether a flip swaps the order of the two pots.
        """
        self.frames, self.T, self.L, self.train = frames, T, L, train
        self.augment, self.rng = augment, np.random.default_rng(seed)
        self.flip_swaps_pots = flip_swaps_pots or {}
        self.rule_feats, self.rule_mats = rule_feats, rule_mats
        self.rule_override = rule_override or {}
        sub = index[rows]
        cols = ["label_0", "label_1", "lead_0", "lead_1", "held_0", "held_1", "pot_0", "pot_1"]
        self.arr = {c: index[c].to_numpy() for c in cols}
        self.games = []  # (first_row, n_rows, rule_id)
        for _, g in sub.groupby("game", sort=True):
            r = g["frame"].to_numpy()
            assert np.all(np.diff(r) == 1), "game frames must be contiguous"
            self.games.append((int(r[0]), len(r), int(g["rule_id"].iloc[0])))
        self.game_layout = [index["layout"].iloc[first] if "layout" in index else None for first, _, _ in self.games]
        self.resample(np.random.default_rng(0))

    def resample(self, rng: np.random.Generator):
        """Tile every game into chunks of L positions; in training the tiling gets a random offset."""
        items = []
        for gi, (_, n, _) in enumerate(self.games):
            off = int(rng.integers(0, self.L)) if self.train else 0
            starts = list(range(-off, n, self.L))
            items += [(gi, s) for s in starts if s + self.L > 0]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        gi, s = self.items[i]
        first, n, rule_id = self.games[gi]
        T, L = self.T, self.L
        pos = np.arange(s, s + L)
        valid_pos = (pos >= 0) & (pos < n)
        frame_pos = np.clip(np.arange(s - T + 1, s + L), 0, n - 1)
        rows = first + np.clip(pos, 0, n - 1)
        a = self.arr
        labels = np.stack([a["label_0"][rows], a["label_1"][rows]], -1)
        rid = self.rule_override.get(rule_id, rule_id)
        frames = np.asarray(self.frames[first + frame_pos])
        pots = np.stack([a["pot_0"][rows], a["pot_1"][rows]], -1)
        if self.augment:
            frames, flipped = augment_chunk(frames, self.rng)
            if flipped and self.flip_swaps_pots.get(self.game_layout[gi], False):
                pots = pots[:, ::-1]
        return {
            "frames": torch.from_numpy(np.ascontiguousarray(frames)),  # [L+T-1,H,W,3]
            "labels": torch.from_numpy(np.where(valid_pos[:, None], labels, -1)),  # [L,2]
            "lead": torch.from_numpy(np.stack([a["lead_0"][rows], a["lead_1"][rows]], -1)),
            "held": torch.from_numpy(np.stack([a["held_0"][rows], a["held_1"][rows]], -1)),
            "pots": torch.from_numpy(np.ascontiguousarray(pots)),
            "pos_valid": torch.from_numpy(valid_pos),
            "row": torch.from_numpy(rows),
            "rule_feats": torch.from_numpy(self.rule_feats[rid]),
            "rule_mats": torch.from_numpy(self.rule_mats[rule_id]),  # consistency loss always uses true rules
            "rule_id": torch.tensor(rule_id),
        }


def _slack(is_bg: np.ndarray) -> tuple[int, int]:
    """(leading, trailing) number of all-background lines."""
    nz = np.flatnonzero(~is_bg)
    if not len(nz):
        return 0, 0
    return int(nz[0]), int(len(is_bg) - 1 - nz[-1])


def augment_chunk(frames: np.ndarray, rng: np.random.Generator, background=(155, 101, 0)):
    """Random horizontal flip + random placement of the kitchen inside the padded canvas.

    The padding has the counter colour, so moving the kitchen within it only changes where the kitchen
    sits, never what it contains. Returns (frames, flipped).
    """
    flipped = bool(rng.integers(2))
    if flipped:
        frames = frames[:, :, ::-1]
    bg = (frames == np.array(background, dtype=np.uint8)).all(-1).all(0)  # [H, W]
    lead_x, trail_x = _slack(bg.all(0))
    lead_y, trail_y = _slack(bg.all(1))
    dx = int(rng.integers(0, lead_x + trail_x + 1)) - lead_x
    dy = int(rng.integers(0, lead_y + trail_y + 1)) - lead_y
    if dx or dy:
        frames = np.roll(frames, (dy, dx), axis=(1, 2))
    return frames, flipped


def window_frame_index(s: int, L: int, T: int) -> np.ndarray:
    """[L, T] chunk-local indices of the frames each position sees (used by the model and tests)."""
    return np.arange(L)[:, None] + np.arange(T)[None, :]
