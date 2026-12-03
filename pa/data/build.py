"""Build the dataset cache: rendered frames (memmap), per-frame index, symbolic features, rules.

    python -m pa.data.build            # 2020 data, every 2nd step
"""
from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from pa.data.events import extract_events, next_subgoal_labels, prev_subgoal
from pa.data.load import load_games
from pa.data.render import FRAME_H, FRAME_W, Renderer, to_overcooked_state
from pa.data.rules import held_class, pot_classes, rule_features, rule_matrices, rule_set
from pa.paths import CACHE

STRIDE = 2
SYM_DIM = 96


def _symbolic_featurizer(game):
    """Player-centric 96-d features from overcooked_ai's featurize_state (privileged baseline only)."""
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS, MediumLevelActionManager

    grid = [row[:] for row in game.grid]
    for i, p in enumerate(game.states[0]["players"]):
        x, y = p["position"]
        grid[y][x] = str(i + 1)
    s0 = game.states[0]
    mdp = OvercookedGridworld.from_grid(grid, base_layout_params={
        "start_all_orders": s0["all_orders"], "start_bonus_orders": s0["bonus_orders"], "old_dynamics": False})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlam = MediumLevelActionManager(mdp, NO_COUNTERS_PARAMS)
    return lambda state: np.stack(mdp.featurize_state(to_overcooked_state(state), mlam)).astype(np.float32)


def build(year: int = 2020, stride: int = STRIDE, out=CACHE):
    out.mkdir(parents=True, exist_ok=True)
    games = load_games(year)
    n_frames = sum((len(g.states) + stride - 1) // stride for g in games)
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(n_frames, FRAME_H, FRAME_W, 3))
    symbolic = np.zeros((n_frames, 2, SYM_DIM), dtype=np.float32)

    rules, rule_ids = [], {}
    featurizers = {}
    renderer = Renderer()
    rows, i = [], 0
    for gi, g in enumerate(tqdm(games, desc="games")):
        orders, bonus = rule_set(g.states[0])
        key = (orders, bonus)
        if key not in rule_ids:
            rule_ids[key] = len(rules)
            rules.append(key)
        if g.layout_name not in featurizers:
            featurizers[g.layout_name] = _symbolic_featurizer(g)
        feat = featurizers[g.layout_name]
        events = extract_events(g.states, g.actions, g.grid)
        lab = [next_subgoal_labels(events, len(g.states), p) for p in range(2)]
        prev = [prev_subgoal(events, len(g.states), p) for p in range(2)]
        for t in range(0, len(g.states), stride):
            s = g.states[t]
            frames[i] = renderer.render(s, g.grid)
            symbolic[i] = feat(s)
            pc = pot_classes(s, g.grid)
            rows.append(dict(
                frame=i, game=gi, trial_id=g.trial_id, layout=g.layout_name, pair=g.pair, step=t,
                label_0=lab[0][0][t], label_1=lab[1][0][t], lead_0=lab[0][1][t], lead_1=lab[1][1][t],
                prev_0=prev[0][t], prev_1=prev[1][t], held_0=held_class(s, 0), held_1=held_class(s, 1),
                pot_0=pc[0], pot_1=pc[1], rule_id=rule_ids[key],
            ))
            i += 1
    assert i == n_frames
    frames.flush()
    pd.DataFrame(rows).to_parquet(out / "index.parquet")
    np.save(out / "symbolic.npy", symbolic)
    np.savez(
        out / "rules.npz",
        features=np.stack([rule_features(o, b) for o, b in rules]),
        matrices=np.stack([rule_matrices(o) for o, _ in rules]),
        names=np.array([json.dumps({"orders": sorted(o), "bonus": sorted(b)}) for o, b in rules]),
    )
    print(f"{n_frames} frames, {len(games)} games, {len(rules)} rule sets -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--stride", type=int, default=STRIDE)
    a = ap.parse_args()
    build(a.year, a.stride)
