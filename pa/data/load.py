"""Load Overcooked-AI human-human games from the Parquet files in data/raw."""
from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from pa.paths import RAW


@dataclass
class Game:
    trial_id: str
    layout_name: str
    grid: list[list[str]]  # terrain, grid[y][x]
    pair: str  # sorted "playerA|playerB"
    states: list[dict]  # state dicts as stored in the data (one per step)
    actions: list[tuple]  # actions[t] = (a0, a1), each "interact" or (dx, dy); taken in states[t]
    year: int


def parse_action(a) -> object:
    return "interact" if isinstance(a, str) and a.lower() == "interact" else tuple(a)


def load_games(year: int = 2020, splits: tuple[str, ...] = ("train", "test")) -> list[Game]:
    df = pd.concat([pd.read_parquet(RAW / f"{year}_hh_trials_{s}.parquet") for s in splits])
    games = []
    for tid, g in df.groupby("trial_id", sort=True):
        g = g.sort_values("cur_gameloop")
        states = [json.loads(s) for s in g["state"]]
        steps = [s["timestep"] for s in states]
        if steps != list(range(steps[0], steps[0] + len(steps))):
            raise ValueError(f"non-contiguous timesteps in {tid}")
        actions = [tuple(parse_action(a) for a in json.loads(ja)) for ja in g["joint_action"]]
        grid = [list(row) for row in json.loads(g["layout"].iloc[0])]
        pair = "|".join(sorted([g["player_0_id"].iloc[0], g["player_1_id"].iloc[0]]))
        games.append(Game(tid, g["layout_name"].iloc[0], grid, pair, states, actions, year))
    return games


def kitchen_grids(year: int = 2020) -> dict[str, list[list[str]]]:
    """Terrain grid of every kitchen, as played in the human data."""
    df = pd.read_parquet(RAW / f"{year}_hh_trials_test.parquet", columns=["layout_name", "layout"])
    return {name: [list(r) for r in json.loads(g["layout"].iloc[0])] for name, g in df.groupby("layout_name")}
