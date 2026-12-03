"""Subgoal events from interaction effects, and next-subgoal labels.

An event is recorded when a chef's INTERACT at step t changes the world between state t and t+1.
The label of frame t for chef p is the first event of p whose interact happens at step >= t,
so it is always strictly in the future of what frame t shows.
"""
from __future__ import annotations

import numpy as np

SUBGOALS = [
    "fetch_onion",
    "fetch_tomato",
    "fetch_dish",
    "add_to_pot",
    "start_cooking",
    "pick_up_soup",
    "serve",
    "place_on_counter",
]
SG = {name: i for i, name in enumerate(SUBGOALS)}
HELD = ["none", "onion", "tomato", "dish", "soup"]


def held_name(state: dict, p: int) -> str:
    obj = state["players"][p]["held_object"]
    return "none" if obj is None else obj["name"]


def facing_tile(state: dict, p: int) -> tuple[int, int]:
    pl = state["players"][p]
    return pl["position"][0] + pl["orientation"][0], pl["position"][1] + pl["orientation"][1]


def object_at(state: dict, xy: tuple[int, int]) -> dict | None:
    for o in state["objects"]:
        if tuple(o["position"]) == tuple(xy):
            return o
    return None


def _is_cooking_or_done(soup: dict | None) -> bool:
    return soup is not None and (soup.get("is_cooking") or soup.get("is_ready"))


def classify(s0: dict, s1: dict, p: int, grid: list[list[str]]) -> int | None:
    """Subgoal id caused by chef p interacting in s0 (giving s1), or None if nothing changed."""
    h0, h1 = held_name(s0, p), held_name(s1, p)
    x, y = facing_tile(s0, p)
    terrain = grid[y][x] if 0 <= y < len(grid) and 0 <= x < len(grid[0]) else "X"
    if h0 == "none" and h1 in ("onion", "tomato"):
        return SG[f"fetch_{h1}"]
    if h0 == "none" and h1 == "dish":
        return SG["fetch_dish"]
    if h1 == "soup" and h0 in ("none", "dish"):
        return SG["pick_up_soup"]
    if h0 in ("onion", "tomato") and h1 == "none":
        return SG["add_to_pot"] if terrain == "P" else SG["place_on_counter"]
    if h0 == "soup" and h1 == "none":
        return SG["serve"] if terrain == "S" else SG["place_on_counter"]
    if h0 == "dish" and h1 == "none":
        return SG["place_on_counter"]
    if h0 == "none" and h1 == "none" and terrain == "P":
        before, after = object_at(s0, (x, y)), object_at(s1, (x, y))
        if not _is_cooking_or_done(before) and _is_cooking_or_done(after):
            return SG["start_cooking"]
    return None


def extract_events(states: list[dict], actions: list[tuple], grid: list[list[str]]) -> list[tuple[int, int, int]]:
    """List of (step, player, subgoal_id), step = index of the state in which interact was pressed."""
    events = []
    for t in range(len(states) - 1):
        for p in range(2):
            if actions[t][p] != "interact":
                continue
            sg = classify(states[t], states[t + 1], p, grid)
            if sg is not None:
                events.append((t, p, sg))
    return events


def next_subgoal_labels(events, n_steps: int, player: int) -> tuple[np.ndarray, np.ndarray]:
    """label[t] = first subgoal of `player` with step >= t (or -1); lead[t] = that step - t (or -1)."""
    label = np.full(n_steps, -1, dtype=np.int64)
    lead = np.full(n_steps, -1, dtype=np.int64)
    mine = sorted((t, sg) for t, p, sg in events if p == player)
    j = len(mine) - 1
    nxt = None
    for t in range(n_steps - 1, -1, -1):
        while j >= 0 and mine[j][0] >= t:
            nxt = mine[j]
            j -= 1
        if nxt is not None:
            label[t], lead[t] = nxt[1], nxt[0] - t
    return label, lead


def prev_subgoal(events, n_steps: int, player: int) -> np.ndarray:
    """prev[t] = last subgoal of `player` completed before frame t (step < t), or -1."""
    prev = np.full(n_steps, -1, dtype=np.int64)
    mine = sorted((t, sg) for t, p, sg in events if p == player)
    j, last = 0, -1
    for t in range(n_steps):
        while j < len(mine) and mine[j][0] < t:
            last = mine[j][1]
            j += 1
        prev[t] = last
    return prev
