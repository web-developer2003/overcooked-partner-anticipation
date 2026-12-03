"""Recipe rules: encoding for the model and rule/state feasibility of subgoals.

Rules are known before the episode (all_orders, bonus_orders). The visible task state used here is
what the frame shows: each chef's held object and each pot's state.
"""
from __future__ import annotations

import numpy as np

from pa.data.events import HELD  # noqa: F401  (index order of held classes)

# every soup that can be cooked: (n_onion, n_tomato), 1..3 ingredients
RECIPES = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
RECIPE_NAMES = ["o", "t", "oo", "ot", "tt", "ooo", "oot", "ott", "ttt"]
ONION_VALUE, TOMATO_VALUE = 21, 13  # identical in every 2020 kitchen
MAX_VALUE = 3 * ONION_VALUE
N_RULE_FEATS = 5

# pot state classes: 0 empty, 1..9 idle with RECIPES[k-1], 10 cooking, 11 ready, 12 no such pot
POT_EMPTY, POT_COOKING, POT_READY, POT_ABSENT = 0, 10, 11, 12
N_POT_CLASSES = 13
MAX_POTS = 2


def _counts(ingredients) -> tuple[int, int]:
    names = [i if isinstance(i, str) else i["name"] for i in ingredients]
    return names.count("onion"), names.count("tomato")


def rule_set(state: dict) -> tuple[frozenset, frozenset]:
    """(orders, bonus) as frozensets of (n_onion, n_tomato)."""
    orders = frozenset(_counts(o["ingredients"]) for o in state["all_orders"])
    bonus = frozenset(_counts(o["ingredients"]) for o in state["bonus_orders"])
    return orders, bonus


def rule_features(orders: frozenset, bonus: frozenset) -> np.ndarray:
    """[9, 5]: per possible recipe [n_onion/3, n_tomato/3, in_orders, in_bonus, value/max]."""
    f = np.zeros((len(RECIPES), N_RULE_FEATS), dtype=np.float32)
    for i, (no, nt) in enumerate(RECIPES):
        f[i] = [no / 3, nt / 3, (no, nt) in orders, (no, nt) in bonus, (no * ONION_VALUE + nt * TOMATO_VALUE) / MAX_VALUE]
    return f


def pot_positions(grid: list[list[str]]) -> list[tuple[int, int]]:
    return sorted(((x, y) for y, row in enumerate(grid) for x, c in enumerate(row) if c == "P"), key=lambda p: (p[1], p[0]))


def pot_state_class(soup: dict | None) -> int:
    if soup is None:
        return POT_EMPTY
    if soup.get("is_ready"):
        return POT_READY
    if soup.get("is_cooking"):
        return POT_COOKING
    c = _counts(soup.get("_ingredients", []))
    return POT_EMPTY if c == (0, 0) else 1 + RECIPES.index(c)


def pot_classes(state: dict, grid) -> list[int]:
    objs = {tuple(o["position"]): o for o in state["objects"] if o["name"] == "soup"}
    classes = [pot_state_class(objs.get(pos)) for pos in pot_positions(grid)]
    return (classes + [POT_ABSENT] * MAX_POTS)[:MAX_POTS]


def held_class(state: dict, p: int) -> int:
    obj = state["players"][p]["held_object"]
    return HELD.index("none" if obj is None else obj["name"])


# ---------------------------------------------------------------------------------------------
# Feasibility: which subgoals are possible (held object) and rule-consistent (pots + recipes).
# Held-object constraints are exact: only the chef's own interact changes what it holds (0 violations
# on the 2020 data). Rule constraints are relaxed so that pending pot changes are allowed (a busy pot
# will free up), and they are soft (weight EPS instead of 0). Measured violation of the relaxed rules
# on 2020 frames: add_to_pot 1.2%, fetch_onion 1.8%, fetch_tomato 1.3%, start_cooking 3.3%.
# ---------------------------------------------------------------------------------------------
EPS = 0.05


def _pot_contents(c: int) -> tuple[int, int] | None:
    if c == POT_EMPTY:
        return (0, 0)
    if 1 <= c <= 9:
        return RECIPES[c - 1]
    return None


def _sub_recipe(c: tuple[int, int], orders: frozenset) -> bool:
    return any(c[0] <= o[0] and c[1] <= o[1] for o in orders)


def rule_matrices(orders: frozenset) -> np.ndarray:
    """R[13, 3] per pot class: [onion useful, tomato useful, cook useful] under the given orders.

    An ingredient is useful in a pot if pot + ingredient is still part of an ordered recipe, or if the
    pot is busy (cooking/ready, so it will free up). Cooking is useful if the pot is idle and its
    contents are part of an ordered recipe (it may still be completed before the chef acts).
    """
    R = np.zeros((N_POT_CLASSES, 3), dtype=np.float32)
    for c in range(N_POT_CLASSES):
        if c in (POT_COOKING, POT_READY):
            R[c, 0] = R[c, 1] = 1
        cont = _pot_contents(c)
        if cont is None:
            continue
        R[c, 0] = _sub_recipe((cont[0] + 1, cont[1]), orders)
        R[c, 1] = _sub_recipe((cont[0], cont[1] + 1), orders)
        R[c, 2] = _sub_recipe(cont, orders)
    return R


def feasibility(held, pots, R, use_rules: bool = True):
    """Soft feasibility over the 8 subgoals (torch).

    held: [..., 5] distribution over a chef's held object; pots: [..., MAX_POTS, 13] distributions over
    pot classes (pots independent); R: [..., 13, 3] from rule_matrices. Returns [..., 8] in [0, 1].
    """
    import torch

    h_none, h_onion, h_tomato, h_dish, h_soup = held.unbind(-1)
    if use_rules:
        per_pot = pots @ R  # [..., MAX_POTS, 3]
        any_pot = 1 - torch.prod(1 - per_pot, dim=-2)  # [..., 3]
        soft = EPS + (1 - EPS) * any_pot
        ok_onion, ok_tomato, ok_cook = soft.unbind(-1)
    else:
        ok_onion = ok_tomato = ok_cook = torch.ones_like(h_none)
    F = torch.stack(
        [
            h_none * ok_onion,  # fetch_onion
            h_none * ok_tomato,  # fetch_tomato
            h_none,  # fetch_dish
            h_onion * ok_onion + h_tomato * ok_tomato,  # add_to_pot
            h_none * ok_cook,  # start_cooking
            h_none + h_dish,  # pick_up_soup (from pot with a dish, or from a counter)
            h_soup,  # serve
            1 - h_none,  # place_on_counter
        ],
        dim=-1,
    )
    return F


def derangement(keys: list, seed: int = 0) -> dict:
    """Map each key to a different key's value (no fixed points), used for shuffled-rule tests."""
    rng = np.random.default_rng(seed)
    keys = list(keys)
    if len(keys) < 2:
        raise ValueError("need at least two keys")
    while True:
        perm = rng.permutation(len(keys))
        if all(perm[i] != i for i in range(len(keys))):
            return {keys[i]: keys[perm[i]] for i in range(len(keys))}
