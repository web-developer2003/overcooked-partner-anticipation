import numpy as np
import torch

from pa.data.events import HELD, SG
from pa.data.rules import (EPS, POT_ABSENT, POT_COOKING, POT_EMPTY, RECIPES, derangement, feasibility,
                           pot_classes, rule_features, rule_matrices, rule_set)

ONION_ONLY = frozenset({(3, 0)})
MIXED = frozenset({(2, 1), (1, 1), (1, 2)})  # counter_circuit


def held(name):
    v = torch.zeros(5)
    v[HELD.index(name)] = 1
    return v


def pots(*classes):
    p = torch.zeros(2, 13)
    for i, c in enumerate(classes):
        p[i, c] = 1
    for i in range(len(classes), 2):
        p[i, POT_ABSENT] = 1
    return p


def pot_class_of(recipe):
    return 1 + RECIPES.index(recipe)


def F(h, p, orders, use_rules=True):
    return feasibility(held(h), p, torch.tensor(rule_matrices(orders)), use_rules)


def test_held_object_constraints_are_hard():
    f = F("soup", pots(POT_EMPTY), ONION_ONLY)
    assert {i for i in range(8) if f[i] > 0} == {SG["serve"], SG["place_on_counter"]}
    f = F("dish", pots(POT_EMPTY), ONION_ONLY)
    assert {i for i in range(8) if f[i] > 0} == {SG["pick_up_soup"], SG["place_on_counter"]}


def test_rules_and_pot_state_soften_ingredient_subgoals():
    oo = pots(pot_class_of((2, 0)))
    # onion-only recipe, pot has two onions: adding an onion is useful, adding a tomato is not
    assert F("onion", oo, ONION_ONLY)[SG["add_to_pot"]] == 1
    assert torch.isclose(F("tomato", oo, ONION_ONLY)[SG["add_to_pot"]], torch.tensor(EPS))
    # same pot under mixed recipes: the tomato is the useful one
    assert torch.isclose(F("onion", oo, MIXED)[SG["add_to_pot"]], torch.tensor(EPS))
    assert F("tomato", oo, MIXED)[SG["add_to_pot"]] == 1
    f = F("none", oo, MIXED)
    assert f[SG["fetch_tomato"]] == 1 and torch.isclose(f[SG["fetch_onion"]], torch.tensor(EPS))


def test_busy_pot_keeps_fetching_feasible_and_rules_can_be_switched_off():
    f = F("none", pots(pot_class_of((2, 0)), POT_COOKING), MIXED)
    assert f[SG["fetch_onion"]] == 1  # second pot is cooking -> will free up
    f = F("tomato", pots(pot_class_of((2, 0))), ONION_ONLY, use_rules=False)
    assert f[SG["add_to_pot"]] == 1


def test_feasibility_batches():
    h = torch.softmax(torch.randn(4, 3, 2, 5), -1)
    p = torch.softmax(torch.randn(4, 3, 1, 2, 13), -1).expand(4, 3, 2, 2, 13)
    R = torch.tensor(rule_matrices(MIXED)).expand(4, 3, 2, 13, 3)
    out = feasibility(h, p, R)
    assert out.shape == (4, 3, 2, 8) and (out >= 0).all() and (out <= 1 + 1e-6).all()


def test_rule_features_and_rule_set():
    state = {"all_orders": [{"ingredients": ["onion"] * 3}, {"ingredients": ["tomato"]}],
             "bonus_orders": [{"ingredients": ["onion"] * 3}]}
    orders, bonus = rule_set(state)
    assert orders == {(3, 0), (0, 1)} and bonus == {(3, 0)}
    f = rule_features(orders, bonus)
    assert f.shape == (9, 5)
    assert f[RECIPES.index((3, 0)), 2:4].tolist() == [1, 1]
    assert f[RECIPES.index((0, 1)), 2:4].tolist() == [1, 0]
    assert f[:, 2].sum() == 2


def test_pot_classes_are_sorted_and_padded():
    grid = [list("XPXPX"), list("X   X")]
    state = {"objects": [{"name": "soup", "position": [3, 0], "_ingredients": [{"name": "onion"}],
                          "is_cooking": False, "is_ready": False}]}
    assert pot_classes(state, grid) == [POT_EMPTY, pot_class_of((1, 0))]
    assert pot_classes(state, [list("XXXPX")]) == [pot_class_of((1, 0)), POT_ABSENT]


def test_derangement_has_no_fixed_points():
    keys = list("abcdefgh")
    for seed in range(20):
        d = derangement(keys, seed)
        assert sorted(d.values()) == keys and all(d[k] != k for k in keys)
