import numpy as np

from pa.data.events import SG, classify, extract_events, next_subgoal_labels, prev_subgoal

# 5x4 kitchen: onion dispenser O at (1,0), pot P at (2,0), dish D at (3,0), serving S at (0,2), counter X elsewhere
GRID = [list("XOPDX"), list("X   X"), list("S   X"), list("XXXXX")]
UP, LEFT = [0, -1], [-1, 0]


def st(held0=None, pos0=(1, 1), ori0=UP, objects=(), held1=None):
    def held(name, pos):
        return None if name is None else {"name": name, "position": list(pos)}

    return {
        "players": [
            {"position": list(pos0), "orientation": list(ori0), "held_object": held(held0, pos0)},
            {"position": [3, 2], "orientation": UP, "held_object": held(held1, (3, 2))},
        ],
        "objects": list(objects),
    }


def soup(pos, cooking=False, ready=False, n=1):
    return {"name": "soup", "position": list(pos), "_ingredients": [{"name": "onion"}] * n,
            "is_cooking": cooking, "is_ready": ready}


def test_fetch_from_dispenser_and_counter():
    assert classify(st(None, (1, 1)), st("onion", (1, 1)), 0, GRID) == SG["fetch_onion"]
    assert classify(st(None, (3, 1)), st("dish", (3, 1)), 0, GRID) == SG["fetch_dish"]
    # picking a tomato up from a counter is still "fetch tomato"
    assert classify(st(None, (1, 2), LEFT), st("tomato", (1, 2), LEFT), 0, GRID) == SG["fetch_tomato"]


def test_pot_interactions():
    assert classify(st("onion", (2, 1)), st(None, (2, 1)), 0, GRID) == SG["add_to_pot"]
    s0 = st(None, (2, 1), objects=[soup((2, 0), n=3)])
    s1 = st(None, (2, 1), objects=[soup((2, 0), cooking=True, n=3)])
    assert classify(s0, s1, 0, GRID) == SG["start_cooking"]
    assert classify(st("dish", (2, 1)), st("soup", (2, 1)), 0, GRID) == SG["pick_up_soup"]


def test_serve_and_place_on_counter():
    assert classify(st("soup", (1, 2), LEFT), st(None, (1, 2), LEFT), 0, GRID) == SG["serve"]
    # (3,1) facing right -> counter at (4,1)
    assert classify(st("soup", (3, 1), [1, 0]), st(None, (3, 1), [1, 0]), 0, GRID) == SG["place_on_counter"]
    assert classify(st("onion", (3, 1), [1, 0]), st(None, (3, 1), [1, 0]), 0, GRID) == SG["place_on_counter"]
    assert classify(st("dish", (3, 1), [1, 0]), st(None, (3, 1), [1, 0]), 0, GRID) == SG["place_on_counter"]


def test_failed_interact_is_not_an_event():
    assert classify(st("onion", (1, 1)), st("onion", (1, 1)), 0, GRID) is None
    assert classify(st(None, (2, 1)), st(None, (2, 1)), 0, GRID) is None


def test_extract_events_uses_interact_of_the_right_player():
    states = [st(None, (1, 1)), st("onion", (1, 1)), st("onion", (2, 1)), st(None, (2, 1))]
    actions = [("interact", (0, 0)), ((1, 0), (0, 0)), ("interact", (0, 0))]
    assert extract_events(states, actions, GRID) == [(0, 0, SG["fetch_onion"]), (2, 0, SG["add_to_pot"])]
    # same state change but the *other* player pressed interact -> no event for player 0
    assert extract_events(states[:2], [((0, 0), "interact")], GRID) == []


def test_labels_are_future_events_and_trailing_frames_are_unlabelled():
    events = [(2, 0, 5), (6, 0, 1), (3, 1, 7)]
    label, lead = next_subgoal_labels(events, 9, player=0)
    np.testing.assert_array_equal(label, [5, 5, 5, 1, 1, 1, 1, -1, -1])
    np.testing.assert_array_equal(lead, [2, 1, 0, 3, 2, 1, 0, -1, -1])


def test_prev_subgoal_only_counts_completed_events():
    events = [(2, 0, 5), (6, 0, 1)]
    np.testing.assert_array_equal(prev_subgoal(events, 8, 0), [-1, -1, -1, 5, 5, 5, 5, 1])
