import numpy as np

from pa.data.render import BACKGROUND, FRAME_H, FRAME_W, TILE, Renderer


def _state(players):
    return {
        "players": [{"position": list(p), "orientation": [0, -1], "held_object": None} for p in players],
        "objects": [], "bonus_orders": [], "all_orders": [{"ingredients": ["onion", "onion", "onion"]}],
        "timestep": 0,
    }


def test_narrow_kitchen_is_padded_not_stretched():
    grid = [list("XOPDXXXXX"), list("X       X"), list("X       X"), list("XXXSXXXXX")]  # 9 x 4 tiles
    img = Renderer().render(_state([(1, 1), (5, 2)]), grid)
    assert img.shape == (FRAME_H, FRAME_W, 3) and img.dtype == np.uint8
    content_w, content_h = 9 * TILE, 4 * TILE
    # everything right of / below the kitchen is pure counter colour
    assert (img[:, content_w:] == BACKGROUND).all()
    assert (img[content_h:, :] == BACKGROUND).all()
    # the floor tile at (2,2) is drawn at native scale inside the content region
    floor = img[2 * TILE:3 * TILE, 2 * TILE:3 * TILE]
    assert not (floor == BACKGROUND).all()


def test_render_is_deterministic():
    grid = [list("XOPDX"), list("X   X"), list("XXSXX")]
    r = Renderer()
    s = _state([(1, 1), (3, 1)])
    assert np.array_equal(r.render(s, grid), r.render(s, grid))
