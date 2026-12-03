"""Render human-data states to small RGB frames with Overcooked-AI's built-in StateVisualizer."""
from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, Recipe  # noqa: E402
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer  # noqa: E402

TILE = 15  # native sprite size: no rescaling blur
MAX_ROWS, MAX_COLS = 5, 13  # largest 2020 kitchen
FRAME_H, FRAME_W = MAX_ROWS * TILE, MAX_COLS * TILE  # 75 x 195
BACKGROUND = (155, 101, 0)  # StateVisualizer's counter colour

_configured = False


def to_overcooked_state(state: dict) -> OvercookedState:
    global _configured
    if not _configured:
        Recipe.configure({})
        _configured = True
    return OvercookedState.from_dict(state)


class Renderer:
    def __init__(self):
        self.vis = StateVisualizer(tile_size=TILE, is_rendering_hud=False, is_rendering_cooking_timer=True,
                                   cooking_timer_font_size=10, is_rendering_action_probs=False)

    def render(self, state, grid: list[list[str]]) -> np.ndarray:
        """uint8 [FRAME_H, FRAME_W, 3]; the kitchen sits top-left, the rest is counter-coloured padding.

        state: a state dict from the human data, or an OvercookedState from a live simulator.
        """
        if isinstance(state, dict):
            state = to_overcooked_state(state)
        surf = self.vis.render_state(state, grid)
        img = pygame.surfarray.array3d(surf).transpose(1, 0, 2)
        h, w = img.shape[:2]
        if h > FRAME_H or w > FRAME_W:
            raise ValueError(f"kitchen {w}x{h}px larger than frame {FRAME_W}x{FRAME_H}")
        out = np.empty((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        out[:] = BACKGROUND
        out[:h, :w] = img
        return out
