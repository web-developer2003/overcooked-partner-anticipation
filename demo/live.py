"""Live demo: the trained model anticipates each chef's next subgoal in real time.

Two modes, same model and display:

  play   two people play Overcooked; the model watches the rendered game.
         python demo/live.py --kitchen counter_circuit
  watch  a real recorded human game (from a test pair, never used for training) is played back
         step by step; the model runs live on every rendered frame, and the panel also shows what
         the chef actually did next.
         python demo/live.py --watch --kitchen counter_circuit [--game 2]

Add --seen to use models that trained on this kitchen (other pairs' games) instead of models for which
it is an unseen kitchen; comparing the two shows the generalisation gap.

Play controls   Blue chef: W A S D + Space (interact)   Green chef: arrow keys + Enter
Watch controls  Space pause/resume   Right arrow step (while paused)   N next game   1/2/4 speed
Both            R restart   Esc quit
The model only sees the last 8 rendered frames (every 2nd step, as in training) and the recipe list.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "cocoa" if sys.platform == "darwin" else "x11")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pygame  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from overcooked_ai_py.mdp.actions import Action, Direction  # noqa: E402
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv  # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer  # noqa: E402

from pa.data.events import SUBGOALS, classify, extract_events, next_subgoal_labels  # noqa: E402
from pa.data.load import parse_action  # noqa: E402
from pa.data.render import Renderer, to_overcooked_state  # noqa: E402
from pa.data.rules import rule_features, rule_set  # noqa: E402
from pa.data.splits import FOLDS, LAYOUTS  # noqa: E402
from pa.infer import device, load_run  # noqa: E402
from pa.paths import CACHE, RAW  # noqa: E402

STEP_MS = 150  # ~6.6 steps per second, the pace of the recorded games
STEPS_PER_SEC = 1000 / STEP_MS
SHOW_TILE = 54
PANEL_W = 470
BG, INK, INK2, TRACK = (245, 246, 244), (21, 24, 26), (86, 91, 94), (226, 228, 225)
VISION, RULE, TRUTH = (42, 120, 214), (235, 104, 52), (255, 236, 179)
KEYS = [
    {pygame.K_w: Direction.NORTH, pygame.K_s: Direction.SOUTH, pygame.K_a: Direction.WEST, pygame.K_d: Direction.EAST,
     pygame.K_SPACE: Action.INTERACT},
    {pygame.K_UP: Direction.NORTH, pygame.K_DOWN: Direction.SOUTH, pygame.K_LEFT: Direction.WEST,
     pygame.K_RIGHT: Direction.EAST, pygame.K_RETURN: Action.INTERACT},
]


def kitchen_setup(layout: str):
    """Grid, start positions and recipe rules exactly as in the recorded human games."""
    df = pd.read_parquet(RAW / "2020_hh_trials_test.parquet", columns=["layout_name", "layout", "state", "cur_gameloop"])
    row = df[df.layout_name == layout].sort_values("cur_gameloop").iloc[0]
    grid = [list(r) for r in json.loads(row.layout)]
    s0 = json.loads(row.state)
    start = [row[:] for row in grid]
    for i, p in enumerate(s0["players"]):
        x, y = p["position"]
        start[y][x] = str(i + 1)
    mdp = OvercookedGridworld.from_grid(start, base_layout_params={
        "start_all_orders": s0["all_orders"], "start_bonus_orders": s0["bonus_orders"], "old_dynamics": False})
    return grid, mdp, rule_features(*rule_set(s0))


def test_pair_games(layout: str) -> list[str]:
    """Trial ids of this kitchen's games played by test pairs (never used for training), shortest first."""
    from pa.train import get_assign

    index = pd.read_parquet(CACHE / "index.parquet", columns=["game", "trial_id", "layout", "pair"])
    assign = get_assign(index)
    g = index[(index.layout == layout) & (index.pair.map(assign) == "test")]
    sizes = g.groupby("trial_id").size().sort_values(kind="stable")
    return list(sizes.index)


def load_recording(trial_id: str):
    """States (dicts) and actions of one recorded game."""
    cols = ["trial_id", "state", "joint_action", "cur_gameloop"]
    df = pd.concat([pd.read_parquet(RAW / f"2020_hh_trials_{s}.parquet", columns=cols) for s in ("train", "test")])
    g = df[df.trial_id == trial_id].sort_values("cur_gameloop")
    states = [json.loads(s) for s in g.state]
    actions = [tuple(parse_action(a) for a in json.loads(ja)) for ja in g.joint_action]
    return states, actions


class Live:
    def __init__(self, layout: str, model_names: list[str], watch: bool = False, game: int | None = None,
                 seen: bool = False):
        self.layout, self.watch, self.seen = layout, watch, seen
        unseen_fold = next(i for i, f in enumerate(FOLDS) if layout in f)
        self.fold = (unseen_fold + 1) % len(FOLDS) if seen else unseen_fold  # that fold trained on this kitchen
        self.grid, self.mdp, self.rules = kitchen_setup(layout)
        self.dev = device()
        self.models = {m: load_run(f"{m}_T8_f{self.fold}_s0", self.dev) for m in model_names}
        self.T = next(iter(self.models.values())).T
        self.renderer = Renderer()
        self.big = StateVisualizer(tile_size=SHOW_TILE, is_rendering_hud=False, cooking_timer_font_size=24)
        if watch:
            self.games = test_pair_games(layout)
            self.game_i = len(self.games) // 2 if game is None else game % len(self.games)
        pygame.init()
        gw, gh = len(self.grid[0]) * SHOW_TILE, len(self.grid) * SHOW_TILE
        self.screen = pygame.display.set_mode((gw + PANEL_W, max(gh + 210, 600)))
        self.font = pygame.font.SysFont("Helvetica", 15)
        self.small = pygame.font.SysFont("Helvetica", 13)
        self.title = pygame.font.SysFont("Helvetica", 19, bold=True)
        self.speed, self.paused = 1, False
        self.reset()

    # ------------------------------------------------------------------ game source
    def reset(self):
        self.step = 0
        self.paused = False
        self.finished = False
        if self.watch:
            self.trial = self.games[self.game_i]
            self.rec_states, self.rec_actions = load_recording(self.trial)
            events = extract_events(self.rec_states, self.rec_actions, self.grid)
            self.truth = [next_subgoal_labels(events, len(self.rec_states), p) for p in range(2)]
            caption = f"Partner anticipation — watching a recorded game in {self.layout} ({self.kitchen_kind()})"
        else:
            self.env = OvercookedEnv.from_mdp(self.mdp, horizon=10 ** 7, info_level=0)
            self.env.reset()
            caption = f"Partner anticipation — playing {self.layout} ({self.kitchen_kind()})"
        pygame.display.set_caption(caption)
        first = self.renderer.render(self.state_obj(), self.grid)
        self.frames = deque([first] * self.T, maxlen=self.T)  # history before the first frame = first frame
        self.history = []  # (step, {model: probs[2, 8]})
        self.probs = self.predict()
        self.last_event = [None, None]
        self.score = {m: [0, 0] for m in self.models}

    def kitchen_kind(self):
        return "seen kitchen" if self.seen else "unseen kitchen"

    def state_obj(self):
        return to_overcooked_state(self.rec_states[self.step]) if self.watch else self.env.state

    def advance(self, pending) -> tuple[dict, dict, tuple]:
        """One game step. Returns (state before, state after, joint action)."""
        if self.watch:
            before, after = self.rec_states[self.step], self.rec_states[self.step + 1]
            return before, after, self.rec_actions[self.step]
        held = pygame.key.get_pressed()
        actions = []
        for p in range(2):
            a = pending[p]
            if a is None:
                a = next((d for k, d in KEYS[p].items() if held[k] and d != Action.INTERACT), Action.STAY)
            actions.append(a)
        before = self.env.state.to_dict()
        self.env.step(tuple(actions))
        return before, self.env.state.to_dict(), tuple(actions)

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def predict(self):
        x = torch.from_numpy(np.stack(self.frames))[None].to(self.dev)
        r = torch.from_numpy(self.rules)[None].to(self.dev)
        out = {m: net(x, r)[0][0, -1].float().softmax(-1).cpu().numpy() for m, net in self.models.items()}
        self.history.append((self.step, out))
        return out

    def tick(self, pending=(None, None)):
        if self.watch and self.step >= len(self.rec_states) - 1:
            self.finished = True
            return
        before, after, actions = self.advance(pending)
        for p in range(2):
            if actions[p] != Action.INTERACT and actions[p] != "interact":
                continue
            sg = classify(before, after, p, self.grid)
            if sg is None:
                continue
            # which subgoal did each model put first about one second (3 model frames) earlier?
            past = [h for s, h in self.history if s <= self.step - 6]
            guess = {m: int(past[-1][m][p].argmax()) if past else None for m in self.models}
            for m, g in guess.items():
                if g is not None:
                    self.score[m][0] += g == sg
                    self.score[m][1] += 1
            self.last_event[p] = (sg, guess)
        self.step += 1
        if self.step % 2 == 0:  # the model sees every 2nd step, exactly as in training
            self.frames.append(self.renderer.render(self.state_obj(), self.grid))
            self.probs = self.predict()

    # ------------------------------------------------------------------ display
    def _label(self, m):
        return "Vision-only" if m == "vision" else "Rule-conditioned"

    def draw(self):
        sc = self.screen
        sc.fill(BG)
        surf = self.big.render_state(self.state_obj(), self.grid)
        sc.blit(surf, (0, 0))
        y = surf.get_height() + 14
        if self.watch:
            status = "finished — R replay · N next game" if self.finished else ("paused" if self.paused else f"playing {self.speed}×")
            lines = [
                (self.font, INK, f"Recorded human game {self.game_i + 1} of {len(self.games)} in this kitchen   ·   "
                                 f"{self.step / STEPS_PER_SEC:.1f} s   ·   {status}"),
                (self.small, INK2, "A test pair: these players were never used for training."),
                (self.small, INK2, "Space pause  ·  Right arrow step  ·  N next game"),
                (self.small, INK2, "1/2/4 speed  ·  R restart  ·  Esc quit"),
            ]
        else:
            lines = [
                (self.small, INK2, "Blue chef: W A S D + Space      Green chef: arrows + Enter"),
                (self.small, INK2, "R restart  ·  Esc quit"),
            ]
        lines += [
            (self.small, INK2, "Model input: the last 8 frames (every 2nd step) + the recipe list."),
            (self.small, INK2, f"Models trained on other pairs playing this kitchen (fold {self.fold})." if self.seen
             else f"This kitchen was held out of training (fold {self.fold} models)."),
        ]
        for font, col, text in lines:
            sc.blit(font.render(text, True, col), (14, y))
            y += 21 if font is self.font else 19
        y += 8
        sc.blit(self.font.render("Subgoals anticipated about 1 s before they happened", True, INK), (14, y))
        y += 22
        for m, (hit, n) in self.score.items():
            col = VISION if m == "vision" else RULE
            pygame.draw.rect(sc, col, (14, y + 6, 14, 6), border_radius=3)
            pct = f"{100 * hit / n:.0f}%" if n else "–"
            sc.blit(self.font.render(f"{self._label(m)}: {hit} of {n}  ({pct})", True, INK), (36, y))
            y += 22

        # right panel: per-chef forecast
        x0 = surf.get_width() + 22
        y = 14
        sc.blit(self.title.render("Next subgoal forecast", True, INK), (x0, y))
        y += 28
        for i, m in enumerate(self.models):
            col = VISION if m == "vision" else RULE
            pygame.draw.rect(sc, col, (x0 + i * 160, y + 6, 14, 6), border_radius=3)
            sc.blit(self.small.render(self._label(m), True, INK2), (x0 + 20 + i * 160, y))
        if self.watch:
            pygame.draw.rect(sc, TRUTH, (x0 + 320, y - 1, 14, 16), border_radius=3)
            sc.blit(self.small.render("what they did", True, INK2), (x0 + 340, y))
        y += 26
        bx, bw = x0 + 128, PANEL_W - 128 - 22 - 108
        vx = bx + bw + 10
        for p, name in enumerate(["Blue chef", "Green chef"]):
            sc.blit(self.font.render(name, True, INK), (x0, y))
            true_k = -1
            if self.watch:
                label, lead = self.truth[p]
                true_k, lead_s = int(label[self.step]), lead[self.step] / STEPS_PER_SEC
                if true_k >= 0:
                    when = "now" if lead[self.step] == 0 else f"in {lead_s:.1f} s"
                    sc.blit(self.small.render(f"actually next: {SUBGOALS[true_k].replace('_', ' ')} {when}", True, INK2),
                            (x0 + 96, y + 2))
            else:
                ev = self.last_event[p]
                if ev:
                    sg, guess = ev
                    verdict = "  ".join(f"{'V' if m == 'vision' else 'R'}: {'hit' if g == sg else 'miss'}"
                                        for m, g in guess.items() if g is not None)
                    sc.blit(self.small.render(f"last: {SUBGOALS[sg].replace('_', ' ')}   {verdict}", True, INK2),
                            (x0 + 96, y + 2))
            y += 24
            for k, s in enumerate(SUBGOALS):
                top = any(self.probs[m][p].argmax() == k for m in self.models)
                if k == true_k:
                    pygame.draw.rect(sc, TRUTH, (x0 - 4, y - 1, 124, 19), border_radius=4)
                sc.blit(self.small.render(s.replace("_", " "), True, INK if top or k == true_k else INK2), (x0, y + 1))
                for i, m in enumerate(self.models):
                    v = float(self.probs[m][p][k])
                    col = VISION if m == "vision" else RULE
                    by = y + 2 + i * 8
                    pygame.draw.rect(sc, TRACK, (bx, by, bw, 5), border_radius=2)
                    pygame.draw.rect(sc, col, (bx, by, max(1, int(bw * v)), 5), border_radius=2)
                    # value: a small model-coloured square, then the number in ink
                    pygame.draw.rect(sc, col, (vx + i * 46, y + 6, 6, 6), border_radius=1)
                    sc.blit(self.small.render(f"{v * 100:.0f}%", True, INK if top else INK2), (vx + 9 + i * 46, y + 1))
                y += 20
            y += 14
        pygame.display.flip()

    # ------------------------------------------------------------------ loop
    def handle_key(self, key, pending):
        if key == pygame.K_r:
            self.reset()
        elif self.watch:
            if key == pygame.K_SPACE:
                self.paused = not self.paused
            elif key == pygame.K_RIGHT and self.paused:
                self.tick()
            elif key == pygame.K_n:
                self.game_i = (self.game_i + 1) % len(self.games)
                self.reset()
            elif key in (pygame.K_1, pygame.K_2, pygame.K_4):
                self.speed = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_4: 4}[key]
        else:
            for p in range(2):
                if key in KEYS[p]:
                    pending[p] = KEYS[p][key]

    def run(self):
        clock = pygame.time.Clock()
        acc = 0
        pending = [None, None]
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    self.handle_key(e.key, pending)
            acc += clock.tick(60)
            step_ms = STEP_MS / (self.speed if self.watch else 1)
            if acc >= step_ms:
                acc = 0 if acc > 4 * step_ms else acc - step_ms
                if not (self.watch and (self.paused or self.finished)):
                    self.tick(pending)
                pending = [None, None]
            self.draw()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitchen", default="counter_circuit", choices=LAYOUTS)
    ap.add_argument("--model", default="both", choices=["both", "rule", "vision"])
    ap.add_argument("--watch", action="store_true", help="play back a recorded human game instead of playing")
    ap.add_argument("--game", type=int, default=None, help="which recorded test-pair game (watch mode)")
    ap.add_argument("--seen", action="store_true", help="use models that trained on this kitchen")
    a = ap.parse_args()
    Live(a.kitchen, ["vision", "rule"] if a.model == "both" else [a.model], watch=a.watch, game=a.game,
         seen=a.seen).run()


if __name__ == "__main__":
    main()
