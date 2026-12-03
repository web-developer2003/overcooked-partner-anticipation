"""Record a backup video of the live demo (watch mode) — the model really runs on every frame.

The same recorded test-pair game is played twice: first with models for which the kitchen is unseen,
then with models that trained on other pairs playing it. Title cards in between; H.264 MP4 via ffmpeg.

    python demo/record_video.py [--kitchen counter_circuit] [--game N] [--out demo/backup_demo.mp4]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"  # render off-screen
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live  # noqa: E402
from live import BG, INK, INK2, STEP_MS, pygame  # noqa: E402

FPS = 20
FRAMES_PER_STEP = round(STEP_MS / (1000 / FPS))  # 150 ms per game step → 3 video frames


class Recorder:
    def __init__(self, path: Path, size: tuple[int, int]):
        self.size = size
        self.proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "animation",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, surface, repeat: int = 1):
        rgb = np.ascontiguousarray(pygame.surfarray.array3d(surface).swapaxes(0, 1))
        for _ in range(repeat):
            self.proc.stdin.write(rgb.tobytes())
        self.frames += repeat

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        if self.proc.returncode:
            raise RuntimeError("ffmpeg failed")


def card(size, lines, seconds, rec: Recorder):
    """A title card: list of (text, font size, bold, colour)."""
    surf = pygame.Surface(size)
    surf.fill(BG)
    rendered = [pygame.font.SysFont("Helvetica", s, bold=b).render(t, True, c) for t, s, b, c in lines]
    total = sum(r.get_height() + 14 for r in rendered) - 14
    y = (size[1] - total) // 2
    for r in rendered:
        surf.blit(r, (60, y))
        y += r.get_height() + 14
    rec.write(surf, repeat=int(seconds * FPS))


def play_through(app, rec: Recorder, hold_s: float = 2.0):
    while not app.finished:
        app.draw()
        rec.write(app.screen, FRAMES_PER_STEP)
        app.tick()
    app.draw()
    rec.write(app.screen, int(hold_s * FPS))
    return {m: tuple(v) for m, v in app.score.items()}


def overall(model: str, split: str) -> str:
    """Mean top-1 accuracy over all test games, folds and seeds (results/all_runs.csv)."""
    import pandas as pd

    df = pd.read_csv(live.ROOT / "results" / "all_runs.csv")
    return f"{100 * df[(df.key == model) & (df.split == split)].acc.mean():.0f}%"


def rate(score):
    hit, n = score
    return f"{hit} of {n} ({100 * hit / n:.0f}%)" if n else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kitchen", default="counter_circuit", choices=live.LAYOUTS)
    ap.add_argument("--game", type=int, default=None, help="which recorded test-pair game (default: the middle one)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else live.ROOT / "demo" / f"backup_demo_{a.kitchen}.mp4"

    unseen = live.Live(a.kitchen, ["vision", "rule"], watch=True, game=a.game, seen=False)
    size = unseen.screen.get_size()
    rec = Recorder(out, size)
    n_games = len(unseen.games)
    game_txt = f"recorded human game {unseen.game_i + 1} of {n_games} in {a.kitchen}, played by a test pair never used for training"

    card(size, [
        ("Partner anticipation: the trained model running live", 30, True, INK),
        (game_txt, 18, False, INK2),
        ("Every 2nd game step the model sees the last 8 frames + the recipe list and forecasts each chef's next subgoal.", 16, False, INK2),
        ("Yellow = what the chef actually did next.", 16, False, INK2),
    ], 5, rec)
    card(size, [
        ("1 / 2   Unseen kitchen", 30, True, INK),
        (f"Fold {unseen.fold} models: {a.kitchen} was held out of their training.", 18, False, INK2),
    ], 3, rec)
    s_unseen = play_through(unseen, rec)

    seen = live.Live(a.kitchen, ["vision", "rule"], watch=True, game=unseen.game_i, seen=True)
    card(size, [
        ("2 / 2   Seen kitchen, same game", 30, True, INK),
        (f"Fold {seen.fold} models: trained on other pairs playing {a.kitchen}.", 18, False, INK2),
    ], 3, rec)
    s_seen = play_through(seen, rec)

    card(size, [
        ("Subgoals anticipated about 1 s before they happened, in this game", 26, True, INK),
        (f"Unseen kitchen:   vision-only {rate(s_unseen['vision'])}   ·   rule-conditioned {rate(s_unseen['rule'])}", 18, False, INK),
        (f"Seen kitchen:       vision-only {rate(s_seen['vision'])}   ·   rule-conditioned {rate(s_seen['rule'])}", 18, False, INK),
        ("Same network and players; the only change is whether the models trained on this kitchen.", 16, False, INK2),
        (" ", 10, False, INK2),
        ("One game is noisy. Over all test games (top-1 accuracy, 3 seeds × 4 folds):", 16, True, INK),
        (f"Unseen kitchens:   vision-only {overall('vision', 'unseen')}   ·   rule-conditioned {overall('rule', 'unseen')}", 16, False, INK2),
        (f"Seen kitchens:       vision-only {overall('vision', 'seen')}   ·   rule-conditioned {overall('rule', 'seen')}", 16, False, INK2),
    ], 8, rec)
    rec.close()
    print(f"{out}  {rec.frames / FPS:.0f} s  {size[0]}x{size[1]}")
    print("unseen", s_unseen, "seen", s_seen)


if __name__ == "__main__":
    main()
