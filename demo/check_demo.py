"""Pre-flight check for the live demo: runs it off-screen in every kitchen and mode (about 30 s).

    python demo/check_demo.py

Prints one line per kitchen and mode and ends with READY or a list of failures.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["SDL_VIDEODRIVER"] = "dummy"  # no window: just check that everything loads and runs
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live  # noqa: E402

MODES = {"watch unseen": dict(watch=True, seen=False), "watch seen": dict(watch=True, seen=True),
         "play": dict(watch=False, seen=False)}


def main():
    fails, slowest = [], 0.0
    for layout in live.LAYOUTS:
        for mode, kw in MODES.items():
            try:
                app = live.Live(layout, ["vision", "rule"], **kw)
                for _ in range(40):
                    t0 = time.time()
                    app.tick()
                    slowest = max(slowest, time.time() - t0)
                    app.draw()
                app.handle_key(live.pygame.K_r, [None, None])
                if kw["watch"]:
                    app.handle_key(live.pygame.K_n, [None, None])
                print(f"  ok    {layout:38s} {mode}", flush=True)
            except Exception as e:  # noqa: BLE001
                fails.append(f"{layout} / {mode}: {e!r}")
                print(f"  FAIL  {layout:38s} {mode}: {e!r}", flush=True)
    video = live.ROOT / "demo" / "backup_demo_counter_circuit.mp4"
    print(f"\nslowest model step: {1000 * slowest:.0f} ms (the game steps every {live.STEP_MS} ms)")
    print(f"backup video: {'found' if video.exists() else 'MISSING'}  {video.relative_to(live.ROOT)}")
    if fails or not video.exists():
        print("\nNOT READY:\n  " + "\n  ".join(fails or ["backup video missing: python demo/record_video.py"]))
        sys.exit(1)
    print("\nREADY: the live demo works in all 8 kitchens.")


if __name__ == "__main__":
    main()
