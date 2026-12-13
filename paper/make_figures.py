"""Figures for the research paper, drawn from the saved results only (nothing is typed in by hand).

Needs data/cache/, results/*.json and results/all_runs.csv
(scripts/report.py, diagnostics.py, error_analysis.py, state_head.py, poster/make_assets.py).

    python paper/make_figures.py   ->  paper/figures/*.pdf
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.load import kitchen_grids  # noqa: E402
from pa.data.rules import RECIPE_NAMES  # noqa: E402
from pa.data.splits import LAYOUTS  # noqa: E402
from pa.evaluate import LEAD_NAMES  # noqa: E402
from pa.paths import CACHE  # noqa: E402

OUT, RES = ROOT / "paper" / "figures", ROOT / "results"
C = {"markov": "#eda100", "symbolic": "#1baf7a", "vision": "#2a78d6", "rule": "#eb6834"}
MARK = {"markov": "^", "symbolic": "s", "vision": "o", "rule": "D"}
NAME = {"markov": "Markov prior", "symbolic": "Symbolic BC", "vision": "Vision-only", "rule": "Rule-conditioned"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TILE = 15
plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def clean(ax, axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c9c7c0")
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def signed(v: float) -> str:
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "−")


def title(name: str) -> str:
    return {"marshmallow_experiment_coordination": "marshmallow coord.",
            "asymmetric_advantages_tomato": "asymm. adv. tomato",
            "inverse_marshmallow_experiment": "inverse marshmallow",
            "marshmallow_experiment": "marshmallow"}.get(name, name.replace("_", " "))


def crop(frames, row, grid):
    img = np.asarray(frames[row])
    return img[: len(grid) * TILE, : len(grid[0]) * TILE]


def kitchens(index, frames, rules):
    """The eight kitchens as the model sees them, with their single recipe list."""
    grids = kitchen_grids()
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 2.45))
    for ax, name in zip(axes.flat, LAYOUTS):
        g = index[index.layout == name]
        game = g[g.game == g.game.iloc[0]]
        img = crop(frames, game.index[len(game) // 3], grids[name])
        ax.imshow(img, interpolation="nearest", extent=(0, img.shape[1], img.shape[0], 0))
        ax.set_xlim(-(195 - img.shape[1]) / 2, img.shape[1] + (195 - img.shape[1]) / 2)
        ax.set_ylim(75, 0)
        ax.axis("off")
        f = rules["features"][g.rule_id.iloc[0]]
        orders = [n.upper() for n, x in zip(RECIPE_NAMES, f[:, 2]) if x]
        ax.set_title(title(name), fontsize=7.5, pad=2.5, color=INK)
        ax.text(0.5, -0.04, " · ".join(orders), transform=ax.transAxes, ha="center", va="top", fontsize=6.8, color=INK2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.075, wspace=0.05, hspace=0.3)
    fig.savefig(OUT / "kitchens.pdf", dpi=300)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#f4f3ef", ec="#8a8984", fs=7.2, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25,
            fontweight="bold" if bold else "normal")


def arrow(ax, a, b, color="#52514e", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))


def pipeline(index, frames):
    """Model overview. Solid: used at test time. Dashed: training only. Orange: the parts that know the rules."""
    fig, ax = plt.subplots(figsize=(7.16, 2.45))
    ax.set_xlim(0, 14.32)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    grid = kitchen_grids()["counter_circuit"]
    for k, back in enumerate((14, 7, 0)):  # three of the input frames, oldest at the back
        img = crop(frames, 22575 - back, grid)
        w = 1.9
        hh = w * img.shape[0] / img.shape[1]
        x0, y0 = 0.05 + 0.17 * k, 2.6 - 0.17 * k
        ax.imshow(img, extent=(x0, x0 + w, y0, y0 + hh), interpolation="nearest", zorder=2 + k, aspect="auto")
        ax.add_patch(plt.Rectangle((x0, y0), w, hh, fill=False, ec="white", lw=1.0, zorder=2 + k))
    ax.text(1.17, 2.16, "last 8 frames (2.4 s)\n75 × 195 px", ha="center", va="top", fontsize=6.8, color=INK2)

    rule, tint, dash = C["rule"], "#fdeee7", (0, (3, 2))
    y, h = 2.35, 1.0
    mid = y + h / 2
    top = [(2.85, 1.55, "ResNet-18\nto layer3"), (4.8, 1.75, "1×1 conv, flatten\n→ 256"), (6.95, 1.15, "GRU\n256"),
           (8.75, 1.5, "FiLM\nγ · h + β"), (10.6, 1.05, "MLP"), (12.05, 2.2, "next subgoal p (8)\nfor each chef")]
    for x, w, t in top:
        film = t.startswith("FiLM")
        box(ax, x, y, w, h, t, fc=tint if film else "#ffffff" if t.startswith("next") else "#f4f3ef", ec=rule if film else "#8a8984")
    arrow(ax, (2.36, mid), (2.85, mid))
    for (x, w, _), (x2, _, _) in zip(top, top[1:]):
        arrow(ax, (x + w, mid), (x2, mid))
    ax.text(8.42, mid + 0.08, "h", fontsize=8, style="italic", ha="center", va="bottom")

    # C1: the recipe list enters through FiLM
    box(ax, 5.35, 3.95, 2.1, 0.85, "recipe list of\nthis kitchen", fc=tint, ec=rule)
    box(ax, 8.4, 3.95, 2.2, 0.85, "recipe-set encoder\n(C1)", fc=tint, ec=rule)
    arrow(ax, (7.45, 4.375), (8.4, 4.375), rule)
    arrow(ax, (9.5, 3.95), (9.5, y + h), rule)
    ax.text(9.62, 3.65, "γ, β", fontsize=7.4, va="center")

    # C2: training only
    box(ax, 7.1, 0.45, 2.1, 1.0, "state head:\nhands and pots", fc="#ffffff", ls=dash)
    arrow(ax, (8.42, mid), (8.42, 1.45), ls=dash)
    box(ax, 9.75, 0.45, 1.85, 1.0, "feasibility F\n(state + rules)", fc=tint, ec=rule, ls=dash)
    arrow(ax, (9.2, 0.95), (9.75, 0.95), ls=dash)
    box(ax, 12.05, 0.45, 2.2, 1.0, "consistency loss (C2)\n−log Σ p · F", fc=tint, ec=rule, ls=dash)
    arrow(ax, (11.6, 0.95), (12.05, 0.95), rule, dash)
    arrow(ax, (13.15, y), (13.15, 1.45), ls=dash)

    ax.plot([2.9, 3.5], [1.15, 1.15], color=INK2, lw=0.9)
    ax.text(3.62, 1.15, "used at test time", fontsize=6.8, va="center", color=INK2)
    ax.plot([2.9, 3.5], [0.75, 0.75], color=INK2, lw=0.9, ls=dash)
    ax.text(3.62, 0.75, "training only", fontsize=6.8, va="center", color=INK2)
    fig.subplots_adjust(left=0.002, right=0.998, top=0.995, bottom=0.005)
    fig.savefig(OUT / "pipeline.pdf", dpi=300)
    plt.close(fig)


def lead_time(df):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=True)
    for ax, split in zip(axes, ("seen", "unseen")):
        for k in ("symbolic", "markov", "rule", "vision"):
            d = df[(df.split == split) & (df.key == k)]
            ax.plot(range(7), [100 * d[f"lead_{b}"].mean() for b in LEAD_NAMES], color=C[k], lw=1.4, marker=MARK[k],
                    ms=3.6, mec="white", mew=0.4, label=NAME[k])
        ax.axhline(100 * df[(df.split == split) & (df.key == "frequency")].acc.mean(), color="#8a8984", lw=0.8, ls=(0, (3, 2)))
        ax.set_xticks(range(7), LEAD_NAMES, fontsize=5.8)
        ax.set_ylim(0, 100)
        ax.set_title(f"{split.capitalize()} kitchens", fontsize=7.5, loc="left", pad=3)
        clean(ax)
    axes[0].text(0.0, 21.5, "frequency prior", fontsize=5.8, color=INK2, va="bottom")
    axes[0].set_ylabel("Top-1 accuracy (%)")
    fig.supxlabel("Steps until the subgoal happens", fontsize=7.5, color=INK2, y=0.015)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=6.3, handlelength=1.5, columnspacing=0.9,
               handletextpad=0.4, bbox_to_anchor=(0.52, 1.015))
    fig.subplots_adjust(left=0.115, right=0.995, top=0.82, bottom=0.2, wspace=0.07)
    fig.savefig(OUT / "lead_time.pdf")
    plt.close(fig)


def per_kitchen(err):
    k = pd.DataFrame(err["kitchens"]["per_kitchen"]).T.sort_values("diff")
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for i, (name, r) in enumerate(k.iterrows()):
        ax.plot([100 * r.vision, 100 * r.rule], [i, i], color="#b9b7b0", lw=1.4, zorder=1)
        ax.plot(100 * r.most_common_class, i, "|", color=INK2, ms=8, mew=1.2, zorder=2)
        ax.plot(100 * r.vision, i, MARK["vision"], color=C["vision"], ms=5, mec="white", mew=0.5, zorder=3)
        ax.plot(100 * r.rule, i, MARK["rule"], color=C["rule"], ms=4.5, mec="white", mew=0.5, zorder=4)
        ax.text(62.5, i, signed(100 * r["diff"]), ha="right", va="center", fontsize=6.8)
    ax.text(62.5, len(k) - 0.35, "rule − vision", ha="right", va="bottom", fontsize=6.3, color=INK2)
    ax.set_yticks(range(len(k)), [title(n) for n in k.index], color=INK)
    ax.set_xlim(0, 63)
    ax.set_ylim(-0.6, len(k) - 0.3)
    ax.set_xlabel("Top-1 accuracy when the kitchen is held out (%)")
    clean(ax, "x")
    for m, c, n, s in ((MARK["vision"], C["vision"], NAME["vision"], 5), (MARK["rule"], C["rule"], NAME["rule"], 4.5),
                       ("|", INK2, "Most common class", 7)):
        ax.plot([], [], m, color=c, ms=s, mec="white" if m != "|" else c, mew=0.5 if m != "|" else 1.2, label=n)
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=6.3, handletextpad=0.2, columnspacing=1.0,
               bbox_to_anchor=(0.55, 1.015))
    fig.subplots_adjust(left=0.315, right=0.985, top=0.885, bottom=0.165)
    fig.savefig(OUT / "per_kitchen.pdf")
    plt.close(fig)


def errors(err, head):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 2.75), gridspec_kw={"height_ratios": [4, 4]})
    rows = [("vision", "seen"), ("rule", "seen"), ("vision", "unseen"), ("rule", "unseen")]
    parts = [("correct", "#52514e", "white", "correct"), ("possible_but_wrong", "#c9c7c0", INK, "possible, wrong"),
             ("impossible", "#d03b3b", "white", "impossible with what is held")]
    for i, (m, s) in enumerate(rows[::-1]):
        left = 0
        for key, color, ink, _ in parts:
            v = 100 * err["error_types"][f"{m}|{s}"][key]
            a.barh(i, v, left=left, color=color, height=0.68, ec="white", lw=1.0)
            a.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", color=ink, fontsize=6.8)
            left += v
    a.set_yticks(range(4), [f"{NAME[m].split('-')[0]}, {s}" for m, s in rows[::-1]], color=INK)
    a.set_xlim(0, 100)
    a.set_xticks([])
    a.spines[:].set_visible(False)
    for _, color, _, n in parts:
        a.bar(0, 0, color=color, label=n)
    a.legend(loc="lower center", bbox_to_anchor=(0.4, 0.98), ncol=3, frameon=False, fontsize=6.3, handlelength=0.9,
             handleheight=0.9, columnspacing=1.0, handletextpad=0.4)
    a.set_title("(a) Share of predictions (%)", fontsize=7.5, loc="left", pad=14, x=-0.295)

    v = {s: head[f"vision|{s}"] for s in ("seen", "unseen")}
    lines = [("hands, seen", v["seen"]["held_acc"], v["seen"]["held_majority"]),
             ("hands, unseen", v["unseen"]["held_acc"], v["unseen"]["held_majority"]),
             ("pots, seen", v["seen"]["pot_acc"], v["seen"]["pot_majority"]),
             ("pots, unseen", v["unseen"]["pot_acc"], v["unseen"]["pot_majority"])]
    for i, (_, acc, maj) in enumerate(lines[::-1]):
        b.barh(i, 100 * acc, color=C["vision"], height=0.6)
        b.text(100 * acc + 1.2, i, f"{100 * acc:.0f}", va="center", fontsize=6.8)
        b.plot([100 * maj] * 2, [i - 0.42, i + 0.42], color=INK, lw=1.2)
    b.set_yticks(range(4), [l[0] for l in lines[::-1]], color=INK)
    b.set_xlim(0, 100)
    b.set_xlabel("Accuracy (%); black line: most common answer", fontsize=7)
    clean(b, "x")
    b.set_title("(b) State head of the vision-only model", fontsize=7.5, loc="left", pad=3, x=-0.295)
    fig.subplots_adjust(left=0.225, right=0.965, top=0.885, bottom=0.125, hspace=0.36)
    fig.savefig(OUT / "errors.pdf")
    plt.close(fig)


def failures():
    ex = json.loads((ROOT / "poster" / "assets" / "examples.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.72))
    say = lambda s: s.replace("_", " ")  # noqa: E731
    for n, (ax, e) in enumerate(zip(axes, ex)):
        ax.imshow(Image.open(ROOT / "poster" / "assets" / f"fail_{n}.png"), interpolation="nearest")
        ax.axis("off")
        held = "empty hands" if e["held"] == "none" else f"holds {e['held']}"
        ax.set_title(f"({'ab'[n]}) {e['chef']} chef, {held}", fontsize=7.2, pad=2.5, loc="left")
        for j, (who, p) in enumerate((("new to it", e["unseen"]), ("trained on it", e["seen"]))):
            ax.text(0, -0.06 - 0.125 * j, f"{who}: {say(p['goal'])} {100 * p['p']:.0f}%", transform=ax.transAxes,
                    va="top", fontsize=6.6, color=INK)
        ax.text(0, -0.06 - 0.25, f"truth: {say(e['seen']['true'])}", transform=ax.transAxes, va="top", fontsize=6.6, color=INK2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.235, wspace=0.05)
    fig.savefig(OUT / "failures.pdf", dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(CACHE / "index.parquet").reset_index(drop=True)
    frames = np.load(CACHE / "frames.npy", mmap_mode="r")
    err = json.loads((RES / "error_analysis.json").read_text())
    kitchens(index, frames, np.load(CACHE / "rules.npz"))
    pipeline(index, frames)
    lead_time(pd.read_csv(RES / "all_runs.csv"))
    per_kitchen(err)
    errors(err, json.loads((RES / "state_head.json").read_text()))
    failures()


if __name__ == "__main__":
    main()
