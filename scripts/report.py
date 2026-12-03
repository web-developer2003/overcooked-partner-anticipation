"""Aggregate every finished run into tables, paired bootstrap tests and figures.

    python scripts/report.py      ->  results/RESULTS.md, results/summary.json, results/figures/*.png
Works on partial results (whatever runs exist).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pa.data.events import SUBGOALS  # noqa: E402
from pa.data.splits import FOLDS, SHORT  # noqa: E402
from pa.evaluate import LEAD_NAMES, ece  # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "results"
FIG = OUT / "figures"

NAMES = {
    "frequency": "Frequency prior",
    "markov": "Markov prior",
    "symbolic": "Symbolic BC (privileged)",
    "vision": "Vision-only CNN-GRU",
    "rule": "Rule-conditioned (C1+C2)",
    "film": "FiLM only (C1)",
    "cons": "Consistency loss only (C2)",
    "rule_T1": "Rule-conditioned, T=1",
    "rule_shuf": "Rule-cond., shuffled rules",
    "film_shuf": "FiLM only, shuffled rules",
    "rule_mask": "Rule-cond. + test-time mask",
    "cons_mask": "Consistency only + test-time mask",
}
BAR_LABELS = {"frequency": "Frequency\nprior", "markov": "Markov\nprior", "symbolic": "Symbolic BC\n(privileged)",
              "vision": "Vision-only", "rule": "Rule-cond.\n(C1+C2)", "film": "FiLM only\n(C1)",
              "cons": "Consistency\nonly (C2)", "rule_T1": "Rule-cond.\nT=1"}
# colour follows the model (fixed categorical order, validated reference palette)
COLORS = {"vision": "#2a78d6", "rule": "#eb6834", "symbolic": "#1baf7a", "markov": "#eda100", "frequency": "#8a8984",
          "film": "#e87ba4", "cons": "#6250d6", "rule_T1": "#008300"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ------------------------------------------------------------------------------------------ loading
def parse_run(name: str):
    m = re.fullmatch(r"(vision|rule|film|cons)_T(\d+)_f(\d)_s(\d)", name)
    if m:
        v, T, f, s = m.groups()
        return (v if T == "8" else f"{v}_T{T}"), int(f), int(s)
    m = re.fullmatch(r"(frequency|markov)_f(\d)", name)
    if m:
        return m.group(1), int(m.group(2)), 0
    m = re.fullmatch(r"symbolic_f(\d)_s(\d)", name)
    if m:
        return "symbolic", int(m.group(1)), int(m.group(2))
    return None


def collect():
    rows, preds = [], {}
    for d in sorted(RUNS.iterdir()):
        parsed = parse_run(d.name)
        if not parsed or not (d / "metrics.json").exists():
            continue
        base, fold, seed = parsed
        res = json.load(open(d / "metrics.json")).get("results", {})
        for set_name, r in res.items():
            split = "seen" if set_name.startswith("test_seen") else "unseen"
            suffix = set_name.split("_")[-1]
            key = f"{base}_{suffix}" if suffix in ("shuf", "mask") else base
            rows.append(dict(key=key, fold=fold, seed=seed, split=split, acc=r["acc"], f1=r["macro_f1"],
                             nll=r["nll"], ece=r["ece"], n=r["n"],
                             **{f"lead_{k}": v["acc"] for k, v in r["lead"].items()}))
            preds[(key, fold, seed, split)] = d / f"preds_{set_name}.npz"
    return pd.DataFrame(rows), preds


def load_preds(path):
    p = dict(np.load(path, allow_pickle=True))
    order = np.lexsort((p["chef"], p["row"]))
    return {k: v[order] for k, v in p.items()}


# ------------------------------------------------------------------------------------------ stats
def pm(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std():.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "–")


def paired(preds, a, b, split, seeds=None, n_boot=2000, seed=0):
    """Paired bootstrap over test games of (a - b): accuracy and NLL, seed-averaged per sample, pooled over folds."""
    ca, cb, la, lb, games = [], [], [], [], []
    for f in range(4):
        sa = {s for (k, ff, s, sp) in preds if k == a and ff == f and sp == split}
        sb = {s for (k, ff, s, sp) in preds if k == b and ff == f and sp == split}
        common = sorted((sa & sb) if seeds is None else (sa & sb & set(seeds)))
        if not common:
            continue
        PA = [load_preds(preds[(a, f, s, split)]) for s in common]
        PB = [load_preds(preds[(b, f, s, split)]) for s in common]
        assert all(np.array_equal(p["row"], PA[0]["row"]) for p in PA + PB)
        y = PA[0]["label"]
        acc = lambda P: np.mean([p["probs"].argmax(1) == y for p in P], 0)  # noqa: E731
        nl = lambda P: np.mean([-np.log(np.clip(p["probs"][np.arange(len(y)), y], 1e-8, None)) for p in P], 0)  # noqa: E731
        ca.append(acc(PA)); cb.append(acc(PB)); la.append(nl(PA)); lb.append(nl(PB)); games.append(PA[0]["game"])
    if not ca:
        return None
    ca, cb, la, lb, games = map(np.concatenate, (ca, cb, la, lb, games))
    d_acc, d_nll = ca - cb, la - lb
    uniq = np.unique(games)
    idx = {g: np.flatnonzero(games == g) for g in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        boots.append((d_acc[sel].mean(), d_nll[sel].mean()))
    boots = np.array(boots)
    return {"d_acc": float(d_acc.mean()), "d_acc_ci": np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
            "p_acc_le_0": float((boots[:, 0] <= 0).mean()),
            "d_nll": float(d_nll.mean()), "d_nll_ci": np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
            "n_games": int(len(uniq)), "n": int(len(d_acc))}


def gap_test(preds, a, b, n_boot=2000, seed=0):
    """Is (a - b) larger on unseen than on seen kitchens? Bootstrap over games shared by both pools."""
    per = {}
    for split in ("seen", "unseen"):
        cs, gs = [], []
        for f in range(4):
            common = sorted({s for (k, ff, s, sp) in preds if k == a and ff == f and sp == split}
                            & {s for (k, ff, s, sp) in preds if k == b and ff == f and sp == split})
            if not common:
                continue
            PA = [load_preds(preds[(a, f, s, split)]) for s in common]
            PB = [load_preds(preds[(b, f, s, split)]) for s in common]
            y = PA[0]["label"]
            cs.append(np.mean([p["probs"].argmax(1) == y for p in PA], 0) - np.mean([p["probs"].argmax(1) == y for p in PB], 0))
            gs.append(PA[0]["game"])
        if not cs:
            return None
        per[split] = (np.concatenate(cs), np.concatenate(gs))
    games = np.unique(np.concatenate([per[s][1] for s in per]))
    idx = {s: {g: np.flatnonzero(per[s][1] == g) for g in games} for s in per}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(games, len(games))
        m = {s: per[s][0][np.concatenate([idx[s][g] for g in pick])].mean() for s in per}
        vals.append(m["unseen"] - m["seen"])
    point = per["unseen"][0].mean() - per["seen"][0].mean()
    return {"gain_unseen_minus_seen": float(point), "ci": np.percentile(vals, [2.5, 97.5]).tolist(),
            "p_le_0": float((np.array(vals) <= 0).mean())}


# ------------------------------------------------------------------------------------------ figures
def style(ax, title=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def fig_main(df, keys, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split in zip(axes, ("seen", "unseen")):
        d = df[(df.split == split) & df.key.isin(keys)]
        xs = [k for k in keys if k in set(d.key)]
        means = [d[d.key == k].acc.mean() for k in xs]
        stds = [d[d.key == k].acc.std(ddof=0) for k in xs]
        ax.bar(range(len(xs)), means, yerr=stds, width=0.6, color=[COLORS[k] for k in xs],
               error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.02, f"{m:.2f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(xs)), [BAR_LABELS[k] for k in xs], fontsize=8.5)
        style(ax, f"{'Seen' if split == 'seen' else 'Unseen'} kitchens", "Top-1 accuracy" if split == "seen" else None)
        ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_lead(df, keys, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split in zip(axes, ("seen", "unseen")):
        for k in keys:
            d = df[(df.split == split) & (df.key == k)]
            if d.empty:
                continue
            y = [d[f"lead_{b}"].mean() for b in LEAD_NAMES]
            ax.plot(range(len(LEAD_NAMES)), y, lw=2, color=COLORS[k], marker="o", ms=4, label=NAMES[k])
        ax.set_xticks(range(len(LEAD_NAMES)), LEAD_NAMES)
        ax.set_xlabel("Steps until the subgoal happens (1 step ≈ 0.15 s)", color=INK2, fontsize=9)
        style(ax, f"Lead-time curve — {split} kitchens", "Top-1 accuracy" if split == "seen" else None)
        ax.set_ylim(0, 1)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_per_kitchen(df, keys, path):
    d = df[(df.split == "unseen") & df.key.isin(keys)]
    layouts = [l for f in FOLDS for l in f]
    fold_of = {l: i for i, f in enumerate(FOLDS) for l in f}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        vals = []
        for l in layouts:
            # per-kitchen accuracy needs predictions; fall back to fold mean if unavailable
            vals.append(PER_KITCHEN.get((k, l), np.nan))
        ax.bar(np.arange(len(layouts)) + (j - (len(keys) - 1) / 2) * w, vals, width=w * 0.92, color=COLORS[k], label=NAMES[k])
    ax.set_xticks(range(len(layouts)), [f"{SHORT[l]}\n(fold {fold_of[l]})" for l in layouts], fontsize=8)
    style(ax, "Accuracy on each kitchen when it is held out (unseen)", "Top-1 accuracy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=len(keys), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


PER_KITCHEN: dict = {}


def per_kitchen_acc(preds, keys):
    for k in keys:
        for (kk, f, s, split), path in preds.items():
            if kk != k or split != "unseen":
                continue
            p = load_preds(path)
            for l in np.unique(p["layout"]):
                m = p["layout"] == l
                PER_KITCHEN.setdefault((k, l, "list"), []).append((p["probs"][m].argmax(1) == p["label"][m]).mean())
    for (k, l, tag), v in list(PER_KITCHEN.items()):
        if tag == "list":
            PER_KITCHEN[(k, l)] = float(np.mean(v))


def fig_reliability(preds, keys, path):
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    for k in keys:
        P = [load_preds(v) for (kk, f, s, sp), v in preds.items() if kk == k and sp == "unseen"]
        if not P:
            continue
        probs = np.concatenate([p["probs"] for p in P])
        y = np.concatenate([p["label"] for p in P])
        conf, corr = probs.max(1), probs.argmax(1) == y
        edges = np.linspace(0, 1, 11)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 50:
                xs.append(conf[m].mean()); ys.append(corr[m].mean())
        ax.plot(xs, ys, marker="o", ms=4, lw=2, color=COLORS[k], label=f"{NAMES[k]} (ECE {ece(probs, y):.3f})")
    style(ax, "Calibration — unseen kitchens", "Observed accuracy")
    ax.set_xlabel("Predicted confidence", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_confusion(preds, key, path):
    P = [load_preds(v) for (kk, f, s, sp), v in preds.items() if kk == key and sp == "unseen"]
    if not P:
        return
    y = np.concatenate([p["label"] for p in P])
    yhat = np.concatenate([p["probs"].argmax(1) for p in P])
    cm = np.zeros((8, 8))
    np.add.at(cm, (y, yhat), 1)
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    labels = [s.replace("_", " ") for s in SUBGOALS]
    ax.set_xticks(range(8), labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(8), labels, fontsize=8)
    for i in range(8):
        for j in range(8):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.55 else INK)
    ax.set_xlabel("Predicted next subgoal", color=INK2, fontsize=9)
    ax.set_ylabel("True next subgoal", color=INK2, fontsize=9)
    ax.set_title(f"{NAMES[key]} — unseen kitchens (row-normalised)", fontsize=10, loc="left", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ main
def table(df, keys, splits=("seen", "unseen"), seeds=None):
    lines = ["| Model | Split | Runs | Accuracy | Macro-F1 | NLL | ECE |", "|---|---|---|---|---|---|---|"]
    for k in keys:
        for sp in splits:
            d = df[(df.key == k) & (df.split == sp)]
            if seeds is not None:
                d = d[d.seed.isin(seeds)]
            if d.empty:
                continue
            lines.append(f"| {NAMES[k]} | {sp} | {len(d)} | {pm(d.acc)} | {pm(d.f1)} | {pm(d.nll)} | {pm(d.ece)} |")
    return "\n".join(lines)


def gap_table(df, keys):
    lines = ["| Model | Seen acc | Unseen acc | Gap (seen − unseen) |", "|---|---|---|---|"]
    for k in keys:
        s = df[(df.key == k) & (df.split == "seen")].set_index(["fold", "seed"]).acc
        u = df[(df.key == k) & (df.split == "unseen")].set_index(["fold", "seed"]).acc
        common = s.index.intersection(u.index)
        if len(common):
            lines.append(f"| {NAMES[k]} | {pm(s[common])} | {pm(u[common])} | {pm(s[common] - u[common])} |")
    return "\n".join(lines)


def fmt_paired(r):
    if r is None:
        return "–"
    return (f"Δacc {r['d_acc']:+.4f} [95% CI {r['d_acc_ci'][0]:+.4f}, {r['d_acc_ci'][1]:+.4f}], "
            f"P(Δ≤0)={r['p_acc_le_0']:.3f}; ΔNLL {r['d_nll']:+.4f} [{r['d_nll_ci'][0]:+.4f}, {r['d_nll_ci'][1]:+.4f}] "
            f"({r['n_games']} games)")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df, preds = collect()
    if df.empty:
        print("no finished runs")
        return
    df.to_csv(OUT / "all_runs.csv", index=False)
    main_keys = [k for k in ["frequency", "markov", "symbolic", "vision", "rule"] if k in set(df.key)]
    abl_keys = [k for k in ["vision", "film", "cons", "rule", "rule_T1", "rule_shuf", "film_shuf", "rule_mask", "cons_mask"]
                if k in set(df.key)]

    tests = {}
    for split in ("seen", "unseen"):
        tests[f"rule_vs_vision_{split}"] = paired(preds, "rule", "vision", split)
        tests[f"rule_vs_shuffled_{split}"] = paired(preds, "rule", "rule_shuf", split)
        tests[f"film_vs_vision_{split}"] = paired(preds, "film", "vision", split, seeds=[0])
        tests[f"cons_vs_vision_{split}"] = paired(preds, "cons", "vision", split, seeds=[0])
        tests[f"rule_T8_vs_T1_{split}"] = paired(preds, "rule", "rule_T1", split, seeds=[0])
        tests[f"rule_vs_symbolic_{split}"] = paired(preds, "rule", "symbolic", split)
    tests["rule_gain_unseen_vs_seen"] = gap_test(preds, "rule", "vision")

    vis_keys = [k for k in ["markov", "symbolic", "vision", "rule"] if k in set(df.key)]
    fig_main(df, main_keys, FIG / "main_accuracy.png")
    fig_lead(df, vis_keys, FIG / "lead_time.png")
    per_kitchen_acc(preds, [k for k in ["symbolic", "vision", "rule"] if k in set(df.key)])
    fig_per_kitchen(df, [k for k in ["symbolic", "vision", "rule"] if k in set(df.key)], FIG / "per_kitchen_unseen.png")
    fig_reliability(preds, [k for k in ["vision", "rule"] if k in set(df.key)], FIG / "calibration_unseen.png")
    fig_confusion(preds, "rule" if "rule" in set(df.key) else "vision", FIG / "confusion_unseen.png")

    md = ["# Results", "", f"Runs found: {df.drop_duplicates(['key', 'fold', 'seed']).groupby('key').size().to_dict()}", "",
          "## Main comparison (mean ± std over folds × seeds)", "", table(df, main_keys), "",
          "## Seen vs unseen gap (per fold and seed)", "", gap_table(df, main_keys), "",
          "## Ablations (seed 0 only, mean ± std over the 4 folds)", "", table(df, abl_keys, seeds=[0]), "",
          "## Paired bootstrap tests over test games (pooled over folds)", ""]
    for k, r in tests.items():
        if k == "rule_gain_unseen_vs_seen":
            md.append(f"- **Rule gain larger on unseen than seen?** " + (
                "–" if r is None else f"(Δunseen − Δseen) = {r['gain_unseen_minus_seen']:+.4f} "
                f"[95% CI {r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}], P(≤0)={r['p_le_0']:.3f}"))
        else:
            md.append(f"- **{k}**: {fmt_paired(r)}")
    diag_path = OUT / "diagnostics.json"
    if diag_path.exists():
        diag = json.load(open(diag_path))
        md += ["", "## Why the rules are not used (scripts/diagnostics.py, seed-0 models)", "",
               "| Fold | Kitchen probe acc. (chance) | Rule swap: mean TV, seen / unseen | FiLM common part / between-set spread |",
               "|---|---|---|---|"]
        for f, r in diag.items():
            md.append(f"| {f[-1]} | {r['kitchen_probe_acc']:.3f} ({r['kitchen_probe_chance']:.3f}) | "
                      f"{r['rule_tv_seen']:.4f} / {r['rule_tv_unseen']:.4f} | {r['film_common_norm']:.2f} / {r['film_between_set_std']:.2f} |")
    md += ["", "## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in sorted(FIG.glob("*.png"))]
    (OUT / "RESULTS.md").write_text("\n".join(md) + "\n")
    json.dump({"tests": tests, "per_kitchen_unseen": {f"{key[0]}|{key[1]}": v for key, v in PER_KITCHEN.items() if len(key) == 2}},
              open(OUT / "summary.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
