"""Tables for the research paper, written straight from the result files.

    python paper/make_tables.py   ->  paper/tables/{main,tests,diagnostics}.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, RES = ROOT / "paper" / "tables", ROOT / "results"
sign = lambda v, d=1: (f"{v:+.{d}f}" if round(abs(v), d) else f"{0:.{d}f}").replace("-", "−")  # noqa: E731


def main_table():
    df = pd.read_csv(RES / "all_runs.csv")
    rows = [("frequency", "Frequency prior"), ("markov", "Markov prior$^{a}$"), ("symbolic", "Symbolic BC$^{b}$"),
            ("vision", "Vision-only"), ("rule", "Rule-conditioned")]
    lines = []
    for split in ("seen", "unseen"):
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{split.capitalize()} kitchens}}}} \\")
        for key, name in rows:
            d = df[(df.split == split) & (df.key == key)]
            pct = lambda c: f"{100 * d[c].mean():.1f} ± {100 * d[c].std(ddof=0):.1f}"  # noqa: E731
            raw = lambda c: f"{d[c].mean():.2f} ± {d[c].std(ddof=0):.2f}"  # noqa: E731
            lines.append(f"{name} & {pct('acc')} & {pct('f1')} & {raw('nll')} & {raw('ece')} \\\\")
        if split == "seen":
            lines.append(r"\midrule")
    return lines


def test_table():
    t = json.loads((RES / "summary.json").read_text())["tests"]
    rows = [("rule_vs_vision", "Both (C1+C2) − vision-only", 3), ("film_vs_vision", "FiLM only (C1) − vision-only", 1),
            ("cons_vs_vision", "Loss only (C2) − vision-only", 1), ("rule_vs_shuffled", "Right rules − shuffled rules", 3),
            ("rule_T8_vs_T1", "8 frames − 1 frame", 1)]
    cell = lambda r: f"{sign(100 * r['d_acc'])} [{sign(100 * r['d_acc_ci'][0])}, {sign(100 * r['d_acc_ci'][1])}]"  # noqa: E731
    return [f"{name} & {seeds} & {cell(t[k + '_seen'])} & {cell(t[k + '_unseen'])} \\\\" for k, name, seeds in rows]


def diagnostics_table():
    d = json.loads((RES / "diagnostics.json").read_text())
    return [f"{f[-1]} & {100 * r['kitchen_probe_acc']:.1f} ({100 * r['kitchen_probe_chance']:.1f}) & "
            f"{100 * r['rule_tv_seen']:.1f} / {100 * r['rule_tv_unseen']:.1f} & "
            f"{r['film_common_norm']:.1f} / {r['film_between_set_std']:.1f} \\\\" for f, r in d.items()]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lines in (("main", main_table()), ("tests", test_table()), ("diagnostics", diagnostics_table())):
        (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print(f"--- {name}", *lines, sep="\n")
