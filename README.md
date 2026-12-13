# Rule-conditioned partner anticipation in Overcooked-AI

Computer Vision (4th year, 2026–27) research project — Jamshid Vakhobov (230165), group CS-1.
Proposal: [`docs/CV_Proposal_Overcooked_Partner_Anticipation.pdf`](docs/CV_Proposal_Overcooked_Partner_Anticipation.pdf) ·
Implementation plan: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) ·
Results: [`results/RESULTS.md`](results/RESULTS.md)

**Question.** Does conditioning a visual-history model on the kitchen's known recipe rules improve
anticipation of a human partner's next subgoal, compared with the same model without rules, and is the
gain larger in kitchens never seen in training?

**What the model sees.** The last T = 8 rendered top-down frames (one every 2 game steps, ≈ 2.4 s) and,
for the rule-conditioned variant, the kitchen's recipe list. Never the simulator state, never the future.

**What it predicts.** For each chef, a distribution over the next subgoal:
`fetch onion · fetch tomato · fetch dish · add to pot · start cooking · pick up soup · serve · place on counter`.

## Answer

**No.** Over 3 seeds × 4 leave-two-kitchens-out folds (36 training runs in all, ablations included), conditioning on the recipe rules
does not help in unseen kitchens, and its small gain in seen kitchens comes from the consistency loss,
not from the model reading the rules.

| Top-1 accuracy (8 classes) | Seen kitchens | Unseen kitchens |
|---|---|---|
| Frequency prior | 19.7% | 19.7% |
| Markov prior (previous subgoal) | 60.2% | 60.2% |
| Symbolic BC on simulator state (privileged) | 75.6% | 59.6% |
| Vision-only CNN-GRU | 66.1% | 35.2% |
| Rule-conditioned (FiLM + consistency) | 68.0% | 34.7% |

Paired bootstrap over test games, rule-conditioned minus vision-only:

- **Seen kitchens:** +1.9 points [95% CI +1.4, +2.4].
- **Unseen kitchens:** −0.5 points [−1.3, +0.3].
- **Seen gain minus unseen gain:** −2.4 points [−3.4, −1.3]. The gain is larger on seen kitchens, the
  opposite of what the hypothesis predicted.
- **Calibration in unseen kitchens:** the rule model is worse calibrated there (NLL +0.33, ECE 0.32 vs 0.24).

Why (`scripts/diagnostics.py`, ablations over 4 folds):

- **The rules are ignored.** Shuffling them changes accuracy by less than 0.1 points. Swapping in another
  kitchen's rules moves the predicted distribution by only 0.3–1.3% (total variation).
- **The model identifies the kitchen from the image instead.** A linear probe on the vision model's GRU
  state names the kitchen with 93–98% accuracy, where chance is 17–29%. The recipe list adds nothing the
  pixels do not already give.
- **FiLM alone does nothing:** +0.0 points seen. The consistency loss alone gives the seen gain:
  +2.2 points [+1.5, +2.8].
- **Unseen kitchens are hard for every pixel model.** Vision models lose about 31 points from seen to
  unseen kitchens and fall below the Markov prior there. The symbolic model loses 16. The bottleneck is
  visual generalisation to new layouts, which rule conditioning does not address.

Full tables, tests and figures: [`results/RESULTS.md`](results/RESULTS.md). Method and deviations from the
proposal: [`docs/METHODS.md`](docs/METHODS.md).

## Pipeline

```
human–human games (Overcooked-AI 2020, 287 games, 8 kitchens)
  └─ pa.data.build   render every 2nd state with the built-in StateVisualizer (75×195 px, native 15 px tiles)
                     label each chef's next subgoal from interaction events; auxiliary state labels
  └─ pa.train        frames t−7..t → ResNet-18 (ImageNet) → GRU → [FiLM(recipe-set embedding)] → 2 × 8 logits
                     [+ state head → rule-consistency loss]           variants: vision · film · cons · rule
  └─ pa.evaluate     accuracy, macro-F1, NLL, ECE, lead-time curves, bootstrap CIs over test games
  └─ scripts/report  tables, paired bootstrap tests, figures → results/
```

| Contribution | Where |
|---|---|
| C1 rule conditioning: DeepSets recipe-set encoder → FiLM on the GRU state | `pa/models/net.py` (`RecipeSetEncoder`) |
| C2 rule-consistency loss: state head (held objects, pots) + recipe rules → soft feasibility mask | `pa/data/rules.py` (`feasibility`), `pa/models/net.py` (`losses`) |
| C3 protocol: subgoal labels, pair-disjoint splits, leave-two-kitchens-out folds, lead-time curves | `pa/data/events.py`, `pa/data/splits.py`, `pa/evaluate.py` |
| Baselines: frequency prior, Markov prior, symbolic BC on simulator features (privileged) | `pa/baselines.py` |

## Setup and usage

The repository holds the code only. The Python environment, the Overcooked-AI framework, the rendered data
and the trained models are recreated by the steps below.

**Requirements**

- Python 3.10, git and [uv](https://docs.astral.sh/uv/) (plain `pip` works too).
- macOS on Apple Silicon (uses the MPS GPU) or Linux with an NVIDIA GPU (CUDA). The CPU works but training is slow.
- About 5 GB of free disk: Overcooked-AI with its human data (~0.4 GB), the Python environment (~1.2 GB),
  the rendered frame cache (2.4 GB).
- Optional: `ffmpeg` for the demo video, Node.js 18+ for the slide deck.

All commands run from the repository root.

### 1. Python environment

```bash
uv venv --python 3.10 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install -r requirements.txt
```

Without uv: `python3.10 -m venv .venv`, activate it, then `pip install -r requirements.txt`.
Activate the environment (`source .venv/bin/activate`) in every new terminal before running anything below.

### 2. Overcooked-AI (simulator, renderer and the human–human data)

```bash
git clone https://github.com/HumanCompatibleAI/overcooked_ai.git third_party/overcooked_ai
```

```bash
git -C third_party/overcooked_ai checkout 739950a079cdaed5a44fcc662efc40244c205d06
```

```bash
uv pip install --no-deps -e third_party/overcooked_ai
```

The checkout pins the exact upstream version the results were produced with.

### 3. Check the installation

```bash
python -m pytest -q
```

Expected: `38 passed`. The tests do not need the data.

### 4. Prepare the data (once)

Convert the human-data pickles to Parquet. The converter uses a whitelisted unpickler, so no code from a
downloaded pickle can run; everything downstream reads Parquet.

```bash
python -I scripts/convert_human_data.py third_party/overcooked_ai/src/human_aware_rl/static/human_data/cleaned data/raw
```

Render every 2nd game state (75×195 px frames) and build the labels. Writes `data/cache/` (2.4 GB, 56,726 frames):

```bash
python -m pa.data.build
```

### 5. Baselines

Frequency prior, Markov prior and symbolic behaviour cloning, for every fold and seed:

```bash
python -m pa.baselines
```

### 6. Train

One model, for example the rule-conditioned variant on fold 0 (about 10–15 minutes on an Apple M3):

```bash
python -m pa.train --variant rule --fold 0 --seed 0 --aux 1 --aug 0 --pool flatten --save_model
```

- `--variant`: `vision` (no rules), `film` (C1), `cons` (C2) or `rule` (C1 + C2).
- `--fold`: which two kitchens are held out as unseen (table below).
- The flags `--aux 1 --aug 0 --pool flatten` are the settings of the reported experiments.
- Output: `runs/<variant>_T8_f<fold>_s<seed>/` with `metrics.json`, test predictions, and `model.pt`
  if `--save_model` is given.

| Fold | Unseen kitchens |
|---|---|
| 0 | asymmetric_advantages_tomato, marshmallow_experiment_coordination |
| 1 | counter_circuit, marshmallow_experiment |
| 2 | cramped_corridor, inverse_marshmallow_experiment |
| 3 | soup_coordination, you_shall_not_pass |

The full experiment grid: 36 runs, about 7–9 hours on an Apple M3. It is resumable, so finished runs are
skipped when you restart it. On macOS, `caffeinate -i` keeps the computer awake:

```bash
caffeinate -i python scripts/run_grid.py
```

### 7. Results

Tables, paired bootstrap tests and figures into `results/` (needs the baselines and the grid):

```bash
python scripts/report.py
```

Diagnostics of why the rules are not used (kitchen probe, rule swap, FiLM norms; needs the seed-0 models):

```bash
python scripts/diagnostics.py
```

Error types and the check by kitchen and by pair (needs the grid):

```bash
python scripts/error_analysis.py
```

How well the models read the chefs' hands and the pots (needs the seed-0 models):

```bash
python scripts/state_head.py
```

## Paper

[`paper/paper.pdf`](paper/paper.pdf). Its figures and tables are drawn from the files in `results/`
(the two failure pictures come from `python poster/make_assets.py`):

```bash
python paper/make_figures.py && python paper/make_tables.py
```

The PDF is built with [tectonic](https://tectonic-typesetting.github.io) (uses fonts that ship with macOS):

```bash
cd paper && tectonic paper.tex
```

## Demos

The demos need the 8 seed-0 models `runs/{vision,rule}_T8_f{0,1,2,3}_s0/model.pt`. The grid saves them; a single
run saves its model with `--save_model`.

**Pre-flight check.** Runs the live demo off-screen in every kitchen and mode (about 30 s) and prints READY:

```bash
python demo/check_demo.py
```

**Live demo — the working system.** The trained model runs in real time on the rendered game: every
2 game steps it takes the last 8 frames plus the recipe list and forecasts each chef's next subgoal.
Live predictions match the offline evaluation to within 2·10⁻⁵, so the window shows exactly what the
evaluated model does. About 30–60 ms per step on an M3, well inside the 150 ms game step.

Watch a real recorded human game (a test pair, never used for training), with what the chef actually
did next highlighted:

```bash
python demo/live.py --watch --kitchen counter_circuit
```

Same, with models that trained on other people playing this kitchen (shows the generalisation gap):

```bash
python demo/live.py --watch --seen --kitchen counter_circuit
```

Play it yourselves — two people, blue chef W A S D + Space, green chef arrow keys + Enter (add `--seen` for the
seen-kitchen models):

```bash
python demo/live.py --kitchen counter_circuit
```

Controls: Space pause · Right arrow step (while paused) · N next game · 1/2/4 speed · R restart · Esc quit.
`--kitchen` takes any of the 8 kitchen names in the fold table.

Across one recorded game per kitchen, the models name the next subgoal about one second before it happens
in 35–36% of cases in unseen kitchens and 47–48% in seen kitchens (8 classes).

**Demo video.** Records the watch mode with the model running headless, first with the unseen-kitchen models,
then with the seen-kitchen models (needs `ffmpeg`; writes `demo/backup_demo_counter_circuit.mp4`, 2:22):

```bash
python demo/record_video.py --kitchen counter_circuit
```

**Replay viewer.** A self-contained web page with precomputed predictions for one recorded game per kitchen and
a seen/unseen toggle (writes `demo/index.html`; open it in any browser):

```bash
python demo/build_demo.py
```

## Slide deck (optional)

Collects the numbers and pictures, then builds `slides/Partner_Anticipation_Presentation.pptx` (needs Node.js):

```bash
python slides/make_assets.py
```

```bash
cd slides && npm install && node build.js
```

## Layout

```
pa/            library: data (load, events, rules, render, build, splits, dataset), models, train, evaluate, baselines, infer
scripts/       convert_human_data.py, run_grid.py, report.py, diagnostics.py, error_analysis.py, state_head.py
tests/         pytest suite (events, rules, rendering, splits, dataset windows, model, metrics)
demo/          live pygame demo, pre-flight check, video recorder, replay viewer builder + template
slides/        slide deck builder (make_assets.py, build.js)
paper/         research paper: text, figure and table scripts, PDF
poster/        A1 poster builder
docs/          proposal, implementation plan, methods and deviations from the proposal
results/       RESULTS.md, all_runs.csv, summary.json, diagnostics.json, error_analysis.json, state_head.json, figures/
data/, runs/   created by the steps above (not in the repository)
```
