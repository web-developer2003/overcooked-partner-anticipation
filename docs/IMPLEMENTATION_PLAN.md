# Rule-conditioned Partner Anticipation — Implementation Plan

**Goal:** A working, reproducible implementation of the proposal
(`docs/CV_Proposal_Overcooked_Partner_Anticipation.pdf`): render Overcooked-AI human–human games,
label each chef's next subgoal, train a vision-only CNN–GRU and a rule-conditioned CNN–GRU
(FiLM + rule-consistency loss), evaluate them under leave-layout-out, and present the result in a demo.

**Architecture:** Raw human data (Parquet) → `pa.data.build` renders every 2nd timestep with the
built-in `StateVisualizer` into one uint8 memmap and writes a per-frame index (labels, lead times,
auxiliary state labels, symbolic features). `pa.train` trains one model variant on one fold and seed and
writes predictions; `pa.evaluate` turns predictions into metrics; `scripts/report.py` aggregates
everything into tables and figures; `demo/` builds a self-contained HTML player.

**Tech stack:** Python 3.10 (uv venv), PyTorch 2.x on Apple MPS, torchvision ResNet-18 (ImageNet),
overcooked_ai 2.0 (simulator + renderer), pandas/pyarrow, scikit-learn, matplotlib, pytest.

**Spec:** `docs/CV_Proposal_Overcooked_Partner_Anticipation.pdf` (v0.2, 2 Nov 2026).

## Facts verified on 19 Nov 2026 (drive the decisions below)

- 2020 data: 8 kitchens, 287 games, 113,347 steps, ~395 steps/game (~6.6 steps/s), 86 players in
  43 fixed pairs. The official train/test split shares 32 of 34 test pairs with training → we build our
  own pair-disjoint split.
- Each kitchen has one fixed recipe set (`all_orders`, `bonus_orders`); it never changes within a game.
  Recipe values and cook times are identical across kitchens. 7 distinct rule sets (the two marshmallow
  kitchens share one).
- Kitchens are 5×9 to 5×13 tiles (one is 4×13). Native sprite size is 15 px → frames padded to
  75×195 px. Rendering costs ~0.3 ms/frame.
- 2020 games use the new dynamics: cooking starts only when a chef interacts with a filled pot.
- The pickles were loaded through a whitelisted unpickler and converted once to `data/raw/*.parquet`.

## Decisions (and deviations from the proposal, to be stated in the report)

1. **Subgoal classes (8):** `fetch_onion, fetch_tomato, fetch_dish, add_to_pot, start_cooking,
   pick_up_soup, serve, place_on_counter`. `start_cooking` is added because 2020 dynamics need it.
   Picking an item up from a counter maps to the fetch class of that item.
2. **Both chefs are predicted from one render** (two heads: blue chef, green chef). "Partner" = either
   chef; results are pooled over both. This halves rendering/storage and doubles labelled samples.
3. **Temporal stride 2** (~3.3 Hz). History T=8 frames ≈ 2.4 s. Labels still use full-rate events.
4. **Label:** for frame t and chef p, the first subgoal event of p whose interact action happens at
   step ≥ t. Lead time = that step − t. Frames with no future event are dropped.
5. **Rule encoding:** the 9 possible recipes (o, t, oo, ot, tt, ooo, oot, ott, ttt), each described by
   [#onion/3, #tomato/3, in_orders, in_bonus, value/max]; a DeepSets encoder (shared φ, mean, ρ) gives
   the recipe-set embedding that produces FiLM γ, β on the GRU output.
6. **Consistency loss (C2):** an auxiliary head predicts visible state from pixels (each chef's held
   object; each pot's state among 13 classes). Fixed logic combines predicted state with the rules into
   a soft feasibility vector F over subgoals; loss = −log Σₖ pₖFₖ. Train-only, as in the proposal.
   (Extra analysis: optional test-time masking with F.)
7. **Folds:** 4 leave-two-kitchens-out folds over the 8 kitchens; seen-test = test pairs on the 6
   training kitchens, unseen-test = test pairs on the 2 held-out kitchens. Validation pairs early-stop.

## Global constraints (from the spec)

- Test-time inputs: past frames and rules only. Labels and simulator state are train-only.
- The independent unit is the game and the pair: pair-disjoint train/val/test; unseen tests hold out whole kitchens.
- Backbone: ResNet-18 with ImageNet weights, unchanged between variants; temporal model: GRU.
- Baselines: (a) frequency / Markov prior, (b) symbolic BC on simulator features (privileged), (c) vision-only.
- Ablations: −FiLM, −consistency loss, shuffled rules, T=1 vs T=8.
- Metrics: top-1 accuracy and macro-F1 (main), NLL, ECE, lead-time curves, confusion matrices.
- 3 seeds per model; mean ± std over seeds and folds; bootstrap CIs over test games.

## Review focus (failure modes no single task's happy path exercises)

1. **Future leakage:** the window for frame t must contain no frame later than t. → test in Task 5.
2. **Short or truncated games** (100–398 steps; final steps with no future event) → dropped, not mislabeled. → test in Task 1.
3. **Narrow kitchens** (9 or 11 tiles wide) are padded, never stretched. → test in Task 3.
4. **Pair leakage** across train/val/test. → test in Task 4.
5. **Shuffled rules** must be a derangement (no kitchen keeps its own rules). → test in Task 2.

---

## Task 1 — Package, loading, subgoal events and labels
**Files:** `pa/__init__.py`, `pa/data/load.py`, `pa/data/events.py`, `tests/test_events.py`
**Produces:** `load_games(year) -> list[Game]` (Game: trial_id, layout_name, grid, pair, states (dicts),
actions); `SUBGOALS: list[str]`; `extract_events(states, actions) -> list[(step, player, subgoal_id)]`;
`next_subgoal_labels(events, n_steps, player) -> (label[n], lead[n])` with −1 where none.
- Tests: synthetic transitions for each of the 8 classes (dispenser vs counter pickup, pot vs counter
  drop, dish→soup at pot, soup→serve, start cooking); a game whose last event is before the end gets −1
  labels for the trailing frames.
- Check on real data: class counts per kitchen; eyeball 50 events (spec's pilot check).

## Task 2 — Rules and feasibility
**Files:** `pa/data/rules.py`, `tests/test_rules.py`
**Produces:** `RECIPES` (9), `rule_features(all_orders, bonus) -> np.ndarray[9,5]`;
`pot_state_class(soup_obj|None) -> int` (13 classes); `feasibility(held_probs[5], pot_probs[P,13], rules) -> F[8]`
(numpy + torch versions); `derangement(keys, seed) -> dict`.
- Tests: F for held=soup is {serve, place_on_counter}; with pot "oo" under {ooo} add_to_pot(onion)
  feasible but add_to_pot(tomato) not; derangement has no fixed point; GT violation rate reported.

## Task 3 — Rendering and dataset cache
**Files:** `pa/data/render.py`, `pa/data/build.py`, `tests/test_render.py`
**Produces:** `render_frame(state, grid) -> uint8[75,195,3]` (pad right/bottom with counter colour);
`data/cache/frames.u8` memmap + `data/cache/index.parquet` (frame_idx, trial_id, layout, pair, step,
label_0/1, lead_0/1, held_0/1, pot_0/1, rule_id, prev_subgoal_0/1) + `data/cache/symbolic.npy`.
- Tests: 9-wide kitchen keeps 135 px of content + padding; stride-2 steps; dtype/shape.

## Task 4 — Splits and folds
**Files:** `pa/data/splits.py`, `tests/test_splits.py`
**Produces:** `pair_split(pairs, seed=0) -> {pair: 'train'|'val'|'test'}` (≈65/10/25, stratified so every
kitchen has test games); `FOLDS: list[list[str]]` (4×2 kitchens); `fold_masks(index, fold) -> dict of bool arrays`
(train, val, test_seen, test_unseen; fold=-1 → all kitchens seen).
- Tests: pairs disjoint; each kitchen held out exactly once; no held-out kitchen in train.

## Task 5 — Torch dataset
**Files:** `pa/data/dataset.py`, `tests/test_dataset.py`
**Produces:** `ChunkDataset(index, frames, rows, T, L)` → dict(frames uint8[L+T-1,...], labels[L,2],
rule_feats[9,5], aux targets, valid mask); window for position t = frames t−T+1..t, left-padded by
repeating the first frame of the game.
- Tests: no frame index > t in any window; game boundaries never crossed.

## Task 6 — Models and losses
**Files:** `pa/models/net.py`, `tests/test_model.py`
**Produces:** `AnticipationNet(variant∈{vision, rule, film, cons}, T)`; forward(frames, rules) →
logits[B,L,2,8], aux{held[B,L,2,5], pot[B,L,2,13]}; `losses(...)`.
ResNet-18 (ImageNet) → 1×1 conv 512→64 → flatten (64×3×7) → Linear 256 → GRU(256) over T →
FiLM(rule emb) [rule/film] → MLP → 2×8 logits. Aux head on GRU output [rule/cons].
- Tests: shapes; vision variant ignores rules (identical output under rule permutation); film variant does not.

## Task 7 — Training and evaluation
**Files:** `pa/train.py`, `pa/evaluate.py`, `tests/test_metrics.py`
**Produces:** CLI `python -m pa.train --fold F --variant V --seed S --T 8` → `runs/<name>/preds_*.npz`
(probs, labels, lead, game, layout per test row; also shuffled-rules and masked predictions);
`metrics(preds) -> dict` (acc, macro-F1, NLL, ECE, per-lead accuracy, bootstrap CI over games).
- Tests: metrics on hand-made predictions (perfect, uniform, one missing class).

## Task 8 — Baselines
**Files:** `pa/baselines.py`
**Produces:** frequency prior (train class frequencies), Markov prior P(next | previous subgoal of the
same chef), symbolic BC (MLP on `featurize_state` features of the chef; privileged) — all written in the
same preds format.

## Task 9 — Pilot
Train vision-only on fold 0 for a few epochs; compare with the frequency prior (spec's early check);
tune lr/epochs/batch to keep a run ≤ ~10 min on the M3.

## Task 10 — Experiment grid and report
**Files:** `scripts/run_grid.py`, `scripts/report.py`, `results/`
Grid: {vision, rule} × 4 folds × 3 seeds; ablations {film, cons, rule T=1} × 4 folds × 1 seed; shuffled
rules at test time on every rule run; baselines on all folds. Report: main table (seen/unseen, mean ± std,
bootstrap CIs), seen–unseen gap, ablation table, lead-time curves, calibration, confusion matrices,
failure cases, support/refutation verdict per the spec's criterion.

## Task 11 — Demo
**Files:** `demo/build_demo.py`, `demo/index.html` (generated, self-contained)
A replay player for test games on unseen kitchens: frames with each chef's predicted subgoal distribution
(vision-only vs rule-conditioned) and the true upcoming subgoal; play/pause/scrub; plus an annotated GIF
for slides.

## Task 12 — README and write-up
`README.md` (setup, reproduce commands, results table, demo), `results/RESULTS.md`.
