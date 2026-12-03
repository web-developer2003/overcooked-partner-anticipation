# Method, protocol and deviations from the proposal

This file records what was built and every place where the implementation differs from the proposal
(v0.2, 2 Nov 2026), with the reason. Numbers quoted here were measured on the 2020 human–human data.

## Data

- **Source.** Overcooked-AI 2020 human–human trials (cleaned train + test files), 287 games, 113,347
  steps, 8 kitchens, 86 players in 43 fixed pairs. Every kitchen has one fixed recipe set (7 distinct
  sets; the two "marshmallow" kitchens share one).
- **Safe loading.** The data ships as pandas pickles. They are converted once to Parquet through an
  unpickler that only accepts the 9 pandas/numpy classes a DataFrame needs (`scripts/convert_human_data.py`).
- **Frames.** Every 2nd state is rendered with the built-in `StateVisualizer` at its native 15 px tile size
  (no HUD, cooking timers on), padded with the counter colour to 75×195 px (5×13 tiles, the largest
  kitchen). 56,726 frames, 2.5 GB uint8 memmap.

## Labels (C3)

- **Events.** A subgoal event is recorded when a chef's INTERACT at step t changes the world between
  state t and t+1 (verified: the action in row t produces the change t→t+1; all 12,699 held-object
  changes in the data are explained by a detected event).
- **Classes (8).** fetch onion, fetch tomato, fetch dish, add to pot, start cooking, pick up soup, serve,
  place on counter. Picking an item up from a counter counts as fetching it.
- **Label of frame t for chef p** = the first event of p whose interact happens at step ≥ t; lead time =
  that step − t. Frames with no later event are not scored (8% of chef-frames).
- **Class balance** (events): add to pot 26%, fetch tomato 16%, fetch onion 13%, fetch dish 12%,
  start cooking 10%, pick up soup 9%, serve 9%, place on counter 4%.

## Splits and folds (C3)

- **Pair-disjoint split** (the independent unit is the pair and its games): 28 train pairs, 4 validation
  pairs, 11 test pairs, drawn with a fixed seed so that every kitchen has ≥ 6 test and ≥ 2 validation games.
  The official split was not used because 32 of its 34 test pairs also appear in its training split.
- **Leave-two-kitchens-out folds:** {asymmetric_advantages_tomato, marshmallow_experiment_coordination},
  {counter_circuit, marshmallow_experiment}, {cramped_corridor, inverse_marshmallow_experiment},
  {soup_coordination, you_shall_not_pass}. Each fold trains on ~148 games (~29k frames) of the other six
  kitchens; *seen* test = test pairs on the six training kitchens (~48 games), *unseen* test = test pairs on
  the two held-out kitchens (14–18 games). Pooled over folds every test game is unseen exactly once.
- **Validation** (early stopping on NLL) uses validation pairs on the training kitchens only. Validation pairs
  on the held-out kitchens ("val_unseen") were used once, for the design check below, never the test pairs.

## Model

```
frames t−7..t (uint8 75×195) → ResNet-18 up to layer3 (ImageNet weights; conv1+layer1 frozen)
  → 1×1 conv (32) → flatten 32×5×13 → Linear 256 → GRU(256) over the 8-frame window
  → [FiLM: γ, β from the recipe-set encoder]  (film, rule)
  → MLP → logits for both chefs × 8 subgoals
GRU state (before FiLM) → state head: each chef's held object (5) and each pot's state (13)
```

- **C1 recipe-set encoder.** Each ordered recipe is described by [#onion/3, #tomato/3, is bonus, value];
  a shared MLP φ, a mean over the ordered recipes and an MLP ρ give FiLM's γ (initialised to 1) and β.
- **C2 rule-consistency loss.** The state head's predicted distributions are combined with the true recipe
  rules by a fixed function into a soft feasibility vector F over the 8 subgoals; loss = −log Σₖ pₖ Fₖ.
  Held-object constraints are exact (0 violations in the data). Rule constraints (is the ingredient still
  useful for a pot under these recipes; is a pot's content part of an ordered recipe) are relaxed for pot
  changes that can happen before the chef acts and are soft (weight 0.05 when violated). Measured violation
  of the relaxed rules on real labels: add to pot 1.2%, fetch onion 1.8%, fetch tomato 1.3%, start cooking 3.3%.
- **Losses.** CE on both chefs' labels + 0.5 × (state-head CE) + 0.5 × consistency (C2 variants).

## Variants

| Variant | Rules as input (FiLM) | Consistency loss | State head |
|---|---|---|---|
| vision | – | – | ✓ |
| film (C1) | ✓ | – | ✓ |
| cons (C2) | – | ✓ | ✓ |
| rule (C1+C2) | ✓ | ✓ | ✓ |

Test-time analyses without retraining: **shuffled rules** (each kitchen gets another kitchen's recipe set,
a derangement over the 7 rule sets) and **test-time masking** (multiply by F from the predicted state and the
true rules; C2 variants only).

## Training

AdamW (head 1e-3, backbone 3e-4, wd 1e-4), cosine schedule with 5% warm-up, 6 epochs, batch 4 chunks of
40 positions (+7 history frames), fp16 autocast on Apple MPS, gradient clipping 1.0, best epoch by
validation NLL. ~14 min per run on an Apple M3.

## Deviations from the proposal (and why)

1. **8 classes instead of 7:** "start cooking" is a separate interaction in the 2020 game dynamics.
2. **Both chefs predicted from one frame stream** (two heads). "Partner" = either chef; results pool both.
   Halves rendering and storage and doubles labelled samples.
3. **Every 2nd step** (~3.3 frames/s), so T = 8 frames covers ~2.4 s.
4. **State head in every variant.** The proposal puts the auxiliary state head only in the rule model.
   Training it everywhere means the rule/no-rule comparison differs only in the rules, not in extra
   supervision; C2 is then exactly the rule-consistency term.
5. **ResNet-18 truncated after layer3, conv1+layer1 frozen.** On a 75×195 frame layer3 gives one cell per
   kitchen tile (5×13); freezing the stem made training 1.7× faster on the M3.
6. **Design check (fold 0, 3 epochs, vision variant, judged on val_unseen):** flatten without augmentation
   (val 50.8%, val_unseen 32.1%) beat flatten + random flip/shift (38.0% / 29.9%) and translation-invariant
   pooling + flip/shift (36.4% / 28.6%). The grid uses flatten without augmentation for all variants.
7. **Ablations use one seed** (4 folds each); the main comparison uses 3 seeds × 4 folds, as proposed.
   In total: 12 vision-only + 12 rule-conditioned + 4 each of FiLM-only, consistency-only and T = 1 = 36 runs.
8. **Not done:** the cross-year 2019 → 2020 stress test (2019 data is onion-only with older dynamics).

## Outcome against the proposal's decision criterion

The proposal counted it as evidence **against** the hypothesis if rule conditioning did not beat the
vision-only model in unseen kitchens, or if shuffling the rules did not hurt. Both happened:

- **Unseen kitchens:** −0.5 points [95% CI −1.3, +0.3].
- **Shuffled rules:** −0.0 points, on both seen and unseen kitchens.
- **Seen kitchens:** a small gain, +1.9 points [+1.4, +2.4]. It is explained by the consistency loss
  (+2.2 points alone), which supervises with rules derived from the state, not by FiLM (+0.0 points alone).

The diagnostics give the reason: kitchen identity is decodable from the visual history (93–98%), so in
training the recipe list is redundant with the pixels and the model learns to ignore it. Every kitchen in
the 2020 data comes with exactly one recipe set. A real test of the rule pathway needs training kitchens
that share a layout but differ in recipes, so that the rules carry information the image does not.
