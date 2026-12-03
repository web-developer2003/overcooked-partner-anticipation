# Results

Runs found: {'cons': 4, 'cons_mask': 4, 'film': 4, 'film_shuf': 4, 'frequency': 4, 'markov': 4, 'rule': 12, 'rule_T1': 4, 'rule_T1_mask': 4, 'rule_T1_shuf': 4, 'rule_mask': 12, 'rule_shuf': 12, 'symbolic': 12, 'vision': 12}

## Main comparison (mean ± std over folds × seeds)

| Model | Split | Runs | Accuracy | Macro-F1 | NLL | ECE |
|---|---|---|---|---|---|---|
| Frequency prior | seen | 4 | 0.197 ± 0.007 | 0.041 ± 0.001 | 1.994 ± 0.010 | 0.006 ± 0.006 |
| Frequency prior | unseen | 4 | 0.197 ± 0.021 | 0.041 ± 0.004 | 1.999 ± 0.033 | 0.026 ± 0.016 |
| Markov prior | seen | 4 | 0.602 ± 0.014 | 0.482 ± 0.015 | 0.835 ± 0.031 | 0.048 ± 0.011 |
| Markov prior | unseen | 4 | 0.602 ± 0.045 | 0.480 ± 0.038 | 0.863 ± 0.099 | 0.097 ± 0.041 |
| Symbolic BC (privileged) | seen | 12 | 0.756 ± 0.009 | 0.737 ± 0.011 | 0.676 ± 0.028 | 0.076 ± 0.013 |
| Symbolic BC (privileged) | unseen | 12 | 0.596 ± 0.025 | 0.594 ± 0.028 | 1.179 ± 0.102 | 0.188 ± 0.030 |
| Vision-only CNN-GRU | seen | 12 | 0.661 ± 0.018 | 0.610 ± 0.020 | 0.946 ± 0.070 | 0.040 ± 0.011 |
| Vision-only CNN-GRU | unseen | 12 | 0.352 ± 0.065 | 0.326 ± 0.059 | 2.256 ± 0.446 | 0.244 ± 0.078 |
| Rule-conditioned (C1+C2) | seen | 12 | 0.680 ± 0.015 | 0.636 ± 0.012 | 0.911 ± 0.063 | 0.070 ± 0.010 |
| Rule-conditioned (C1+C2) | unseen | 12 | 0.347 ± 0.068 | 0.330 ± 0.062 | 2.579 ± 0.736 | 0.315 ± 0.080 |

## Seen vs unseen gap (per fold and seed)

| Model | Seen acc | Unseen acc | Gap (seen − unseen) |
|---|---|---|---|
| Frequency prior | 0.197 ± 0.007 | 0.197 ± 0.021 | -0.000 ± 0.028 |
| Markov prior | 0.602 ± 0.014 | 0.602 ± 0.045 | 0.000 ± 0.051 |
| Symbolic BC (privileged) | 0.756 ± 0.009 | 0.596 ± 0.025 | 0.159 ± 0.023 |
| Vision-only CNN-GRU | 0.661 ± 0.018 | 0.352 ± 0.065 | 0.309 ± 0.072 |
| Rule-conditioned (C1+C2) | 0.680 ± 0.015 | 0.347 ± 0.068 | 0.333 ± 0.075 |

## Ablations (seed 0 only, mean ± std over the 4 folds)

| Model | Split | Runs | Accuracy | Macro-F1 | NLL | ECE |
|---|---|---|---|---|---|---|
| Vision-only CNN-GRU | seen | 4 | 0.655 ± 0.018 | 0.603 ± 0.020 | 0.967 ± 0.079 | 0.032 ± 0.004 |
| Vision-only CNN-GRU | unseen | 4 | 0.342 ± 0.075 | 0.319 ± 0.065 | 2.291 ± 0.497 | 0.238 ± 0.097 |
| FiLM only (C1) | seen | 4 | 0.655 ± 0.024 | 0.606 ± 0.027 | 0.986 ± 0.083 | 0.071 ± 0.008 |
| FiLM only (C1) | unseen | 4 | 0.340 ± 0.065 | 0.313 ± 0.053 | 2.631 ± 0.624 | 0.290 ± 0.084 |
| Consistency loss only (C2) | seen | 4 | 0.677 ± 0.017 | 0.626 ± 0.018 | 0.882 ± 0.068 | 0.051 ± 0.008 |
| Consistency loss only (C2) | unseen | 4 | 0.353 ± 0.076 | 0.329 ± 0.063 | 2.365 ± 0.487 | 0.279 ± 0.080 |
| Rule-conditioned (C1+C2) | seen | 4 | 0.679 ± 0.021 | 0.636 ± 0.017 | 0.910 ± 0.087 | 0.068 ± 0.012 |
| Rule-conditioned (C1+C2) | unseen | 4 | 0.343 ± 0.071 | 0.322 ± 0.063 | 2.608 ± 0.685 | 0.304 ± 0.079 |
| Rule-conditioned, T=1 | seen | 4 | 0.658 ± 0.012 | 0.599 ± 0.011 | 0.927 ± 0.053 | 0.068 ± 0.010 |
| Rule-conditioned, T=1 | unseen | 4 | 0.348 ± 0.067 | 0.310 ± 0.057 | 2.610 ± 0.767 | 0.315 ± 0.102 |
| Rule-cond., shuffled rules | seen | 4 | 0.679 ± 0.021 | 0.635 ± 0.017 | 0.911 ± 0.089 | 0.069 ± 0.013 |
| Rule-cond., shuffled rules | unseen | 4 | 0.343 ± 0.071 | 0.322 ± 0.062 | 2.614 ± 0.700 | 0.303 ± 0.081 |
| FiLM only, shuffled rules | seen | 4 | 0.655 ± 0.024 | 0.607 ± 0.027 | 0.987 ± 0.085 | 0.070 ± 0.009 |
| FiLM only, shuffled rules | unseen | 4 | 0.340 ± 0.065 | 0.312 ± 0.052 | 2.640 ± 0.643 | 0.289 ± 0.086 |
| Rule-cond. + test-time mask | seen | 4 | 0.680 ± 0.021 | 0.639 ± 0.019 | 0.977 ± 0.109 | 0.083 ± 0.015 |
| Rule-cond. + test-time mask | unseen | 4 | 0.337 ± 0.071 | 0.318 ± 0.060 | 3.302 ± 0.950 | 0.333 ± 0.074 |
| Consistency only + test-time mask | seen | 4 | 0.677 ± 0.017 | 0.629 ± 0.018 | 0.939 ± 0.084 | 0.072 ± 0.012 |
| Consistency only + test-time mask | unseen | 4 | 0.347 ± 0.074 | 0.328 ± 0.061 | 3.074 ± 0.660 | 0.315 ± 0.078 |

## Paired bootstrap tests over test games (pooled over folds)

- **rule_vs_vision_seen**: Δacc +0.0187 [95% CI +0.0139, +0.0236], P(Δ≤0)=0.000; ΔNLL -0.0356 [-0.0536, -0.0145] (63 games)
- **rule_vs_shuffled_seen**: Δacc -0.0003 [95% CI -0.0009, +0.0003], P(Δ≤0)=0.820; ΔNLL -0.0016 [-0.0110, +0.0058] (63 games)
- **film_vs_vision_seen**: Δacc -0.0001 [95% CI -0.0057, +0.0053], P(Δ≤0)=0.516; ΔNLL +0.0197 [-0.0015, +0.0461] (63 games)
- **cons_vs_vision_seen**: Δacc +0.0217 [95% CI +0.0154, +0.0276], P(Δ≤0)=0.000; ΔNLL -0.0852 [-0.1001, -0.0693] (63 games)
- **rule_T8_vs_T1_seen**: Δacc +0.0210 [95% CI +0.0132, +0.0284], P(Δ≤0)=0.000; ΔNLL -0.0161 [-0.0393, +0.0087] (63 games)
- **rule_vs_symbolic_seen**: Δacc -0.0764 [95% CI -0.1060, -0.0513], P(Δ≤0)=1.000; ΔNLL +0.2363 [+0.1416, +0.3525] (63 games)
- **rule_vs_vision_unseen**: Δacc -0.0050 [95% CI -0.0127, +0.0032], P(Δ≤0)=0.879; ΔNLL +0.3342 [+0.2319, +0.4348] (63 games)
- **rule_vs_shuffled_unseen**: Δacc -0.0006 [95% CI -0.0018, +0.0005], P(Δ≤0)=0.861; ΔNLL +0.0080 [-0.0134, +0.0293] (63 games)
- **film_vs_vision_unseen**: Δacc -0.0013 [95% CI -0.0152, +0.0127], P(Δ≤0)=0.568; ΔNLL +0.3464 [+0.2580, +0.4342] (63 games)
- **cons_vs_vision_unseen**: Δacc +0.0112 [95% CI -0.0001, +0.0224], P(Δ≤0)=0.029; ΔNLL +0.0746 [+0.0180, +0.1316] (63 games)
- **rule_T8_vs_T1_unseen**: Δacc -0.0052 [95% CI -0.0227, +0.0127], P(Δ≤0)=0.718; ΔNLL -0.0055 [-0.1095, +0.0943] (63 games)
- **rule_vs_symbolic_unseen**: Δacc -0.2526 [95% CI -0.2849, -0.2189], P(Δ≤0)=1.000; ΔNLL +1.4312 [+1.1448, +1.7178] (63 games)
- **Rule gain larger on unseen than seen?** (Δunseen − Δseen) = -0.0237 [95% CI -0.0336, -0.0134], P(≤0)=1.000

## Why the rules are not used (scripts/diagnostics.py, seed-0 models)

| Fold | Kitchen probe acc. (chance) | Rule swap: mean TV, seen / unseen | FiLM common part / between-set spread |
|---|---|---|---|
| 0 | 0.968 (0.250) | 0.0054 / 0.0121 | 10.45 / 0.76 |
| 1 | 0.928 (0.280) | 0.0078 / 0.0093 | 9.58 / 0.62 |
| 2 | 0.968 (0.293) | 0.0076 / 0.0128 | 11.08 / 1.11 |
| 3 | 0.978 (0.174) | 0.0078 / 0.0029 | 11.28 / 0.83 |

## Figures

![calibration_unseen](figures/calibration_unseen.png)
![confusion_unseen](figures/confusion_unseen.png)
![lead_time](figures/lead_time.png)
![main_accuracy](figures/main_accuracy.png)
![per_kitchen_unseen](figures/per_kitchen_unseen.png)
