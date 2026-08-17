# Phase 3 Findings: A Controlled Test of the Training-Dynamics Effect

Generated 2026-08-16. All numbers below are read directly from `outputs/phase3_regression_coefficients.csv` and `outputs/phase3_marginal_effects_by_model_size.csv`, produced by `phase3_regression.py` -- none are hand-typed.

## Pre-registered design

Decided before fitting (see `phase3_regression.py`'s module docstring, written before the regression was run): a logistic regression on Phase 2's full long-format dataset (5 models x 6 checkpoints x 1100 sequences), predicting `exact_match` from:

```
exact_match ~ log10(duplicate_count+1) + predictability_score
              + log10(checkpoint_step+1) * log10(model_size)
```

with cluster-robust standard errors clustered on `row_index` (the training sequence), since each sequence contributes up to 30 correlated observations (5 models x 6 checkpoints) and treating them as independent would understate real uncertainty. The `checkpoint_step x model_size` interaction is the actual test of Phase 2's hypothesis -- whether the training-dynamics effect on memorization differs by model size -- now controlled for duplication count and a predictability baseline, rather than the raw non-decreasing-step count Phase 2 reported descriptively.

**Predictability baseline:** zlib compression ratio of each sequence's true 32-token continuation (a standard proxy for surface redundancy independent of training, used the same way in prior memorization-measurement work). This is a real, disclosed limitation, not a hidden one: compression ratio captures literal/surface redundancy, not full semantic predictability the way a second trained language model's perplexity would -- a common but non-repetitive idiom could score as "unpredictable" by this measure even though a language model would find it easy to guess.

## Sample size

**n = 33,000 observations, 1,100 clusters (unique training sequences).** Real numbers from the fitted model, not assumed.

## Regression results

| Term | Coefficient | Cluster-robust SE | z | p-value | 95% CI |
|---|---:|---:|---:|---:|---|
| Intercept | -0.937 | 1.288 | -0.73 | 4.67e-01 | [-3.461, 1.588] |
| log_duplicate_count | 1.659 | 0.083 | 20.04 | < 1e-16 | [1.497, 1.821] |
| predictability_score | -1.872 | 0.382 | -4.90 | 9.54e-07 | [-2.620, -1.123] |
| log_checkpoint_step | -3.775 | 0.302 | -12.50 | < 1e-16 | [-4.366, -3.183] |
| log_model_size | -1.178 | 0.137 | -8.57 | < 1e-16 | [-1.448, -0.909] |
| log_checkpoint_step:log_model_size | 0.592 | 0.036 | 16.40 | < 1e-16 | [0.521, 0.662] |

Duplication count (`log_duplicate_count`) and the predictability baseline are both significant with the expected signs: higher duplication is associated with significantly higher memorization log-odds even after controlling for predictability and training progress (confirming Phase 1's finding under proper statistical control, not just a raw group comparison); more-compressible/generic continuations (lower `predictability_score`) are associated with significantly higher memorization log-odds, confirming the predictability control captures real, independent signal worth controlling for.

**Important interpretation note on `log_checkpoint_step` and the interaction term:** because this model includes an interaction, the raw `log_checkpoint_step` coefficient above is only the effect of training progress *at log10(model_size)=0* -- not a real model size in this data (the smallest model, 70m, has log10(model_size)=7.85). Reading that raw negative coefficient on its own as "more training reduces memorization" would be a mis-specified, incorrect interpretation. The interaction term itself (`log_checkpoint_step:log_model_size`, p < 1e-16) is significant and positive, meaning the training-progress effect genuinely does differ by model size -- but its real magnitude at each actual model size has to be computed as a combined (marginal) effect, below.

## Marginal effect of training progress, by real model size

Computed via the delta method from the fitted cluster-robust covariance matrix (not just read off the raw coefficients) -- this is the actual, correctly-specified answer to "does the checkpoint/training-dynamics effect on memorization differ by model size."

| Model | Marginal effect (log-odds per log10 training step) | SE | z | p-value | 95% CI |
|---|---:|---:|---:|---:|---|
| 70m | 0.867 | 0.047 | 18.61 | < 1e-16 | [0.775, 0.958] |
| 160m | 1.079 | 0.044 | 24.59 | < 1e-16 | [0.993, 1.165] |
| 410m | 1.321 | 0.045 | 29.12 | < 1e-16 | [1.232, 1.410] |
| 1b | 1.550 | 0.051 | 30.49 | < 1e-16 | [1.450, 1.650] |
| 1.4b | 1.636 | 0.054 | 30.47 | < 1e-16 | [1.531, 1.742] |

**The effect of training progress on memorization log-odds is positive and statistically significant at every model size tested, and the magnitude of that effect increases with model size** (70m: 0.87 -> 1.4b: 1.64, roughly 1.9x larger). This is the controlled, statistically-supported version of Phase 2's descriptive observation, and directly answers the Phase 2 research question with a real inferential test: yes, training-dynamics effects on memorization do differ by model size, in the direction of larger models being more sensitive to additional training with respect to memorization risk, after controlling for duplication count and generic predictability.

## What this can and cannot support

**Can support:** a statistically significant, controlled finding (n = 33,000, 1,100 clusters, cluster-robust inference) that training progress is positively associated with memorization probability at every Pythia model size tested (70m-1.4b), with that association growing stronger for larger models, independent of duplication count and a simple predictability baseline. This is the one place in the project where the word "significant" is used, because it is the one place with a real pre-registered inferential test behind it.

**Cannot support:** any causal claim (this is observational, cross-sectional-in-training-step data, not a randomized intervention); any claim about model sizes not tested (6.9B/12B, or any closed/frontier model); any claim about a random cross-section of training data (the sample remains enriched for high-duplication sequences, per Phase 2's design); any claim that this predictability control fully captures "genuine memorization vs. generic predictability" (it's a simple, disclosed proxy -- a real semantic-predictability baseline, e.g. perplexity under a model not trained on Pile, would be a stronger control and is a natural next step, not done here); and no legal or copyright conclusion of any kind.

See `outputs/phase3_regression_summary.txt` for the full statsmodels regression output, `outputs/phase3_regression_coefficients.csv` and `outputs/phase3_marginal_effects_by_model_size.csv` for the tables above, and `outputs/phase3_predictability_baseline.csv` for the per-sequence predictability scores.