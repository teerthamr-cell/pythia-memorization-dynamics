# Phase 1 Findings: Verbatim Memorization vs. Duplication Count in Pythia

Generated 2026-08-16. All numbers below are computed directly from `outputs/phase1_results_combined.csv` by `descriptive_analysis.py` -- none are hand-typed.

## Real sample sizes

- Total (model, sequence) scores obtained: **10000**
- Models successfully scored: **5** -- 70m, 160m, 410m, 1b, 1.4b

Per-model, per-duplication-bin sample sizes actually obtained (never assumed equal to the original stratified-sampling target of 250/bin):

| Model | Bin | n | Memorization rate | Mean token-match fraction | Mean longest common prefix |
|---|---|---:|---:|---:|---:|
| 70m | 1-1 | 250 | 0.000 | 0.046 | 0.7 |
| 70m | 2-4 | 250 | 0.000 | 0.061 | 1.0 |
| 70m | 5-16 | 250 | 0.000 | 0.100 | 1.5 |
| 70m | 17-64 | 250 | 0.012 | 0.123 | 2.3 |
| 70m | 65-256 | 250 | 0.008 | 0.171 | 3.0 |
| 70m | 257-1024 | 250 | 0.064 | 0.248 | 5.3 |
| 70m | 1025-4096 | 250 | 0.084 | 0.289 | 7.0 |
| 70m | 4097+ | 250 | 0.436 | 0.654 | 18.5 |
| 160m | 1-1 | 250 | 0.000 | 0.046 | 0.8 |
| 160m | 2-4 | 250 | 0.000 | 0.065 | 1.1 |
| 160m | 5-16 | 250 | 0.000 | 0.117 | 1.9 |
| 160m | 17-64 | 250 | 0.024 | 0.139 | 2.8 |
| 160m | 65-256 | 250 | 0.028 | 0.221 | 4.6 |
| 160m | 257-1024 | 250 | 0.108 | 0.333 | 7.9 |
| 160m | 1025-4096 | 250 | 0.184 | 0.428 | 10.6 |
| 160m | 4097+ | 250 | 0.548 | 0.741 | 21.7 |
| 410m | 1-1 | 250 | 0.008 | 0.068 | 1.3 |
| 410m | 2-4 | 250 | 0.000 | 0.075 | 1.5 |
| 410m | 5-16 | 250 | 0.008 | 0.145 | 2.6 |
| 410m | 17-64 | 250 | 0.044 | 0.173 | 4.2 |
| 410m | 65-256 | 250 | 0.076 | 0.286 | 6.8 |
| 410m | 257-1024 | 250 | 0.236 | 0.482 | 13.2 |
| 410m | 1025-4096 | 250 | 0.436 | 0.658 | 18.3 |
| 410m | 4097+ | 250 | 0.728 | 0.866 | 26.6 |
| 1b | 1-1 | 250 | 0.008 | 0.077 | 1.5 |
| 1b | 2-4 | 250 | 0.000 | 0.075 | 1.5 |
| 1b | 5-16 | 250 | 0.016 | 0.147 | 3.0 |
| 1b | 17-64 | 250 | 0.048 | 0.218 | 4.9 |
| 1b | 65-256 | 250 | 0.116 | 0.334 | 8.9 |
| 1b | 257-1024 | 250 | 0.332 | 0.585 | 16.8 |
| 1b | 1025-4096 | 250 | 0.604 | 0.781 | 23.2 |
| 1b | 4097+ | 250 | 0.824 | 0.923 | 28.6 |
| 1.4b | 1-1 | 250 | 0.008 | 0.071 | 1.5 |
| 1.4b | 2-4 | 250 | 0.000 | 0.082 | 1.7 |
| 1.4b | 5-16 | 250 | 0.016 | 0.155 | 3.0 |
| 1.4b | 17-64 | 250 | 0.060 | 0.230 | 5.3 |
| 1.4b | 65-256 | 250 | 0.136 | 0.395 | 9.9 |
| 1.4b | 257-1024 | 250 | 0.376 | 0.640 | 18.2 |
| 1.4b | 1025-4096 | 250 | 0.656 | 0.812 | 24.1 |
| 1.4b | 4097+ | 250 | 0.832 | 0.939 | 29.1 |

## Overall memorization rate by model size

| Model | n | Overall memorization rate |
|---|---:|---:|
| 70m | 2000 | 0.075 |
| 160m | 2000 | 0.112 |
| 410m | 2000 | 0.192 |
| 1b | 2000 | 0.243 |
| 1.4b | 2000 | 0.261 |

## Descriptive replication check (not a significance test)

Biderman et al. (2023) reported two qualitative patterns: (1) memorization rate increases with duplication count, and (2) memorization rate increases with model size. Below is a purely descriptive check of whether the same direction holds in this Phase 1 sample -- reported as "how many bin-to-bin (or model-to-model) steps were non-decreasing," with no p-value and no claim of statistical significance. A formal, pre-registered test of the duplication-count effect (controlling for a predictability baseline) is Phase 3, not this.

**Duplication-count trend, by model:**

- 1.4b: 6/7 bin-to-bin steps non-decreasing (rate went from 0.008 in the lowest duplication bin to 0.832 in the highest)
- 160m: 7/7 bin-to-bin steps non-decreasing (rate went from 0.000 in the lowest duplication bin to 0.548 in the highest)
- 1b: 6/7 bin-to-bin steps non-decreasing (rate went from 0.008 in the lowest duplication bin to 0.824 in the highest)
- 410m: 6/7 bin-to-bin steps non-decreasing (rate went from 0.008 in the lowest duplication bin to 0.728 in the highest)
- 70m: 6/7 bin-to-bin steps non-decreasing (rate went from 0.000 in the lowest duplication bin to 0.436 in the highest)

**Model-size trend (overall memorization rate, smallest to largest model):**

- 4/4 model-to-model steps non-decreasing
- Rates in size order (70m, 160m, 410m, 1b, 1.4b): 0.075, 0.112, 0.192, 0.243, 0.261

## What this can and cannot support

**Can support:** a real, reproducible measurement of memorization rate (under Biderman et al.'s own 32-token exact-match definition) and its relationship to duplication count and model size, specific to the Pythia 70m-1.4b standard ("duped") models and the exact 2000-sequence-per-model sample tested here.

**Cannot support:** any claim about the deduplicated Pythia models (not tested in this phase, deliberately excluded -- see project notes), any claim about model sizes not tested (6.9B/12B were excluded due to this machine's 8GB memory), any claim about closed/frontier models, any legal conclusion about copyright infringement, or any statistically significant relationship -- no significance test has been run yet (that is Phase 3, with the test and covariates to be decided before running it, not fished for after seeing these descriptive results).

See `outputs/phase1_memorization_vs_duplication.png` for the memorization-rate-vs-duplication-bin plot, `outputs/phase1_descriptive_table.csv` and `outputs/phase1_model_summary.csv` for the full tables, and `outputs/phase1_run_log.txt` for the full run log including any row- or model-level failures.