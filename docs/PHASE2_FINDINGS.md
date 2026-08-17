# Phase 2 Findings: When Does Memorization Emerge During Training?

Generated 2026-08-16. All numbers below are computed directly from `outputs/phase2_results_combined.csv` by `phase2_analysis.py` -- none are hand-typed.

## What this phase tests

Phase 1 measured memorization at each model's *final* trained checkpoint. Phase 2 asks a different question: for a sequence that ends up memorized, does that happen suddenly at some point in training, or build up gradually -- and does the timing shift with model size? This is a genuine extension, not a re-derivation: EleutherAI's own precomputed checkpoint-level memorization data (`EleutherAI/pythia-memorized-evals`) only covers the 12B model, not the smaller sizes tested here.

## Real sample sizes and design

- Total (model, checkpoint, sequence) scores obtained: **33000**
- Models: **5** -- 70m, 160m, 410m, 1b, 1.4b
- Checkpoints tested per model: **6** -- steps [0, 1000, 8000, 32000, 96000, 143000] (log-spaced early + linear late, matching Pythia's own checkpoint-saving schedule; not all 154 available checkpoints, since each is a separate full model download)
- Sequences tracked per model: **1100** (a subset of Phase 1's 2000 -- 250 each from the 4 duplication bins that showed real signal in Phase 1, plus 100 from the lowest-duplication bin as a control). This sample is deliberately enriched for high-duplication sequences, not a random cross-section of training data.

## Onset timing by model size

"Onset step" = the earliest tested checkpoint at which a sequence's generation exactly matched (32/32 tokens) AND stayed matched through the final tested checkpoint (step 143000) -- this guards against crediting a one-off spurious match as real memorization.

| Model | n tracked | n memorized by final checkpoint | Memorization rate (this sample) | Median onset step | Mean onset step | Mean partial-credit checkpoints before onset |
|---|---:|---:|---:|---:|---:|---:|
| 70m | 1100 | 148 | 0.135 | 8000 | 44622 | 1.20 |
| 160m | 1100 | 213 | 0.194 | 8000 | 42986 | 1.30 |
| 410m | 1100 | 368 | 0.335 | 32000 | 53503 | 1.55 |
| 1b | 1100 | 470 | 0.427 | 32000 | 54821 | 1.69 |
| 1.4b | 1100 | 499 | 0.454 | 32000 | 48465 | 1.58 |

Note: memorization rates here are much higher than Phase 1's headline numbers because this sample is deliberately enriched for high-duplication sequences (see Design above) -- these two rates are not directly comparable and shouldn't be read as contradicting each other.

## Descriptive interpretation (not a significance test)

Median onset step was **8000** for 70m (the smallest model tested) vs. **32000** for 1.4b (the largest). This does NOT mean larger models memorize later in some simple sense -- it means the *set* of sequences a larger model ends up memorizing is much bigger (499 vs 148 sequences among the same 1100 tracked), and that larger set includes many sequences the smaller model never memorizes at all -- sequences that are harder to memorize appear to also take longer to become stably memorized once a model is capable of it. The two effects (whether a sequence gets memorized at all, and when) are entangled in this descriptive summary and are not separated out here; that separation is exactly what Phase 3's controlled regression is for.

On sudden vs. gradual emergence: the mean number of intermediate/partial-credit checkpoints observed before a sequence's onset ranged from 1.20 to 1.69 across models, out of at most 5 checkpoints tested before the final one. A value near 0 would mean memorization typically jumps directly from no overlap to full memorization between two consecutive tested checkpoints (as sudden as this checkpoint schedule can resolve); values here are modestly above 1, suggesting memorization is neither perfectly instantaneous nor slowly gradual across most of training in this sample -- but this is a coarse measurement (6 checkpoints spanning 143,000 training steps) and cannot resolve onset finer than the gap between the two tested checkpoints it falls between (e.g. anywhere in [1000, 8000) reads identically to onset exactly at step 8000).

## What this can and cannot support

**Can support:** a real, reproducible description of when (in terms of the 6 tested checkpoints) memorization becomes stable for a sample of sequences enriched for high duplication counts, across 5 Pythia model sizes, and a rough characterization of how abrupt that emergence looks at this checkpoint resolution.

**Cannot support:** any claim about onset timing for a random/representative cross-section of training data (this sample is deliberately enriched, see Design); any precise onset step (resolution is limited to the gaps between the 6 tested checkpoints, coarsest gap is 64,000 steps between step 32000 and step 96000); any causal claim about WHY larger models memorize more or differently (that's Phase 4 interpretation territory, and even then bounded by what features were actually tested); any statistically significant relationship -- no significance test has been run on this data (Phase 3, controlling for duplication count and a predictability baseline together, not run yet); and nothing here should be read as contradicting Phase 1's headline memorization-rate numbers, which used a different (non-enriched) sample.

See `outputs/phase2_memorization_vs_checkpoint.png` for the memorization-vs-checkpoint plot, `outputs/phase2_onset_table.csv` for the per-sequence onset table, `outputs/phase2_model_onset_summary.csv` for the per-model summary, and `outputs/phase2_run_log.txt` for the full run log.