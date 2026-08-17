# Phase 4: Can Memorization Be Predicted Before Training? (Combined Project Write-Up)

Generated 2026-08-16. This is the combined synthesis across all 4 phases plus Phase 4's new held-out predictive validation. Phase-specific numbers are read from each phase's own saved output files (PHASE1/2/3_FINDINGS.md and their outputs/*.csv); Phase 4's numbers are read from `outputs/phase4_prediction_metrics.csv` and `outputs/phase4_prediction_coefficients.csv`. Nothing below is hand-typed.

## Research question, revisited

Does verbatim memorization of training data in Pythia models scale predictably with model size, and can specific features of a training example predict whether it gets memorized? Phases 1-3 built toward this descriptively and then with a controlled statistical test. Phase 4 asks the applied version directly: if you had a NEW dataset and wanted to flag high-risk examples before training even started, could you?

## What each phase established

**Phase 1 (replication):** memorization rate rises with both duplication count and model size, replicating Biderman et al. 2023's two headline patterns on 2,000 sequences x 5 model sizes (70m-1.4b). Overall memorization rate by model size: 70m=0.075, 160m=0.112, 410m=0.192, 1b=0.243, 1.4b=0.261. Purely descriptive, no significance claims.

**Phase 2 (training dynamics, novel):** tracked 1,100 duplication-enriched sequences across 6 checkpoints x 5 models (33,000 scores). Sequences stably memorized by the final tested checkpoint: 70m=148, 160m=213, 410m=368, 1b=470, 1.4b=499. Also descriptive -- established that larger models memorize a bigger, harder set of sequences, and roughly characterized how sudden that emergence looks at a 6-checkpoint resolution.

**Phase 3 (controlled test, the project's one inferential claim):** a pre-registered logistic regression (n=33,000, 1,100 clusters, cluster-robust SEs) confirmed duplication count and a predictability baseline are both significant, independent predictors of memorization, and that the effect of training progress on memorization is significantly positive at every model size tested and grows with model size (70m=0.87, 160m=1.08, 410m=1.32, 1b=1.55, 1.4b=1.64, all p<1e-16). This is the only phase where "significant" is used, because it's the only phase with a real pre-registered inferential test.

## Phase 4: held-out predictive validation (new)

Phase 3 showed duplication count and predictability are significant predictors *in-sample*. That's not the same as being able to predict memorization for sequences the model has never seen -- which is what actually matters for pre-training data curation. Phase 4 tests this directly and honestly with a genuine held-out split.

**Design (decided before fitting):** logistic regression on Phase 1's full 10,000-row sample (5 models x 2,000 sequences, all 8 duplication bins -- not Phase 2/3's high-duplication-enriched subset), using only features computable before training: log10(duplicate count), predictability score (zlib compression), and log10(model size). Sequences split 70/30 train/test (stratified by duplication bin, all of a sequence's 5 model-rows kept together in one split, no leakage -- verified in code before trusting any result). Fit on train only; every number below is from the held-out test set.

- Train: 7,000 observations across 1,400 sequences. Test: 3,000 observations across 600 never-seen-in-training sequences.
- **Held-out AUC: 0.937** (0.5 = no better than chance, 1.0 = perfect).
- Held-out accuracy: 0.903 (test base rate of memorization: 0.175 -- accuracy alone is a weak metric under this class imbalance, AUC is the primary number here).
- **Precision at the riskiest decile: 0.830** -- if a curator ranked test sequences by predicted risk and flagged only the riskiest 10%, 83% of those flagged would actually be memorized, vs. a 17% base rate -- roughly 4.8x enrichment over flagging randomly.

Fitted coefficients (train-set only, all three features computable before training):

| Feature | Coefficient |
|---|---:|
| log_duplicate_count | 1.773 |
| predictability_score | -2.254 |
| log_model_size | 1.951 |
| intercept | -21.357 |

Signs match Phase 3 exactly (more duplication -> higher risk, more compressible/generic text -> higher risk, larger model -> higher risk), which is itself a form of cross-validation between the in-sample inferential test (Phase 3) and the held-out predictive test (Phase 4).

## The applied takeaway

Yes -- within the scope actually tested here, memorization risk can be predicted before training, using only information available from the raw text itself (how many times a passage is duplicated, how compressible/generic it is) plus a training-configuration choice made before training starts (model size). None of these three features require training a model on the specific data first. A held-out AUC of 0.94 and 83% precision in the riskiest decile is a real, usable signal for prioritizing which examples in a new dataset deserve closer privacy review or deduplication before training -- not a proof that memorization can be eliminated or perfectly predicted, but a genuine, quantified head start.

## Overall project scope: what this can and cannot support

**Can support:**
- A real, reproducible measurement of memorization rate and its relationship to duplication count and model size, specific to the Pythia 70m-1.4b standard ("duped") models and the exact sequences tested (Phase 1).
- A descriptive characterization of when memorization emerges during training and how that timing relates to model size, for a duplication-enriched sample (Phase 2).
- One statistically significant, properly controlled finding: duplication count, a predictability baseline, and training progress are independent predictors of memorization, with the training-progress effect growing with model size (Phase 3, n=33,000, cluster-robust inference).
- A genuinely validated (held-out, not in-sample) demonstration that memorization risk is predictable from pre-training-computable features, with a concrete AUC and precision number (Phase 4).

**Cannot support:**
- Any claim about closed or frontier models -- nothing here touched a model besides the open, fully-documented Pythia suite.
- Any claim about model sizes not tested (6.9B/12B were excluded throughout for this machine's 8GB memory) or about the deduplicated ("deduped") Pythia variant, which was deliberately excluded from every phase to preserve variance in the duplication-count predictor.
- Any legal or copyright conclusion of any kind.
- Any causal claim -- every phase here is observational; nothing was intervened on.
- Generalization beyond the specific prefixes, checkpoints, and features actually tested. In particular, the predictability baseline (zlib compression) is a simple, disclosed proxy for surface redundancy, not a full semantic-predictability measure -- a stronger baseline (e.g. perplexity under a model not trained on Pile) is a natural next step, not done here.
- A claim that memorization can be eliminated or perfectly predicted -- Phase 4's AUC of 0.94 is strong but not 1.0, and the remaining error is real, not rounding.

See `PHASE1_FINDINGS.md`, `PHASE2_FINDINGS.md`, and `PHASE3_FINDINGS.md` for each phase's full detail, and `outputs/phase4_prediction_metrics.csv` / `outputs/phase4_prediction_coefficients.csv` for this phase's raw numbers.