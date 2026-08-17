# Verbatim Memorization Dynamics in Pythia Language Models

*A markdown version of the full research report, structured for academic readability on
GitHub. See `Pythia_Memorization_Report.docx` in this same folder for the polished,
figure-embedded version intended for direct sharing.*

## Abstract

This study measures verbatim training-data memorization across the open Pythia model suite
(EleutherAI), asking whether memorization scales predictably with model size and
training-data duplication, whether it emerges suddenly or gradually during training, and
whether it can be predicted from features available before training starts. Phase 1
independently replicates a known published finding (memorization rises with duplication
count and model size). Phase 2 extends this using Pythia's intermediate training
checkpoints — rarely used in prior published work — to characterize when memorization
develops during training. Phase 3 fits a pre-registered, cluster-robust logistic regression
confirming duplication count and a predictability baseline are independent significant
predictors, and that the training-progress effect on memorization grows with model size.
Phase 4 validates a practical predictor on a genuinely held-out test split, achieving
AUC = 0.937 using only pre-training-computable features. All results are specific to the
Pythia 70M-1.4B standard (non-deduplicated) models; no claim is made about closed models,
untested sizes, or causality.

## 1. Introduction

Large language models can sometimes reproduce their training data verbatim. Studying this
precisely requires knowing exactly what a model was trained on and, ideally, being able to
inspect the model's state throughout training — conditions almost no widely-used model
satisfies. Pythia is a rare exception, making both its weights and its training data (The
Pile) public across 8 model sizes, along with 154 saved checkpoints per size spanning the
full training run. This project uses that combination to measure memorization with a level
of rigor (verified data structure, tested pipeline, controlled statistics, held-out
validation) not typically available when studying closed models.

## 2. Related Work

Biderman et al. (2023a), "Pythia: A Suite for Analyzing Large Language Models Across
Training and Scaling" (ICML 2023, [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)),
introduced the Pythia model suite this project uses.

Biderman et al. (2023b), "Emergent and Predictable Memorization in Large Language Models"
(NeurIPS 2023, [arXiv:2304.11158](https://arxiv.org/abs/2304.11158)), established the
finding Phase 1 replicates: memorization rate increases with training-data duplication
count and with model size, measured on the same Pythia suite.

Carlini et al. (2021), "Extracting Training Data from Large Language Models" (USENIX
Security 2021), is the source of the zlib-compression-ratio predictability baseline used in
Phase 3/4 — a standard proxy for distinguishing genuinely memorized text from generically
compressible/predictable text.

*A broader literature review was out of scope for this project. These three citations are
the ones this project's design and methodology directly depend on and were verified against
their actual published content; no other references are claimed.*

## 3. Research Question

See `PROJECT_SUMMARY.md` (project root) for the concise statement. In full: does verbatim
memorization scale predictably with duplication count and model size (replication); does
memorization onset timing during training differ by model size (extension); and can
memorization risk be predicted from pre-training-computable features (applied validation)?

## 4. Data and Models

- **Models:** Pythia 70M, 160M, 410M, 1B, 1.4B — the standard ("duped") variant. 6.9B and
  12B were excluded due to memory constraints on the single machine (8GB unified memory)
  this analysis ran on. The deduplicated ("deduped") variant was excluded throughout because
  removing near-duplicates by construction would remove the variance the duplication-count
  analysis depends on.
- **Training data:** The Pile, accessed via targeted HTTP byte-range requests against
  EleutherAI's preshuffled, tokenized training-data files — no full local download was
  needed or performed.
- **Duplication counts and ground-truth memorization labels:** EleutherAI's own published
  companion datasets, cross-checked byte-for-byte against an independent re-fetch of the
  underlying training sequence before being trusted (see `src/verify_data_structures.py`).
- **Checkpoints:** the final trained checkpoint (all phases) plus 6 intermediate checkpoints
  spanning training, log-spaced early and linearly spaced later, matching Pythia's own
  checkpoint-saving schedule (Phase 2 and 3).

## 5. Methods

Memorization is scored using the field's standard operational definition: a training
sequence's first 32 tokens are given to the model as a prompt, the model greedily decodes
32 more tokens, and the sequence counts as memorized if all 32 generated tokens exactly
match the true continuation. Sampling for Phase 1 stratified 2,000 training sequences across
8 log-spaced duplication-count bins to ensure coverage of both rarely- and highly-duplicated
content. Phase 2 tracked a duplication-enriched 1,100-sequence subsample across 6
checkpoints. Phase 3's regression and Phase 4's predictive model are both specified in
detail — including the exact formula, standard-error treatment, and train/test split
methodology — in `docs/PHASE3_FINDINGS.md` and `docs/PHASE4_FINDINGS.md` respectively, each
written before results were inspected for the purpose of choosing the test.

## 6. Phase 1 Results

See `docs/PHASE1_FINDINGS.md` for full tables. Headline: overall memorization rate rose
monotonically with model size (70M: 7.5% → 1.4B: 26.1%, n=2,000 per model) and with
duplication count for every model tested. Purely descriptive; no significance claim.

## 7. Phase 2 Results

See `docs/PHASE2_FINDINGS.md` for full tables. Headline: sequences stably memorized by the
final tested checkpoint rose with model size (70M: 148 → 1.4B: 499, out of the same 1,100
tracked sequences per model). Median onset step reflects that larger models memorize a
larger, harder set of sequences, not that they memorize existing sequences "faster" —
disentangling those two effects is deferred to Phase 3's regression. Purely descriptive.

## 8. Statistical Analysis (Phase 3)

See `docs/PHASE3_FINDINGS.md` for the full regression table and design rationale. A
cluster-robust logistic regression (n=33,000 observations, 1,100 clusters, standard errors
clustered on training sequence) found duplication count (p<1e-16) and the predictability
baseline (p≈9.5e-7) each independently significant, and the training-progress-by-model-size
interaction significant (p<1e-16). Because the raw interaction coefficient is not
directly interpretable, the marginal effect of training progress was computed at each real
model size via the delta method: positive and significant everywhere, growing from 0.87
(70M) to 1.64 (1.4B) log-odds per log10(training step). This is the only phase in the
project using the word "significant."

## 9. Predictive / Secondary Analysis (Phase 4)

See `docs/PHASE4_FINDINGS.md` for full detail. A logistic regression using only three
pre-training-computable features (duplication count, predictability, model size) was fit on
70% of Phase 1's sequences (split by sequence, not by row, to prevent leakage) and evaluated
purely on the held-out 30%: AUC=0.937, 83% precision in the riskiest predicted decile
against a 17.5% base rate. Coefficient signs matched Phase 3 exactly, cross-validating the
in-sample and held-out analyses against each other.

## 10. Discussion

Across all four phases, the same three factors — duplication count, model size, and
training progress — consistently and independently relate to memorization, in the same
direction, whether measured descriptively (Phases 1-2), with formal statistical control
(Phase 3), or with genuine held-out predictive validation (Phase 4). The consistency across
these different analytical lenses is itself a form of internal validation: an artifact of
one particular method would be unlikely to reproduce across all four this cleanly. The
practical implication — that pre-training-computable features can meaningfully flag
memorization risk — is the most directly actionable finding for data curation use cases.

## 11. Limitations

See `PROJECT_SUMMARY.md`'s Limitations section and each phase's own scope note in
`docs/PHASE*_FINDINGS.md` for full detail. In brief: results are specific to the Pythia
70M-1.4B standard-variant models and the exact sequences/checkpoints tested; no claim is
made about closed/frontier models, untested model sizes, the deduplicated variant, legal/
copyright questions, or causality; the predictability baseline is a simple, disclosed proxy
rather than a full semantic-predictability measure.

## 12. Future Work

The most direct next step, already identified during Phase 3/4: replace the zlib-
compression predictability proxy with a stronger, semantically-grounded baseline (e.g.
perplexity under a model not trained on The Pile) and test whether the current effects
change in magnitude. A second natural extension is a secondary analysis addressing a
specific question not yet scoped — the original project design reserved space for this but
never attached a concrete question to it.

## 13. References

1. Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023). Pythia: A Suite for Analyzing
   Large Language Models Across Training and Scaling. *ICML 2023*.
   [arXiv:2304.01373](https://arxiv.org/abs/2304.01373)
2. Biderman, S., Prashanth, U.S.S., Sutawika, L., et al. (2023). Emergent and Predictable
   Memorization in Large Language Models. *NeurIPS 2023*.
   [arXiv:2304.11158](https://arxiv.org/abs/2304.11158)
3. Carlini, N., Tramèr, F., Wallace, E., et al. (2021). Extracting Training Data from Large
   Language Models. *USENIX Security 2021*.

*These three references were verified against their actual content during this project's
development (not generated from memory without checking) and are the only citations this
report makes. Any additional literature review is future work, not represented here.*
