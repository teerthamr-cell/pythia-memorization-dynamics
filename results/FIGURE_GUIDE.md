# Figure Guide

Four figures are included — one per phase — because each phase answers a distinct part of
the research question and dropping any one would leave that part unrepresented. All are
copied unchanged from `src/outputs/`; none were regenerated for this guide.

---

## `phase1_memorization_vs_duplication.png`

**What it shows:** Memorization rate (y-axis) vs. duplication-count bin (x-axis), one line
per model size, at each model's final trained checkpoint.

**Why it matters:** This is the replication figure — it's the direct visual check of
whether Biderman et al. (2023)'s finding (more duplication and larger models both mean more
memorization) holds up in an independently-run measurement.

**Supports:** A descriptive claim that memorization rate rises with both duplication count
and model size in this sample (n=10,000: 5 models x 2,000 sequences).

**Does NOT support:** Any significance claim (Phase 1 is purely descriptive by design) or
any claim about deduplicated models or model sizes not shown.

**Produced by:** Phase 1 (`descriptive_analysis.py`).

---

## `phase2_memorization_vs_checkpoint.png`

**What it shows:** Memorization rate (y-axis) vs. training checkpoint step (x-axis), one
line per model size, over a duplication-enriched 1,100-sequence sample.

**Why it matters:** This is the novel part of the project — almost no prior published work
uses Pythia's intermediate checkpoints. This figure shows memorization isn't just a
final-model property; it's something that develops over training, and the curves visibly
separate by model size.

**Supports:** A descriptive characterization of how memorization builds up over training,
for this duplication-enriched sample.

**Does NOT support:** Precise onset timing (only 6 checkpoints were tested, so timing is
only known to within the gap between tested checkpoints) or generalization to a random,
non-enriched sample of training data.

**Produced by:** Phase 2 (`phase2_analysis.py`).

---

## `phase3_marginal_effects_plot.png`

**What it shows:** The marginal effect of training progress on memorization log-odds
(y-axis, with 95% confidence intervals), by model size (x-axis) — computed via the delta
method from a fitted logistic regression's covariance matrix, not read directly off a raw
coefficient.

**Why it matters:** This is the project's one statistically tested claim. It shows the
effect of additional training on memorization risk is not just positive but grows with
model size, and every point on this plot is backed by a real p-value (all p<1e-16, cluster-
robust standard errors, n=33,000 observations / 1,100 clusters).

**Supports:** A statistically significant, controlled finding that training progress's
effect on memorization differs by model size, independent of duplication count and a
predictability baseline.

**Does NOT support:** Causality (this is observational data), or any claim about model
sizes beyond the 5 tested (70M-1.4B).

**Produced by:** Phase 3 (`phase3_regression.py`).

---

## `phase4_roc_curve.png`

**What it shows:** ROC curve for a logistic regression predicting memorization from three
pre-training-computable features (duplication count, text predictability, model size),
evaluated purely on a held-out 30% test split the model never saw while fitting.

**Why it matters:** This is the project's applied payoff. Phase 3 showed these features are
significant predictors in-sample; this figure shows they're actually useful for sequences
the model has never seen — the version of the question that matters for real data
curation. AUC = 0.937.

**Supports:** A genuinely validated (not in-sample) demonstration that memorization risk is
predictable before training, for this feature set and model range.

**Does NOT support:** Perfect prediction (AUC is strong but not 1.0) or generalization
beyond the specific features and Pythia sizes tested.

**Produced by:** Phase 4 (`phase4_prediction.py`).
