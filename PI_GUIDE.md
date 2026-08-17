# PI / Company Quick Guide

## 30-Second Explanation

I measured how often open language models (Pythia, EleutherAI) reproduce their training
text word-for-word, how that depends on model size and how many times a passage was
duplicated in training, and whether it can be predicted before training. It rises with both
duplication and model size, the effect of extra training grows with model size (statistically
tested, not just observed), and I can predict which sequences will get memorized on unseen
data with 94% AUC using only pre-training-computable features.

## 2-Minute Explanation

**Why Pythia:** it's one of the only model families where both the weights and the full
training data are public, including 154 intermediate training checkpoints — which makes it
possible to study memorization honestly instead of guessing from a black box.

**Phase 1:** replicated a known 2023 finding (Biderman et al.) — memorization rises with
duplication count and model size — as a validation step before building anything new.
10,000 real measurements, purely descriptive.

**Phase 2:** the actual extension. Almost no prior work uses Pythia's intermediate
checkpoints. I tracked when memorization first appears during training, not just whether it
happens by the end, across 33,000 additional measurements. Also descriptive.

**Phase 3:** a real statistical test — a cluster-robust logistic regression controlling for
duplication count and a predictability baseline, testing whether the training-progress
effect on memorization differs by model size. It does, significantly, and I computed the
actual per-model-size effect properly (delta method) rather than misreading a raw
interaction coefficient.

**Phase 4:** the applied question — can this be predicted for data the model hasn't seen?
Yes: held-out AUC 0.937, and flagging the riskiest 10% of examples catches 83% of actual
memorized sequences.

**Main conclusion:** memorization is not just correlated with duplication and model size —
it's predictable from information available before training, with real (if not perfect)
accuracy.

**Biggest limitation:** everything here is the open Pythia suite at 70M-1.4B parameters,
observational, and not causal. Nothing here speaks to closed models or larger scales.

**Next question:** whether a stronger predictability baseline (perplexity under a model not
trained on this data, instead of a compression-ratio proxy) changes these results.

## Common Questions

**Why Pythia?**
It's the rare model family where both the weights and the exact training data are public,
including intermediate checkpoints — necessary for Phase 2 and 3, and it's why this is
reproducible on a laptop with no training required.

**What exactly counts as memorization?**
The field's standard operational definition: given the first 32 tokens of a training
sequence as a prompt, the model's greedy-decoded next 32 tokens exactly match the real
continuation.

**How did you validate the pipeline?**
Every data-structure assumption (checkpoint availability, the training-data binary format,
that different published datasets share the same sequence-index space) was independently
verified against the live data before writing analysis code — including an exact byte-for-
byte match against EleutherAI's own published memorized-sequence labels. 98 automated tests
cover the pipeline logic; a further 6 hit live external data/models directly.

**What work already existed?**
Biderman et al. (2023) established that memorization scales with duplication count and
model size, on the same Pythia suite. Phase 1 independently re-measures that finding rather
than assuming it.

**What did you independently extend?**
Checkpoint-level training dynamics (Phase 2 — using data almost no prior published work
touches), a controlled statistical test of that dynamic (Phase 3), and a held-out predictive
validation turning it into something actionable (Phase 4).

**How many experiments/inference runs were performed?**
10,000 scored sequences in Phase 1, 33,000 in Phase 2 (which Phase 3's regression also
uses), and a held-out train/test split over Phase 1's 10,000 for Phase 4. All real model
inference, no simulated or estimated numbers.

**What statistical controls were used?**
Duplication count and a predictability baseline (zlib compression ratio of the true
continuation, controlling for "this is just generic/predictable text" independent of
training) — both included in the Phase 3 regression alongside training progress and model
size, with cluster-robust standard errors accounting for repeated observations per
sequence.

**What are the biggest limitations?**
Only the open Pythia suite, only 70M-1.4B parameters (larger sizes excluded for local
memory constraints), only the non-deduplicated training variant, observational (not
causal), and a simple disclosed predictability proxy rather than a full semantic baseline.

**Why does this matter?**
It connects to how models generalize vs. copy, and gives a concrete, tested answer to
whether memorization-prone examples could be flagged before training — relevant to
privacy-conscious training-data curation.

**What would you study next with a PI?**
Swapping in a stronger predictability baseline (e.g. perplexity under a model not trained
on this data) and testing whether the Phase 3/4 effects hold up or change under it.

**What could this contribute to an AI company?**
A concrete, validated method (not just a hypothesis) for scoring training examples by
memorization risk before training, using cheap, pre-training-computable features — directly
relevant to data curation and privacy review pipelines.
