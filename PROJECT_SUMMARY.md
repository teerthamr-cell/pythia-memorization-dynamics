# Project Summary

**Verbatim Memorization Dynamics in Pythia Language Models**

## Research Question

Does verbatim memorization of training data in open language models scale predictably with
model size and training-data duplication, does it emerge suddenly or gradually during
training, and can it be predicted from features computable before training starts?

## Motivation

Memorization measurement requires knowing exactly what a model was trained on and being
able to inspect its state throughout training — conditions almost no widely-used model
satisfies. This limits most memorization research to end-of-training snapshots of models
whose training data is only partially known.

## Data / Models

EleutherAI's Pythia suite: 5 model sizes (70M-1.4B parameters, the standard/non-deduplicated
variant), their final checkpoints and 6 intermediate training checkpoints, and The Pile
(Pythia's public training corpus), accessed via targeted byte-range requests rather than a
full local download. Duplication counts and ground-truth memorization labels for
cross-validation came from EleutherAI's own published companion datasets.

## Method

Four phases, each verified before the next was built on it. Data-structure assumptions
(checkpoint availability, training-data binary format, index correspondence across
datasets) were independently verified against the live external sources, including a
byte-for-byte cross-check against EleutherAI's own published memorized-sequence labels,
before any analysis code was trusted. All scoring uses the field's standard operational
definition of memorization: exact 32-token greedy-decoded reproduction given a 32-token
prompt.

## Main Results

- **Replication (n=10,000):** memorization rate rises with both duplication count and
  model size (70M: 7.5% -> 1.4B: 26.1% overall).
- **Training dynamics (n=33,000):** larger models memorize a substantially larger set of
  sequences over the course of training, not just the same set sooner.
- **Controlled test (n=33,000 obs, 1,100 clusters, cluster-robust SEs):** duplication count
  and a predictability baseline are each independently significant predictors (p<1e-16,
  p≈9.5e-7); the effect of training progress on memorization is significant at every model
  size and grows with model size (0.87 to 1.64 log-odds per log-step, 70M to 1.4B).
- **Held-out prediction (n=3,000 test observations, 600 held-out sequences):** a model
  using only pre-training-computable features reaches AUC=0.937 and 83% precision in the
  riskiest decile (vs. a 17.5% base rate).

## What Was Replicated

Biderman et al. (2023)'s finding that memorization rate increases with both duplication
count and model size, independently re-measured on this project's own sample and pipeline.

## What Was Extended

Two things the original finding did not address: (1) checkpoint-level training dynamics —
using Pythia's intermediate checkpoints (rarely used in prior work) to measure *when*
memorization develops, and whether that timing differs by model size, tested with a
controlled regression rather than a raw comparison; and (2) a held-out predictive-validation
test of whether memorization risk is actually predictable in advance from features available
before training, not just correlated with it in-sample.

## Limitations

Findings are specific to the Pythia 70M-1.4B standard-variant models and the exact
sequences/checkpoints tested. No claim is made about closed/frontier models, untested
Pythia sizes (6.9B/12B, excluded for local memory constraints), the deduplicated Pythia
variant (deliberately excluded to preserve duplication-count variance), or any legal/
copyright question. All phases are observational; no causal claim is made. The
predictability baseline (zlib compression ratio) is a simple, disclosed surface-redundancy
proxy, not a full semantic-predictability measure.

## Next Research Question

Does a stronger, semantically-grounded predictability baseline (e.g. perplexity under a
model not trained on The Pile) change the magnitude of the predictability effect found in
Phase 3/4, or is the current effect already close to what a better baseline would show?
