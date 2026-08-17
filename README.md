# Verbatim Memorization Dynamics in Pythia Language Models

A reproducible study of how training-data repetition, model size, and training progress
relate to verbatim memorization in the open Pythia model suite — and whether memorization
risk can be predicted before training even happens.

## 1. Research Question

This project investigates four related questions:

- Does how many times a passage is duplicated in the training data affect whether a model
  memorizes it verbatim?
- Does model size affect memorization rate?
- Does memorization develop gradually during training, or emerge suddenly — and does that
  differ by model size?
- Can specific features of a training example predict, before training, whether it will
  become memorized?

## 2. Why This Matters

Understanding memorization connects to several open questions in how large language models
behave: how models generalize vs. copy, what makes some training examples "stickier" than
others, and what a data curator could do in advance to reduce the risk that sensitive or
duplicated content resurfaces verbatim from a trained model. This project does not make, and
should not be read as making, any legal claim about copyright or data use — it is a
measurement study of model behavior.

## 3. Why Pythia

Studying memorization rigorously requires knowing exactly what a model was trained on, which
is impossible for almost every widely-used commercial model. [Pythia](https://github.com/EleutherAI/pythia),
released by EleutherAI, is a rare exception:

- Model weights are fully public across 8 sizes (70M to 12B parameters).
- The training data (The Pile) is fully public and its exact document order is known.
- 154 intermediate training checkpoints are saved and public for every model size —
  almost never used in prior published memorization work.

This combination makes it possible to study memorization honestly and reproducibly without
training anything from scratch.

## 4. Research Phases

**Phase 1 — Replication and pipeline validation.** Re-measures a known published pattern
(memorization rises with duplication count and model size) as a validation step, using the
model's own greedy-decoding definition of "memorized." Purely descriptive.

**Phase 2 — Checkpoint dynamics.** Uses Pythia's intermediate checkpoints to study *when*
memorization develops during training, not just whether it happens by the end — a question
the original replicated finding did not address. Purely descriptive.

**Phase 3 — Statistical/control layer.** The project's one pre-registered inferential test:
a cluster-robust logistic regression controlling for duplication count and a predictability
baseline, testing whether the training-progress effect on memorization differs by model
size. This is the only phase that uses the word "significant."

**Phase 4 — Prediction/interpretation layer.** Tests whether memorization risk can be
predicted for genuinely unseen sequences, using only features computable before training,
evaluated on a held-out test split.

## 5. Main Findings

Every number below is read directly from `results/tables/` or `docs/PHASE*_FINDINGS.md`.

### Descriptive (Phase 1 — n = 10,000: 5 models x 2,000 sequences)

Overall memorization rate rose with model size at every step: 70M = 7.5%, 160M = 11.2%,
410M = 19.2%, 1B = 24.3%, 1.4B = 26.1%. Memorization rate also rose with duplication count
for every model tested (6-7 of 7 bin-to-bin increases non-decreasing, depending on model).

### Descriptive (Phase 2 — n = 33,000: 5 models x 6 checkpoints x 1,100 sequences)

Sequences stably memorized by the final tested checkpoint: 70M = 148, 160M = 213,
410M = 368, 1B = 470, 1.4B = 499 (out of the same 1,100 tracked per model). Larger models
memorize a bigger, harder set of sequences, not just the same set faster.

### Statistically tested (Phase 3 — n = 33,000 observations, 1,100 clusters, cluster-robust SEs)

Duplication count (p < 1e-16) and the predictability baseline (p ≈ 9.5e-7) are each
independently significant predictors of memorization. The training-progress-by-model-size
interaction is significant (p < 1e-16); its properly-computed marginal effect (delta
method) is positive and significant at every model size tested and grows from 0.87 (70M) to
1.64 (1.4B) — roughly 1.9x larger for the biggest model.

### Predictive, held-out validation (Phase 4 — 70/30 split by sequence, n = 3,000 test observations / 600 test sequences)

A logistic regression using only pre-training-computable features (duplication count,
predictability, model size) achieved **AUC = 0.937** on sequences never used in fitting.
Flagging the riskiest 10% of test sequences by predicted risk caught memorized sequences at
**83% precision**, against a 17.5% base rate (~4.8x enrichment).

## 6. Figures

See [`results/FIGURE_GUIDE.md`](results/FIGURE_GUIDE.md) for the full explanation of what
each figure shows, supports, and does not support. The four figures, one per phase:

| Figure | Shows |
|---|---|
| `results/figures/phase1_memorization_vs_duplication.png` | Memorization rate vs. duplication count, by model size |
| `results/figures/phase2_memorization_vs_checkpoint.png` | Memorization rate over training, by model size |
| `results/figures/phase3_marginal_effects_plot.png` | Statistically tested training-progress effect, by model size |
| `results/figures/phase4_roc_curve.png` | Held-out predictive validation (ROC curve) |

## 7. Reproducibility

Full instructions, verified commands, and environment details are in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). In short:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd tests && python -m pytest .   # 98 tests, offline, ~2 minutes
```

The pipeline includes its own data-structure verification step
(`src/verify_data_structures.py`) that checks the live external data sources match every
assumption the code makes, before any analysis runs.

## 8. Limitations

This project does **not** support:

- Any claim about closed or frontier models — only the open Pythia suite was tested.
- Any claim about Pythia sizes not tested (6.9B, 12B were excluded; this analysis ran on a
  single machine with 8GB of memory) or about the deduplicated ("deduped") Pythia variant,
  which was deliberately excluded throughout to preserve variance in the duplication-count
  predictor.
- Any legal or copyright conclusion.
- Any causal claim — every phase here is observational.
- Perfect prediction — Phase 4's AUC is strong (0.937) but not 1.0.
- Generalization beyond the specific prefixes, checkpoints, and features actually tested.
  The predictability baseline (zlib compression ratio) is a simple, disclosed proxy for
  surface redundancy, not a full semantic-predictability measure.

Full phase-by-phase scope sections are in each `docs/PHASE*_FINDINGS.md`.

## 9. Repository Navigation

```
├── README.md                  you are here
├── PROJECT_SUMMARY.md          one-page summary
├── PI_GUIDE.md                 quick-reference Q&A for a fast conversation
├── REPRODUCIBILITY.md          verified setup/run commands
├── requirements.txt
├── LICENSE
│
├── src/                        pipeline code (data verification, sampling,
│                                scoring, all 4 phases, report generation)
├── tests/                      98 automated tests (+6 network-marked)
│
├── results/
│   ├── figures/                the 4 figures described above
│   ├── tables/                 curated summary CSVs (coefficients, metrics)
│   └── FIGURE_GUIDE.md
│
├── report/                     full combined research report
└── docs/                       each phase's detailed findings writeup
```

`AUDIT.md` and `PACKAGE_STATUS.md` at the project root document how this repository was
assembled from the original research code, for anyone auditing the packaging process itself.
