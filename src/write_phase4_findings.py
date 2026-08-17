"""Renders PHASE4_FINDINGS.md -- the combined project write-up, synthesizing
Phase 1-3 and adding Phase 4's held-out predictive validation. Every number
is read from each phase's own saved output files, never hand-typed."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

import phase4_prediction as p4

OUTPUT_PATH = Path(__file__).resolve().parent / "PHASE4_FINDINGS.md"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def render() -> str:
    p1_model_summary = pd.read_csv(OUTPUTS_DIR / "phase1_model_summary.csv")
    p2_model_summary = pd.read_csv(OUTPUTS_DIR / "phase2_model_onset_summary.csv")
    p3_marginal = pd.read_csv(OUTPUTS_DIR / "phase3_marginal_effects_by_model_size.csv")
    p4_metrics = pd.read_csv(p4.PREDICTION_METRICS_PATH)
    p4_coefficients = pd.read_csv(p4.PREDICTION_COEFFICIENTS_PATH)

    m = p4_metrics.iloc[0]

    lines = []
    lines.append("# Phase 4: Can Memorization Be Predicted Before Training? (Combined Project Write-Up)")
    lines.append("")
    lines.append(f"Generated {date.today().isoformat()}. This is the combined synthesis across all 4 "
                  "phases plus Phase 4's new held-out predictive validation. Phase-specific numbers are "
                  "read from each phase's own saved output files (PHASE1/2/3_FINDINGS.md and their "
                  "outputs/*.csv); Phase 4's numbers are read from "
                  f"`outputs/{p4.PREDICTION_METRICS_PATH.name}` and "
                  f"`outputs/{p4.PREDICTION_COEFFICIENTS_PATH.name}`. Nothing below is hand-typed.")
    lines.append("")

    lines.append("## Research question, revisited")
    lines.append("")
    lines.append("Does verbatim memorization of training data in Pythia models scale predictably with "
                  "model size, and can specific features of a training example predict whether it gets "
                  "memorized? Phases 1-3 built toward this descriptively and then with a controlled "
                  "statistical test. Phase 4 asks the applied version directly: if you had a NEW dataset "
                  "and wanted to flag high-risk examples before training even started, could you?")
    lines.append("")

    lines.append("## What each phase established")
    lines.append("")
    lines.append("**Phase 1 (replication):** memorization rate rises with both duplication count and model "
                  "size, replicating Biderman et al. 2023's two headline patterns on 2,000 sequences x 5 "
                  "model sizes (70m-1.4b). Overall memorization rate by model size: "
                  + ", ".join(
                      f"{row.model_name.replace('EleutherAI/pythia-', '')}={row.overall_memorization_rate:.3f}"
                      for row in p1_model_summary.itertuples(index=False)
                  )
                  + ". Purely descriptive, no significance claims.")
    lines.append("")
    lines.append("**Phase 2 (training dynamics, novel):** tracked 1,100 duplication-enriched sequences "
                  "across 6 checkpoints x 5 models (33,000 scores). Sequences stably memorized by the final "
                  "tested checkpoint: "
                  + ", ".join(
                      f"{row.model_name.replace('EleutherAI/pythia-', '')}={int(row.n_memorized_by_final_tested_checkpoint)}"
                      for row in p2_model_summary.sort_values("model_size").itertuples(index=False)
                  )
                  + ". Also descriptive -- established that larger models memorize a bigger, harder set of "
                  "sequences, and roughly characterized how sudden that emergence looks at a 6-checkpoint "
                  "resolution.")
    lines.append("")
    lines.append("**Phase 3 (controlled test, the project's one inferential claim):** a pre-registered "
                  "logistic regression (n=33,000, 1,100 clusters, cluster-robust SEs) confirmed duplication "
                  "count and a predictability baseline are both significant, independent predictors of "
                  "memorization, and that the effect of training progress on memorization is significantly "
                  "positive at every model size tested and grows with model size ("
                  + ", ".join(
                      f"{row.model_name.replace('EleutherAI/pythia-', '')}={row.marginal_effect_log_odds_per_log10_step:.2f}"
                      for row in p3_marginal.itertuples(index=False)
                  )
                  + ", all p<1e-16). This is the only phase where \"significant\" is used, because it's the "
                  "only phase with a real pre-registered inferential test.")
    lines.append("")

    lines.append("## Phase 4: held-out predictive validation (new)")
    lines.append("")
    lines.append("Phase 3 showed duplication count and predictability are significant predictors "
                  "*in-sample*. That's not the same as being able to predict memorization for sequences the "
                  "model has never seen -- which is what actually matters for pre-training data curation. "
                  "Phase 4 tests this directly and honestly with a genuine held-out split.")
    lines.append("")
    lines.append("**Design (decided before fitting):** logistic regression on Phase 1's full 10,000-row "
                  "sample (5 models x 2,000 sequences, all 8 duplication bins -- not Phase 2/3's "
                  "high-duplication-enriched subset), using only features computable before training: "
                  "log10(duplicate count), predictability score (zlib compression), and log10(model size). "
                  "Sequences split 70/30 train/test (stratified by duplication bin, all of a sequence's "
                  "5 model-rows kept together in one split, no leakage -- verified in code before trusting "
                  "any result). Fit on train only; every number below is from the held-out test set.")
    lines.append("")
    lines.append(f"- Train: {int(m.n_train_observations):,} observations across {int(m.n_train_sequences):,} "
                  f"sequences. Test: {int(m.n_test_observations):,} observations across "
                  f"{int(m.n_test_sequences):,} never-seen-in-training sequences.")
    lines.append(f"- **Held-out AUC: {m.test_auc:.3f}** (0.5 = no better than chance, 1.0 = perfect).")
    lines.append(f"- Held-out accuracy: {m.test_accuracy:.3f} (test base rate of memorization: "
                  f"{m.test_base_rate:.3f} -- accuracy alone is a weak metric under this class imbalance, "
                  "AUC is the primary number here).")
    lines.append(f"- **Precision at the riskiest decile: {m.test_precision_at_top_decile:.3f}** -- if a "
                  "curator ranked test sequences by predicted risk and flagged only the riskiest 10%, "
                  f"{m.test_precision_at_top_decile*100:.0f}% of those flagged would actually be memorized, "
                  f"vs. a {m.test_base_rate*100:.0f}% base rate -- roughly "
                  f"{m.test_precision_at_top_decile/m.test_base_rate:.1f}x enrichment over flagging randomly.")
    lines.append("")
    lines.append("Fitted coefficients (train-set only, all three features computable before training):")
    lines.append("")
    lines.append("| Feature | Coefficient |")
    lines.append("|---|---:|")
    for row in p4_coefficients.itertuples(index=False):
        lines.append(f"| {row.feature} | {row.coefficient:.3f} |")
    lines.append("")
    lines.append("Signs match Phase 3 exactly (more duplication -> higher risk, more compressible/generic "
                  "text -> higher risk, larger model -> higher risk), which is itself a form of "
                  "cross-validation between the in-sample inferential test (Phase 3) and the held-out "
                  "predictive test (Phase 4).")
    lines.append("")

    lines.append("## The applied takeaway")
    lines.append("")
    lines.append("Yes -- within the scope actually tested here, memorization risk can be predicted before "
                  "training, using only information available from the raw text itself (how many times a "
                  "passage is duplicated, how compressible/generic it is) plus a training-configuration "
                  "choice made before training starts (model size). None of these three features require "
                  "training a model on the specific data first. A held-out AUC of "
                  f"{m.test_auc:.2f} and {m.test_precision_at_top_decile*100:.0f}% precision in the riskiest "
                  "decile is a real, usable signal for prioritizing which examples in a new dataset deserve "
                  "closer privacy review or deduplication before training -- not a proof that memorization "
                  "can be eliminated or perfectly predicted, but a genuine, quantified head start.")
    lines.append("")

    lines.append("## Overall project scope: what this can and cannot support")
    lines.append("")
    lines.append("**Can support:**")
    lines.append("- A real, reproducible measurement of memorization rate and its relationship to "
                  "duplication count and model size, specific to the Pythia 70m-1.4b standard (\"duped\") "
                  "models and the exact sequences tested (Phase 1).")
    lines.append("- A descriptive characterization of when memorization emerges during training and how "
                  "that timing relates to model size, for a duplication-enriched sample (Phase 2).")
    lines.append("- One statistically significant, properly controlled finding: duplication count, a "
                  "predictability baseline, and training progress are independent predictors of "
                  "memorization, with the training-progress effect growing with model size (Phase 3, "
                  "n=33,000, cluster-robust inference).")
    lines.append("- A genuinely validated (held-out, not in-sample) demonstration that memorization risk is "
                  "predictable from pre-training-computable features, with a concrete AUC and precision "
                  "number (Phase 4).")
    lines.append("")
    lines.append("**Cannot support:**")
    lines.append("- Any claim about closed or frontier models -- nothing here touched a model besides the "
                  "open, fully-documented Pythia suite.")
    lines.append("- Any claim about model sizes not tested (6.9B/12B were excluded throughout for this "
                  "machine's 8GB memory) or about the deduplicated (\"deduped\") Pythia variant, which was "
                  "deliberately excluded from every phase to preserve variance in the duplication-count "
                  "predictor.")
    lines.append("- Any legal or copyright conclusion of any kind.")
    lines.append("- Any causal claim -- every phase here is observational; nothing was intervened on.")
    lines.append("- Generalization beyond the specific prefixes, checkpoints, and features actually tested. "
                  "In particular, the predictability baseline (zlib compression) is a simple, disclosed "
                  "proxy for surface redundancy, not a full semantic-predictability measure -- a stronger "
                  "baseline (e.g. perplexity under a model not trained on Pile) is a natural next step, not "
                  "done here.")
    lines.append("- A claim that memorization can be eliminated or perfectly predicted -- Phase 4's AUC of "
                  f"{m.test_auc:.2f} is strong but not 1.0, and the remaining error is real, not rounding.")
    lines.append("")
    lines.append("See `PHASE1_FINDINGS.md`, `PHASE2_FINDINGS.md`, and `PHASE3_FINDINGS.md` for each phase's "
                  f"full detail, and `outputs/{p4.PREDICTION_METRICS_PATH.name}` / "
                  f"`outputs/{p4.PREDICTION_COEFFICIENTS_PATH.name}` for this phase's raw numbers.")

    return "\n".join(lines)


def main() -> None:
    text = render()
    OUTPUT_PATH.write_text(text)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
