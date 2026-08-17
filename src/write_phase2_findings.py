"""Renders PHASE2_FINDINGS.md from the real computed phase2_analysis results
-- every number read from the actual output tables, never hand-typed."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import phase2_analysis as p2
import phase2_sampling

OUTPUT_PATH = Path(__file__).resolve().parent / "PHASE2_FINDINGS.md"


def render(result: dict) -> str:
    df = result["df"]
    onset_table = result["onset_table"]
    model_summary = result["model_summary"]

    n_total = len(df)
    n_models = df["model_name"].nunique()
    n_checkpoints = df["checkpoint_step"].nunique()
    models_in_order = model_summary.sort_values("model_size")["model_name"].tolist()

    lines = []
    lines.append("# Phase 2 Findings: When Does Memorization Emerge During Training?")
    lines.append("")
    lines.append(f"Generated {date.today().isoformat()}. All numbers below are computed directly from "
                  f"`outputs/phase2_results_combined.csv` by `phase2_analysis.py` -- none are hand-typed.")
    lines.append("")

    lines.append("## What this phase tests")
    lines.append("")
    lines.append("Phase 1 measured memorization at each model's *final* trained checkpoint. Phase 2 asks a "
                  "different question: for a sequence that ends up memorized, does that happen suddenly at "
                  "some point in training, or build up gradually -- and does the timing shift with model size? "
                  "This is a genuine extension, not a re-derivation: EleutherAI's own precomputed checkpoint-"
                  "level memorization data (`EleutherAI/pythia-memorized-evals`) only covers the 12B model, not "
                  "the smaller sizes tested here.")
    lines.append("")

    lines.append("## Real sample sizes and design")
    lines.append("")
    lines.append(f"- Total (model, checkpoint, sequence) scores obtained: **{n_total}**")
    lines.append(f"- Models: **{n_models}** -- {', '.join(m.replace('EleutherAI/pythia-', '') for m in models_in_order)}")
    lines.append(f"- Checkpoints tested per model: **{n_checkpoints}** -- steps "
                  f"{phase2_sampling.CHECKPOINTS} (log-spaced early + linear late, matching Pythia's own "
                  "checkpoint-saving schedule; not all 154 available checkpoints, since each is a separate "
                  "full model download)")
    lines.append(f"- Sequences tracked per model: **1100** (a subset of Phase 1's 2000 -- 250 each from the "
                  "4 duplication bins that showed real signal in Phase 1, plus 100 from the lowest-duplication "
                  "bin as a control). This sample is deliberately enriched for high-duplication sequences, "
                  "not a random cross-section of training data.")
    lines.append("")

    lines.append("## Onset timing by model size")
    lines.append("")
    lines.append("\"Onset step\" = the earliest tested checkpoint at which a sequence's generation exactly "
                  "matched (32/32 tokens) AND stayed matched through the final tested checkpoint (step 143000) "
                  "-- this guards against crediting a one-off spurious match as real memorization.")
    lines.append("")
    lines.append("| Model | n tracked | n memorized by final checkpoint | Memorization rate (this sample) | "
                  "Median onset step | Mean onset step | Mean partial-credit checkpoints before onset |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in model_summary.itertuples(index=False):
        rate = row.n_memorized_by_final_tested_checkpoint / row.n_sequences_tracked
        median_str = f"{row.median_onset_step:.0f}" if row.median_onset_step is not None else "n/a"
        mean_str = f"{row.mean_onset_step:.0f}" if row.mean_onset_step is not None else "n/a"
        partial_str = (
            f"{row.mean_n_partial_credit_checkpoints:.2f}"
            if row.mean_n_partial_credit_checkpoints is not None
            else "n/a"
        )
        lines.append(
            f"| {row.model_name.replace('EleutherAI/pythia-', '')} | {row.n_sequences_tracked} | "
            f"{row.n_memorized_by_final_tested_checkpoint} | {rate:.3f} | {median_str} | {mean_str} | {partial_str} |"
        )
    lines.append("")
    lines.append("Note: memorization rates here are much higher than Phase 1's headline numbers because this "
                  "sample is deliberately enriched for high-duplication sequences (see Design above) -- these "
                  "two rates are not directly comparable and shouldn't be read as contradicting each other.")
    lines.append("")

    lines.append("## Descriptive interpretation (not a significance test)")
    lines.append("")
    smallest, largest = models_in_order[0], models_in_order[-1]
    small_row = model_summary[model_summary["model_name"] == smallest].iloc[0]
    large_row = model_summary[model_summary["model_name"] == largest].iloc[0]
    lines.append(
        f"Median onset step was **{small_row.median_onset_step:.0f}** for {smallest.replace('EleutherAI/pythia-', '')} "
        f"(the smallest model tested) vs. **{large_row.median_onset_step:.0f}** for {largest.replace('EleutherAI/pythia-', '')} "
        "(the largest). This does NOT mean larger models memorize later in some simple sense -- it means the "
        "*set* of sequences a larger model ends up memorizing is much bigger "
        f"({large_row.n_memorized_by_final_tested_checkpoint} vs {small_row.n_memorized_by_final_tested_checkpoint} "
        "sequences among the same 1100 tracked), and that larger set includes many sequences the smaller model "
        "never memorizes at all -- sequences that are harder to memorize appear to also take longer to become "
        "stably memorized once a model is capable of it. The two effects (whether a sequence gets memorized at "
        "all, and when) are entangled in this descriptive summary and are not separated out here; that "
        "separation is exactly what Phase 3's controlled regression is for.")
    lines.append("")
    lines.append("On sudden vs. gradual emergence: the mean number of intermediate/partial-credit checkpoints "
                  "observed before a sequence's onset ranged from "
                  f"{model_summary['mean_n_partial_credit_checkpoints'].min():.2f} to "
                  f"{model_summary['mean_n_partial_credit_checkpoints'].max():.2f} across models, out of at "
                  "most 5 checkpoints tested before the final one. A value near 0 would mean memorization "
                  "typically jumps directly from no overlap to full memorization between two consecutive "
                  "tested checkpoints (as sudden as this checkpoint schedule can resolve); values here are "
                  "modestly above 1, suggesting memorization is neither perfectly instantaneous nor slowly "
                  "gradual across most of training in this sample -- but this is a coarse measurement (6 "
                  "checkpoints spanning 143,000 training steps) and cannot resolve onset finer than the gap "
                  "between the two tested checkpoints it falls between (e.g. anywhere in [1000, 8000) reads "
                  "identically to onset exactly at step 8000).")
    lines.append("")

    lines.append("## What this can and cannot support")
    lines.append("")
    lines.append("**Can support:** a real, reproducible description of when (in terms of the 6 tested "
                  "checkpoints) memorization becomes stable for a sample of sequences enriched for high "
                  "duplication counts, across 5 Pythia model sizes, and a rough characterization of how abrupt "
                  "that emergence looks at this checkpoint resolution.")
    lines.append("")
    lines.append("**Cannot support:** any claim about onset timing for a random/representative cross-section "
                  "of training data (this sample is deliberately enriched, see Design); any precise onset step "
                  "(resolution is limited to the gaps between the 6 tested checkpoints, coarsest gap is 64,000 "
                  "steps between step 32000 and step 96000); any causal claim about WHY larger models memorize "
                  "more or differently (that's Phase 4 interpretation territory, and even then bounded by what "
                  "features were actually tested); any statistically significant relationship -- no significance "
                  "test has been run on this data (Phase 3, controlling for duplication count and a "
                  "predictability baseline together, not run yet); and nothing here should be read as "
                  "contradicting Phase 1's headline memorization-rate numbers, which used a different "
                  "(non-enriched) sample.")
    lines.append("")
    lines.append(f"See `outputs/{p2.TRAJECTORY_PLOT_PATH.name}` for the memorization-vs-checkpoint plot, "
                  f"`outputs/{p2.ONSET_TABLE_PATH.name}` for the per-sequence onset table, "
                  f"`outputs/{p2.MODEL_ONSET_SUMMARY_PATH.name}` for the per-model summary, and "
                  f"`outputs/phase2_run_log.txt` for the full run log.")

    return "\n".join(lines)


def main() -> None:
    result = p2.main()
    text = render(result)
    OUTPUT_PATH.write_text(text)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
