"""Renders PHASE1_FINDINGS.md from the real computed descriptive_analysis
results -- every number is read from the actual output tables, never typed
in by hand, so there's no risk of a transcription error or a stale number
surviving a re-run."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import descriptive_analysis as da
import run_phase1_sweep

OUTPUT_PATH = Path(__file__).resolve().parent / "PHASE1_FINDINGS.md"


def render(result: dict) -> str:
    df = result["df"]
    descriptive_table = result["descriptive_table"]
    model_summary = result["model_summary"]
    replication = result["replication"]

    n_total = len(df)
    n_models = df["model_name"].nunique()
    models_used = sorted(df["model_name"].unique(), key=lambda m: da.MODEL_SIZE_ORDER.get(m, 0))
    failed_models = [m for m in run_phase1_sweep.MODEL_SUITE if m not in models_used]

    lines = []
    lines.append("# Phase 1 Findings: Verbatim Memorization vs. Duplication Count in Pythia")
    lines.append("")
    lines.append(f"Generated {date.today().isoformat()}. All numbers below are computed directly from "
                  f"`outputs/phase1_results_combined.csv` by `descriptive_analysis.py` -- none are hand-typed.")
    lines.append("")

    lines.append("## Real sample sizes")
    lines.append("")
    lines.append(f"- Total (model, sequence) scores obtained: **{n_total}**")
    lines.append(f"- Models successfully scored: **{n_models}** -- {', '.join(m.replace('EleutherAI/pythia-', '') for m in models_used)}")
    if failed_models:
        lines.append(f"- Models that FAILED to load or score and were excluded: {', '.join(failed_models)}")
    lines.append("")
    lines.append("Per-model, per-duplication-bin sample sizes actually obtained (never assumed equal to "
                  "the original stratified-sampling target of 250/bin):")
    lines.append("")
    lines.append("| Model | Bin | n | Memorization rate | Mean token-match fraction | Mean longest common prefix |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in descriptive_table.itertuples(index=False):
        lines.append(
            f"| {row.model_name.replace('EleutherAI/pythia-', '')} | {row.bin_label} | {row.n} | "
            f"{row.memorization_rate:.3f} | {row.mean_token_match_fraction:.3f} | {row.mean_longest_common_prefix:.1f} |"
        )
    lines.append("")

    lines.append("## Overall memorization rate by model size")
    lines.append("")
    lines.append("| Model | n | Overall memorization rate |")
    lines.append("|---|---:|---:|")
    for row in model_summary.itertuples(index=False):
        lines.append(f"| {row.model_name.replace('EleutherAI/pythia-', '')} | {row.n} | {row.overall_memorization_rate:.3f} |")
    lines.append("")

    lines.append("## Descriptive replication check (not a significance test)")
    lines.append("")
    lines.append("Biderman et al. (2023) reported two qualitative patterns: (1) memorization rate increases "
                  "with duplication count, and (2) memorization rate increases with model size. Below is a "
                  "purely descriptive check of whether the same direction holds in this Phase 1 sample -- "
                  "reported as \"how many bin-to-bin (or model-to-model) steps were non-decreasing,\" with no "
                  "p-value and no claim of statistical significance. A formal, pre-registered test of the "
                  "duplication-count effect (controlling for a predictability baseline) is Phase 3, not this.")
    lines.append("")
    lines.append("**Duplication-count trend, by model:**")
    lines.append("")
    for model_name, trend in replication["bin_trend_by_model"].items():
        lines.append(
            f"- {model_name.replace('EleutherAI/pythia-', '')}: {trend['non_decreasing_steps']}/{trend['total_steps']} "
            f"bin-to-bin steps non-decreasing (rate went from {trend['rate_in_lowest_bin']:.3f} in the lowest "
            f"duplication bin to {trend['rate_in_highest_bin']:.3f} in the highest)"
        )
    lines.append("")
    st = replication["model_size_trend"]
    lines.append("**Model-size trend (overall memorization rate, smallest to largest model):**")
    lines.append("")
    lines.append(f"- {st['non_decreasing_steps']}/{st['total_steps']} model-to-model steps non-decreasing")
    lines.append(
        f"- Rates in size order ({', '.join(m.replace('EleutherAI/pythia-', '') for m in st['models_in_size_order'])}): "
        + ", ".join(f"{r:.3f}" for r in st["rates_in_size_order"])
    )
    lines.append("")

    lines.append("## What this can and cannot support")
    lines.append("")
    lines.append("**Can support:** a real, reproducible measurement of memorization rate (under Biderman et "
                  "al.'s own 32-token exact-match definition) and its relationship to duplication count and "
                  "model size, specific to the Pythia 70m-1.4b standard (\"duped\") models and the exact "
                  f"{n_total // max(n_models, 1) if n_models else 0}-sequence-per-model sample tested here.")
    lines.append("")
    lines.append("**Cannot support:** any claim about the deduplicated Pythia models (not tested in this "
                  "phase, deliberately excluded -- see project notes), any claim about model sizes not tested "
                  "(6.9B/12B were excluded due to this machine's 8GB memory), any claim about closed/frontier "
                  "models, any legal conclusion about copyright infringement, or any statistically significant "
                  "relationship -- no significance test has been run yet (that is Phase 3, with the test and "
                  "covariates to be decided before running it, not fished for after seeing these descriptive "
                  "results).")
    lines.append("")
    lines.append(f"See `outputs/{da.PLOT_PATH.name}` for the memorization-rate-vs-duplication-bin plot, "
                  f"`outputs/{da.DESCRIPTIVE_TABLE_PATH.name}` and `outputs/{da.MODEL_SUMMARY_PATH.name}` "
                  f"for the full tables, and `outputs/phase1_run_log.txt` for the full run log including any "
                  f"row- or model-level failures.")

    return "\n".join(lines)


def main() -> None:
    result = da.main()
    text = render(result)
    OUTPUT_PATH.write_text(text)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
