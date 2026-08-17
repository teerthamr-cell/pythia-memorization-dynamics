"""
Phase 1 descriptive layer -- purely descriptive. No hypothesis tests, no
p-values, nothing here is ever called "significant" (that's Phase 3's job,
with tests and covariates decided in advance). This module answers two
descriptive questions:

1. Does memorization rate increase with duplication-count bin, for each
   model size? (qualitative replication check against Biderman et al. 2023)
2. Does memorization rate increase with model size? (the paper's other
   headline finding, e.g. "Pythia-12B memorizes ~5x as many sequences as
   Pythia-70M")

Every number in the output tables is a real aggregate over the actual
(model, sequence) scores obtained -- real n is reported alongside every rate,
never assumed to equal the original sampling target.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sampling

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
COMBINED_RESULTS_PATH = OUTPUTS_DIR / "phase1_results_combined.csv"
DESCRIPTIVE_TABLE_PATH = OUTPUTS_DIR / "phase1_descriptive_table.csv"
MODEL_SUMMARY_PATH = OUTPUTS_DIR / "phase1_model_summary.csv"
PLOT_PATH = OUTPUTS_DIR / "phase1_memorization_vs_duplication.png"

BIN_ORDER = [sampling.bin_label(*b) for b in sampling.DUP_COUNT_BINS]

# Rough parameter counts, for ordering models on plots/tables by size, not
# for any computation -- these are the well-known published Pythia sizes.
MODEL_SIZE_ORDER = {
    "EleutherAI/pythia-70m": 70e6,
    "EleutherAI/pythia-160m": 160e6,
    "EleutherAI/pythia-410m": 410e6,
    "EleutherAI/pythia-1b": 1e9,
    "EleutherAI/pythia-1.4b": 1.4e9,
}


def load_results() -> pd.DataFrame:
    if not COMBINED_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{COMBINED_RESULTS_PATH} not found -- run run_phase1_sweep.py first"
        )
    df = pd.read_csv(COMBINED_RESULTS_PATH)
    df["bin_label"] = pd.Categorical(df["bin_label"], categories=BIN_ORDER, ordered=True)
    df["model_size"] = df["model_name"].map(MODEL_SIZE_ORDER)
    return df


def compute_descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["model_name", "bin_label"], observed=True)
        .agg(
            n=("exact_match", "size"),
            memorization_rate=("exact_match", "mean"),
            mean_token_match_fraction=("token_match_fraction", "mean"),
            mean_longest_common_prefix=("longest_common_prefix", "mean"),
        )
        .reset_index()
    )
    grouped["model_size"] = grouped["model_name"].map(MODEL_SIZE_ORDER)
    grouped = grouped.sort_values(["model_size", "bin_label"])
    return grouped


def compute_model_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("model_name", observed=True)
        .agg(
            n=("exact_match", "size"),
            overall_memorization_rate=("exact_match", "mean"),
            mean_token_match_fraction=("token_match_fraction", "mean"),
        )
        .reset_index()
    )
    summary["model_size"] = summary["model_name"].map(MODEL_SIZE_ORDER)
    summary = summary.sort_values("model_size")
    return summary


def plot_memorization_vs_duplication(descriptive_table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for model_name, group in descriptive_table.groupby("model_name"):
        group = group.sort_values("bin_label")
        ax.plot(
            group["bin_label"].astype(str),
            group["memorization_rate"],
            marker="o",
            label=model_name.replace("EleutherAI/pythia-", ""),
        )
    ax.set_xlabel("Duplication-count bin")
    ax.set_ylabel("Memorization rate (exact 32-token match)")
    ax.set_title("Phase 1: memorization rate vs. duplication count, by model size\n(descriptive only)")
    ax.legend(title="Model size")
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


def qualitative_replication_check(descriptive_table: pd.DataFrame, model_summary: pd.DataFrame) -> dict:
    """Descriptive-only check of the two published qualitative patterns.
    No p-values or significance claims -- just whether the direction of the
    real, observed trend matches what Biderman et al. 2023 reported."""
    bin_trend_by_model = {}
    for model_name, group in descriptive_table.groupby("model_name"):
        group = group.sort_values("bin_label")
        rates = group["memorization_rate"].tolist()
        # "monotonic-ish": count how many consecutive bin-to-bin steps are non-decreasing
        steps = [rates[i + 1] >= rates[i] for i in range(len(rates) - 1)]
        bin_trend_by_model[model_name] = {
            "n_bins": len(rates),
            "non_decreasing_steps": sum(steps),
            "total_steps": len(steps),
            "rate_in_lowest_bin": rates[0] if rates else None,
            "rate_in_highest_bin": rates[-1] if rates else None,
        }

    size_sorted = model_summary.sort_values("model_size")
    size_rates = size_sorted["overall_memorization_rate"].tolist()
    size_steps = [size_rates[i + 1] >= size_rates[i] for i in range(len(size_rates) - 1)]

    return {
        "bin_trend_by_model": bin_trend_by_model,
        "model_size_trend": {
            "models_in_size_order": size_sorted["model_name"].tolist(),
            "rates_in_size_order": size_rates,
            "non_decreasing_steps": sum(size_steps),
            "total_steps": len(size_steps),
        },
    }


def main() -> dict:
    df = load_results()
    descriptive_table = compute_descriptive_table(df)
    model_summary = compute_model_summary(df)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    descriptive_table.to_csv(DESCRIPTIVE_TABLE_PATH, index=False)
    model_summary.to_csv(MODEL_SUMMARY_PATH, index=False)
    plot_memorization_vs_duplication(descriptive_table)

    replication = qualitative_replication_check(descriptive_table, model_summary)
    return {
        "df": df,
        "descriptive_table": descriptive_table,
        "model_summary": model_summary,
        "replication": replication,
    }


if __name__ == "__main__":
    result = main()
    print(result["model_summary"].to_string(index=False))
    print()
    print(result["descriptive_table"].to_string(index=False))
