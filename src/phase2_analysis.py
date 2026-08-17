"""
Phase 2 descriptive layer: does memorization emerge suddenly or gradually
during training, and does onset timing shift with model size? Purely
descriptive -- no significance claims (Phase 3's job, and Phase 3 tests the
finding produced here, not a re-derivation of it).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PHASE2_RESULTS_PATH = OUTPUTS_DIR / "phase2_results_combined.csv"
ONSET_TABLE_PATH = OUTPUTS_DIR / "phase2_onset_table.csv"
MODEL_ONSET_SUMMARY_PATH = OUTPUTS_DIR / "phase2_model_onset_summary.csv"
TRAJECTORY_PLOT_PATH = OUTPUTS_DIR / "phase2_memorization_vs_checkpoint.png"

MODEL_SIZE_ORDER = {
    "EleutherAI/pythia-70m": 70e6,
    "EleutherAI/pythia-160m": 160e6,
    "EleutherAI/pythia-410m": 410e6,
    "EleutherAI/pythia-1b": 1e9,
    "EleutherAI/pythia-1.4b": 1.4e9,
}


def compute_onset_step(trajectory: list[tuple[int, bool]]) -> int | None:
    """trajectory: [(checkpoint_step, exact_match), ...] for ONE (model,
    sequence) pair, in any order. Onset = the earliest checkpoint step at
    which exact_match is True AND stays True at every later tested
    checkpoint (guards against crediting a one-off spurious exact match as
    'onset' when the model wasn't actually stably memorizing yet). Returns
    None if the sequence is never memorized, or is not memorized at the
    final (latest) tested checkpoint."""
    if not trajectory:
        return None
    ordered = sorted(trajectory, key=lambda t: t[0])
    steps = [s for s, _ in ordered]
    matches = [m for _, m in ordered]

    if not matches[-1]:
        return None  # not memorized by the final tested checkpoint

    # Walk backward from the end; the onset is the earliest point in the
    # unbroken run of True's ending at the last checkpoint.
    onset_index = len(matches) - 1
    for i in range(len(matches) - 2, -1, -1):
        if matches[i]:
            onset_index = i
        else:
            break
    return steps[onset_index]


def count_partial_credit_checkpoints_before_onset(
    trajectory: list[tuple[int, float]], onset_step: int
) -> int:
    """trajectory: [(checkpoint_step, token_match_fraction), ...]. Counts
    checkpoints strictly before onset_step with a score strictly between 0
    and 1 -- a rough 'how gradual was the buildup' indicator. 0 means the
    model jumped straight from no overlap to full memorization between two
    consecutive tested checkpoints (as sudden as our schedule can resolve)."""
    ordered = sorted(trajectory, key=lambda t: t[0])
    return sum(1 for step, score in ordered if step < onset_step and 0 < score < 1)


def load_results() -> pd.DataFrame:
    if not PHASE2_RESULTS_PATH.exists():
        raise FileNotFoundError(f"{PHASE2_RESULTS_PATH} not found -- run run_phase2_sweep.py first")
    df = pd.read_csv(PHASE2_RESULTS_PATH)
    df["model_size"] = df["model_name"].map(MODEL_SIZE_ORDER)
    return df


def compute_onset_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model_name, row_index), group in df.groupby(["model_name", "row_index"]):
        exact_traj = list(zip(group["checkpoint_step"], group["exact_match"]))
        onset = compute_onset_step(exact_traj)
        n_partial = None
        if onset is not None:
            frac_traj = list(zip(group["checkpoint_step"], group["token_match_fraction"]))
            n_partial = count_partial_credit_checkpoints_before_onset(frac_traj, onset)
        rows.append(
            {
                "model_name": model_name,
                "row_index": row_index,
                "duplicate_count": group["duplicate_count"].iloc[0],
                "bin_label": group["bin_label"].iloc[0],
                "n_checkpoints_tested": len(group),
                "onset_step": onset,
                "memorized_by_final_tested_checkpoint": onset is not None,
                "n_partial_credit_checkpoints_before_onset": n_partial,
            }
        )
    return pd.DataFrame(rows)


def compute_model_onset_summary(onset_table: pd.DataFrame) -> pd.DataFrame:
    summary = []
    for model_name, group in onset_table.groupby("model_name"):
        memorized = group[group["memorized_by_final_tested_checkpoint"]]
        summary.append(
            {
                "model_name": model_name,
                "n_sequences_tracked": len(group),
                "n_memorized_by_final_tested_checkpoint": len(memorized),
                "median_onset_step": memorized["onset_step"].median() if len(memorized) else None,
                "mean_onset_step": memorized["onset_step"].mean() if len(memorized) else None,
                "mean_n_partial_credit_checkpoints": (
                    memorized["n_partial_credit_checkpoints_before_onset"].mean() if len(memorized) else None
                ),
            }
        )
    result = pd.DataFrame(summary)
    result["model_size"] = result["model_name"].map(MODEL_SIZE_ORDER)
    return result.sort_values("model_size")


def plot_trajectories(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    for model_name, group in df.groupby("model_name"):
        by_step = group.groupby("checkpoint_step")["exact_match"].mean().sort_index()
        ax.plot(
            by_step.index,
            by_step.values,
            marker="o",
            label=model_name.replace("EleutherAI/pythia-", ""),
        )
    ax.set_xlabel("Training checkpoint (step)")
    ax.set_ylabel("Memorization rate (exact 32-token match)\nover the Phase 2 sample")
    ax.set_title("Phase 2: memorization emergence over training, by model size\n(descriptive only)")
    ax.legend(title="Model size")
    plt.tight_layout()
    fig.savefig(TRAJECTORY_PLOT_PATH, dpi=150)
    plt.close(fig)


def main() -> dict:
    df = load_results()
    onset_table = compute_onset_table(df)
    model_summary = compute_model_onset_summary(onset_table)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    onset_table.to_csv(ONSET_TABLE_PATH, index=False)
    model_summary.to_csv(MODEL_ONSET_SUMMARY_PATH, index=False)
    plot_trajectories(df)

    return {"df": df, "onset_table": onset_table, "model_summary": model_summary}


if __name__ == "__main__":
    result = main()
    print(result["model_summary"].to_string(index=False))
