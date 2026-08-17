"""
Phase 4: can memorization be predicted from features computable BEFORE
training happens?

Phase 3 established that duplication count and predictability are each
significant predictors in-sample. Phase 4 asks a more concrete, applied
question: if you fit a model on some sequences and models, how well does it
predict memorization for GENUINELY UNSEEN sequences -- the version of this
question that actually matters for privacy-conscious data curation (you'd
want to flag risky examples in a new dataset, not just explain past ones).

Pre-registered design (decided before fitting/evaluating):
- Data: Phase 1's full final-checkpoint results (5 models x 2000 sequences
  = 10,000 rows) -- the original stratified sample across all 8 duplication
  bins, NOT Phase 2/3's enriched 1100-sequence subset, since Phase 4 is
  about predicting for a representative range of duplication levels, not
  just the high-duplication regime Phase 2/3 focused on.
- Features (all computable before/without needing to train the target
  model on this specific data): log10(duplicate_count+1), predictability_score
  (zlib compression ratio, same as Phase 3), log10(model_size).
- Split: sequences (row_index) are split 70/30 train/test, stratified by
  bin_label so both splits have proportional coverage of every duplication
  bin. ALL 5 models' rows for a given sequence go to the same split -- a
  sequence is either "seen" or "unseen", never partially so via a different
  model. random_state=0, fixed and disclosed.
- Model: logistic regression, fit on train only.
- Evaluation on held-out test only: ROC-AUC, accuracy at 0.5, and
  precision-at-top-decile (of test sequences ranked by predicted risk, what
  fraction are actually memorized -- the concrete "if a curator flags the
  riskiest 10%, how many real risks do they catch" statistic).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import phase2_analysis
import predictability_baseline

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PHASE1_RESULTS_PATH = OUTPUTS_DIR / "phase1_results_combined.csv"
PREDICTION_METRICS_PATH = OUTPUTS_DIR / "phase4_prediction_metrics.csv"
PREDICTION_COEFFICIENTS_PATH = OUTPUTS_DIR / "phase4_prediction_coefficients.csv"

MODEL_SIZE_ORDER = phase2_analysis.MODEL_SIZE_ORDER
TEST_FRACTION = 0.30
RANDOM_STATE = 0
TOP_DECILE_FRACTION = 0.10


def build_dataset() -> pd.DataFrame:
    df = pd.read_csv(PHASE1_RESULTS_PATH)
    predictability = predictability_baseline.build_or_load_predictability_baseline_full_phase1()

    merged = df.merge(predictability[["row_index", "predictability_score"]], on="row_index", how="left")
    n_missing = merged["predictability_score"].isna().sum()
    if n_missing:
        raise ValueError(f"{n_missing} rows missing predictability_score after merge")

    merged["model_size"] = merged["model_name"].map(MODEL_SIZE_ORDER)
    merged["log_duplicate_count"] = np.log10(merged["duplicate_count"] + 1)
    merged["log_model_size"] = np.log10(merged["model_size"])
    merged["exact_match_int"] = merged["exact_match"].astype(int)
    return merged


def split_by_sequence(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split at the row_index (sequence) level, stratified by bin_label, so
    a sequence is never split across train and test via different models."""
    sequence_bins = data[["row_index", "bin_label"]].drop_duplicates()
    train_idx, test_idx = train_test_split(
        sequence_bins["row_index"],
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
        stratify=sequence_bins["bin_label"],
    )
    train = data[data["row_index"].isin(train_idx)]
    test = data[data["row_index"].isin(test_idx)]
    return train, test


def fit_and_evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    features = ["log_duplicate_count", "predictability_score", "log_model_size"]
    X_train, y_train = train[features], train["exact_match_int"]
    X_test, y_test = test[features], test["exact_match_int"]

    model = LogisticRegression()
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    auc = roc_auc_score(y_test, test_probs)
    accuracy = accuracy_score(y_test, test_preds)

    n_top_decile = max(1, int(len(test) * TOP_DECILE_FRACTION))
    top_decile_idx = np.argsort(-test_probs)[:n_top_decile]
    precision_at_top_decile = y_test.values[top_decile_idx].mean()
    base_rate = y_test.mean()

    coefficients = pd.DataFrame(
        {"feature": features, "coefficient": model.coef_[0]}
    )
    coefficients.loc[len(coefficients)] = ["intercept", model.intercept_[0]]

    return {
        "model": model,
        "auc": auc,
        "accuracy": accuracy,
        "precision_at_top_decile": precision_at_top_decile,
        "base_rate": base_rate,
        "n_train": len(train),
        "n_test": len(test),
        "n_train_sequences": train["row_index"].nunique(),
        "n_test_sequences": test["row_index"].nunique(),
        "coefficients": coefficients,
    }


def main() -> dict:
    data = build_dataset()
    train, test = split_by_sequence(data)

    # verify no sequence leakage between splits before trusting any result
    overlap = set(train["row_index"]) & set(test["row_index"])
    if overlap:
        raise RuntimeError(f"train/test sequence leakage detected: {len(overlap)} overlapping row_index values")

    result = fit_and_evaluate(train, test)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    result["coefficients"].to_csv(PREDICTION_COEFFICIENTS_PATH, index=False)
    metrics = pd.DataFrame(
        [
            {
                "n_train_observations": result["n_train"],
                "n_test_observations": result["n_test"],
                "n_train_sequences": result["n_train_sequences"],
                "n_test_sequences": result["n_test_sequences"],
                "test_auc": result["auc"],
                "test_accuracy": result["accuracy"],
                "test_base_rate": result["base_rate"],
                "test_precision_at_top_decile": result["precision_at_top_decile"],
            }
        ]
    )
    metrics.to_csv(PREDICTION_METRICS_PATH, index=False)

    return {"data": data, "train": train, "test": test, **result}


if __name__ == "__main__":
    out = main()
    print(f"train: {out['n_train']} obs / {out['n_train_sequences']} sequences")
    print(f"test:  {out['n_test']} obs / {out['n_test_sequences']} sequences")
    print(f"held-out AUC: {out['auc']:.3f}")
    print(f"held-out accuracy: {out['accuracy']:.3f}")
    print(f"base rate (test): {out['base_rate']:.3f}")
    print(f"precision at top decile: {out['precision_at_top_decile']:.3f}")
    print(out["coefficients"].to_string(index=False))
