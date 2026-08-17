"""
Phase 3: the pre-registered statistical test.

Design decided BEFORE fitting (see project write-up / commit history for the
decision, made before this data was inspected for the purpose of choosing a
test):

Logistic regression on Phase 2's full long-format dataset (33,000 rows: 5
models x 6 checkpoints x 1100 sequences):

    exact_match ~ log10(duplicate_count+1) + predictability_score
                  + log10(checkpoint_step+1) + log10(model_size)
                  + log10(checkpoint_step+1):log10(model_size)

The interaction term is the actual test of Phase 2's hypothesis ("does the
training-dynamics/checkpoint effect on memorization differ by model size"),
now properly controlled for duplication count and generic predictability
instead of the raw non-decreasing-steps count Phase 2 reported descriptively.

Standard errors are cluster-robust, clustered on row_index (the training
sequence): each sequence contributes up to 30 rows (5 models x 6
checkpoints), and unmodeled sequence-level effects (some passages are just
intrinsically easier to memorize) would otherwise inflate apparent
significance if treated as independent observations. This is the single
planned test -- no alternative specifications were tried and compared after
seeing results.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import phase2_analysis
import predictability_baseline

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PHASE2_RESULTS_PATH = OUTPUTS_DIR / "phase2_results_combined.csv"
REGRESSION_SUMMARY_PATH = OUTPUTS_DIR / "phase3_regression_summary.txt"
REGRESSION_COEFFICIENTS_PATH = OUTPUTS_DIR / "phase3_regression_coefficients.csv"

MODEL_SIZE_ORDER = phase2_analysis.MODEL_SIZE_ORDER


def build_regression_dataset() -> pd.DataFrame:
    df = pd.read_csv(PHASE2_RESULTS_PATH)
    predictability = predictability_baseline.build_or_load_predictability_baseline()

    merged = df.merge(
        predictability[["row_index", "predictability_score"]], on="row_index", how="left"
    )
    n_missing = merged["predictability_score"].isna().sum()
    if n_missing:
        raise ValueError(f"{n_missing} rows are missing a predictability_score after merge")

    merged["model_size"] = merged["model_name"].map(MODEL_SIZE_ORDER)
    merged["log_duplicate_count"] = np.log10(merged["duplicate_count"] + 1)
    merged["log_checkpoint_step"] = np.log10(merged["checkpoint_step"] + 1)
    merged["log_model_size"] = np.log10(merged["model_size"])
    merged["exact_match_int"] = merged["exact_match"].astype(int)
    return merged


def fit_regression(data: pd.DataFrame):
    formula = (
        "exact_match_int ~ log_duplicate_count + predictability_score "
        "+ log_checkpoint_step * log_model_size"
    )
    model = smf.glm(formula=formula, data=data, family=sm.families.Binomial())
    result = model.fit(cov_type="cluster", cov_kwds={"groups": data["row_index"]})
    return result


def summarize(result, data: pd.DataFrame) -> pd.DataFrame:
    summary_df = pd.DataFrame(
        {
            "coefficient": result.params,
            "cluster_robust_se": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
            "ci_lower_95": result.conf_int()[0],
            "ci_upper_95": result.conf_int()[1],
        }
    )
    summary_df.index.name = "term"
    return summary_df.reset_index()


MARGINAL_EFFECTS_PATH = OUTPUTS_DIR / "phase3_marginal_effects_by_model_size.csv"


def marginal_effect_of_checkpoint_by_model_size(result) -> pd.DataFrame:
    """The fitted model has log_checkpoint_step's main-effect coefficient
    only interpretable at log_model_size=0 (not a real value -- our smallest
    model, 70m, has log10(7e7)=~7.85). The effect that actually matters --
    how much does training progress move memorization log-odds AT EACH
    REAL MODEL SIZE -- is coef_checkpoint + coef_interaction * log_model_size,
    with its standard error computed via the delta method from the fitted
    cluster-robust covariance matrix (not just eyeballing the raw
    coefficients, which would be a mis-specified interpretation)."""
    b_checkpoint = result.params["log_checkpoint_step"]
    b_interaction = result.params["log_checkpoint_step:log_model_size"]
    cov = result.cov_params()
    var_checkpoint = cov.loc["log_checkpoint_step", "log_checkpoint_step"]
    var_interaction = cov.loc["log_checkpoint_step:log_model_size", "log_checkpoint_step:log_model_size"]
    cov_checkpoint_interaction = cov.loc["log_checkpoint_step", "log_checkpoint_step:log_model_size"]

    rows = []
    for model_name, size in MODEL_SIZE_ORDER.items():
        x = np.log10(size)
        marginal = b_checkpoint + b_interaction * x
        var_marginal = var_checkpoint + (x**2) * var_interaction + 2 * x * cov_checkpoint_interaction
        se_marginal = np.sqrt(var_marginal)
        z = marginal / se_marginal
        from scipy import stats

        p = 2 * (1 - stats.norm.cdf(abs(z)))
        rows.append(
            {
                "model_name": model_name,
                "model_size": size,
                "marginal_effect_log_odds_per_log10_step": marginal,
                "se": se_marginal,
                "z": z,
                "p_value": p,
                "ci_lower_95": marginal - 1.96 * se_marginal,
                "ci_upper_95": marginal + 1.96 * se_marginal,
            }
        )
    df = pd.DataFrame(rows).sort_values("model_size")
    return df


def main() -> dict:
    data = build_regression_dataset()
    result = fit_regression(data)
    coefficients = summarize(result, data)
    marginal_effects = marginal_effect_of_checkpoint_by_model_size(result)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    coefficients.to_csv(REGRESSION_COEFFICIENTS_PATH, index=False)
    marginal_effects.to_csv(MARGINAL_EFFECTS_PATH, index=False)
    with open(REGRESSION_SUMMARY_PATH, "w") as f:
        f.write(str(result.summary()))
        f.write(f"\n\nn_observations = {int(result.nobs)}\n")
        f.write(f"n_clusters (unique sequences) = {data['row_index'].nunique()}\n")
        f.write(f"pseudo_r_squared (McFadden) = {1 - result.llf / result.llnull:.4f}\n")
        f.write("\n\nMarginal effect of log10(checkpoint_step+1) on memorization log-odds, "
                "by real model size (delta-method SE):\n")
        f.write(marginal_effects.to_string(index=False))
        f.write("\n")

    return {"data": data, "result": result, "coefficients": coefficients, "marginal_effects": marginal_effects}


if __name__ == "__main__":
    out = main()
    print(out["coefficients"].to_string(index=False))
    print(f"\nn_observations = {int(out['result'].nobs)}")
    print(f"n_clusters = {out['data']['row_index'].nunique()}")
