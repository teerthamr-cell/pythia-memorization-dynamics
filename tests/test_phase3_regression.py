import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import phase3_regression as p3


def _fit_toy_model():
    rng = np.random.default_rng(0)
    n = 2000
    log_checkpoint = rng.uniform(0, 5, n)
    log_size = rng.uniform(7, 9, n)
    log_dup = rng.uniform(0, 4, n)
    predictability = rng.uniform(0, 1, n)
    row_index = rng.integers(0, 200, n)

    logit = (
        -1
        + 1.5 * log_dup
        - 1.0 * predictability
        - 2.0 * log_checkpoint
        - 0.5 * log_size
        + 0.3 * log_checkpoint * log_size
    )
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < prob).astype(int)

    data = pd.DataFrame(
        {
            "exact_match_int": y,
            "log_duplicate_count": log_dup,
            "predictability_score": predictability,
            "log_checkpoint_step": log_checkpoint,
            "log_model_size": log_size,
            "row_index": row_index,
        }
    )
    formula = (
        "exact_match_int ~ log_duplicate_count + predictability_score "
        "+ log_checkpoint_step * log_model_size"
    )
    model = smf.glm(formula=formula, data=data, family=sm.families.Binomial())
    result = model.fit(cov_type="cluster", cov_kwds={"groups": data["row_index"]})
    return result


@pytest.fixture(scope="module")
def toy_result():
    return _fit_toy_model()


def test_marginal_effect_matches_manual_computation(toy_result, monkeypatch):
    # Use a small fixed set of "model sizes" instead of the real 5-model dict
    monkeypatch.setattr(p3, "MODEL_SIZE_ORDER", {"tiny": 10**7.5, "big": 10**8.5})

    df = p3.marginal_effect_of_checkpoint_by_model_size(toy_result)

    b_checkpoint = toy_result.params["log_checkpoint_step"]
    b_interaction = toy_result.params["log_checkpoint_step:log_model_size"]

    for _, row in df.iterrows():
        x = np.log10(row["model_size"])
        expected = b_checkpoint + b_interaction * x
        assert row["marginal_effect_log_odds_per_log10_step"] == pytest.approx(expected, abs=1e-9)


def test_marginal_effect_se_matches_delta_method_manual_formula(toy_result, monkeypatch):
    monkeypatch.setattr(p3, "MODEL_SIZE_ORDER", {"tiny": 10**7.5, "big": 10**8.5})
    df = p3.marginal_effect_of_checkpoint_by_model_size(toy_result)

    cov = toy_result.cov_params()
    var_b = cov.loc["log_checkpoint_step", "log_checkpoint_step"]
    var_i = cov.loc["log_checkpoint_step:log_model_size", "log_checkpoint_step:log_model_size"]
    cov_bi = cov.loc["log_checkpoint_step", "log_checkpoint_step:log_model_size"]

    for _, row in df.iterrows():
        x = np.log10(row["model_size"])
        expected_var = var_b + (x**2) * var_i + 2 * x * cov_bi
        expected_se = np.sqrt(expected_var)
        assert row["se"] == pytest.approx(expected_se, rel=1e-6)


def test_marginal_effect_ci_contains_point_estimate(toy_result, monkeypatch):
    monkeypatch.setattr(p3, "MODEL_SIZE_ORDER", {"tiny": 10**7.5, "big": 10**8.5})
    df = p3.marginal_effect_of_checkpoint_by_model_size(toy_result)
    for _, row in df.iterrows():
        assert row["ci_lower_95"] < row["marginal_effect_log_odds_per_log10_step"] < row["ci_upper_95"]


def test_marginal_effect_recovers_known_positive_interaction_direction(toy_result, monkeypatch):
    # The toy data was generated with a positive interaction coefficient
    # (0.3), so the marginal effect of checkpoint should be larger (more
    # positive / less negative) for the bigger simulated model size.
    monkeypatch.setattr(p3, "MODEL_SIZE_ORDER", {"tiny": 10**7.5, "big": 10**8.5})
    df = p3.marginal_effect_of_checkpoint_by_model_size(toy_result).set_index("model_name")
    assert df.loc["big", "marginal_effect_log_odds_per_log10_step"] > df.loc["tiny", "marginal_effect_log_odds_per_log10_step"]
