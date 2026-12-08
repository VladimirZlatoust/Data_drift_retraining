"""Unit tests for the drift monitoring modules (no training required)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from driftmonitor import config
from driftmonitor.fairness import fairness_metrics


@pytest.fixture
def sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "age": rng.normal(38, 12, n),
            "sex": rng.choice(["Male", "Female"], n),
            "income": rng.choice([0, 1], n, p=[0.75, 0.25]),
        }
    )


def test_fairness_metrics_shape() -> None:
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0])
    group = np.array([True, True, False, False, False, False])
    result = fairness_metrics(y_true, y_pred, group)
    for key in [
        "selection_rate_privileged",
        "selection_rate_unprivileged",
        "disparate_impact",
        "statistical_parity_difference",
        "equal_opportunity_difference",
    ]:
        assert key in result


def test_fairness_disparate_impact_equal_selection() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    group = np.array([True, True, False, False])
    result = fairness_metrics(y_true, y_pred, group)
    assert result["disparate_impact"] == pytest.approx(1.0)


def test_config_paths_exist() -> None:
    assert config.PROJECT_ROOT.exists()
    for d in (config.DATA_DIR, config.ARTIFACTS_DIR, config.REPORTS_DIR, config.MODELS_DIR):
        assert d.exists()


def test_feature_columns_defined() -> None:
    assert len(config.NUMERIC_FEATURES) == 6
    assert len(config.CATEGORICAL_FEATURES) == 8
    assert config.POS_LABEL == ">50K"
