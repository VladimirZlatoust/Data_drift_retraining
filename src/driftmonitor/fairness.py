"""Fairness-метрики, вычисляемые вручную для защищённого признака (sex).

В Evidently 0.7 убрали отдельную метрику fairness, поэтому мы считаем
стандартные для отрасли метрики справедливости бинарной классификации напрямую:

* selection rate по группам (вероятность положительного решения модели)
* disparate impact (минимальное отношение selection rate)
* statistical parity difference
* equal opportunity difference (разрыв TPR)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftmonitor import config


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    )
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fairness_metrics(y_true: np.ndarray, y_pred: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    """Считает fairness-метрики между двумя группами, заданными маской `group`.

    `group` — булева маска: True для привилегированной группы
    (config.FAIRNESS_POSITIVE) и False для непривилегированной.
    """
    priv = group.astype(bool)
    unpriv = ~priv

    def selection_rate(mask: np.ndarray) -> float:
        if sum(mask) == 0:
            return float("nan")
        return float(y_pred[mask].mean())

    def tpr(mask: np.ndarray) -> float:
        pos = y_true[mask] == 1
        if sum(pos) == 0:
            return float("nan")
        return float(y_pred[mask][pos].mean())

    sr_priv = selection_rate(priv)
    sr_unpriv = selection_rate(unpriv)
    disparate_impact = (sr_unpriv / sr_priv) if sr_priv > 0 else float("nan")
    spd = sr_unpriv - sr_priv
    tpr_priv = tpr(priv)
    tpr_unpriv = tpr(unpriv)
    eod = tpr_unpriv - tpr_priv

    metrics = {
        "selection_rate_privileged": round(sr_priv, 5),
        "selection_rate_unprivileged": round(sr_unpriv, 5),
        "disparate_impact": round(disparate_impact, 5),
        "statistical_parity_difference": round(spd, 5),
        "equal_opportunity_difference": round(eod, 5),
        "tpr_privileged": round(tpr_priv, 5),
        "tpr_unprivileged": round(tpr_unpriv, 5),
        "n_privileged": int(priv.sum()),
        "n_unprivileged": int(unpriv.sum()),
    }
    return metrics


def evaluate_fairness(df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, Any]:
    """Считает fairness-метрики для колонки `sex` датафрейма."""
    group = (df[config.FAIRNESS_COL] == config.FAIRNESS_POSITIVE).to_numpy()
    return fairness_metrics(df[config.TARGET_COL].to_numpy(), y_pred, group)


def fairness_summary(summary: dict[str, Any]) -> str:
    """Человекочитаемый вердикт по fairness."""
    di = summary["disparate_impact"]
    verdict = "unknown"
    if isinstance(di, float) and not np.isnan(di):
        verdict = "ok" if di >= config.ALERT_FAIRNESS_IMPACT_RATIO else "biased"
    return f"disparate_impact={summary['disparate_impact']} -> {verdict}"
