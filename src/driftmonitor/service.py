"""FastAPI-сервис, отдающий метрики качества, дрейфа и fairness в Prometheus.

Эндпоинты:
* GET /metrics            формат текстовой экспозиции Prometheus
* GET /health             проверка живучести
* POST /evaluate          запуск свежей оценки Evidently + fairness по запросу
* GET  /report/drift      возврат последнего JSON-отчёта о дрейфе
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, generate_latest

from driftmonitor import config
from driftmonitor.data import load_split
from driftmonitor.evidently_checks import (
    drift_report,
    extract_drifted_columns,
    predict_df,
    quality_report,
)
from driftmonitor.fairness import evaluate_fairness
from driftmonitor.train import load_model

app = FastAPI(title="Drift Monitor", version="0.1.0")

# Метрики Prometheus (gauge)
g_drift_share = Gauge(
    "drift_detected_columns_share", "Share of monitored columns flagged as drifted"
)
g_drift_count = Gauge("drift_detected_columns_count", "Number of drifted columns")
g_target_drift_pvalue = Gauge("target_drift_p_value", "p-value of the target drift test")
g_accuracy = Gauge("model_accuracy", "Model accuracy on the current split")
g_precision = Gauge("model_precision", "Model precision on the current split")
g_recall = Gauge("model_recall", "Model recall on the current split")
g_f1 = Gauge("model_f1", "Model F1 on the current split")
g_roc_auc = Gauge("model_roc_auc", "Model ROC AUC on the current split")
g_disparate_impact = Gauge(
    "fairness_disparate_impact", "Disparate impact (unprivileged/privileged selection rate)"
)
g_selection_rate_priv = Gauge(
    "fairness_selection_rate_privileged", "Selection rate of the privileged group"
)
g_selection_rate_unpriv = Gauge(
    "fairness_selection_rate_unprivileged", "Selection rate of the unprivileged group"
)
g_equal_opportunity_diff = Gauge(
    "fairness_equal_opportunity_difference", "Equal opportunity (TPR) difference"
)
g_last_evaluation = Gauge("last_evaluation_ts", "Unix timestamp of the last evaluation")

# Расширенные метрики для креативного дашборда Grafana
g_total_features = Gauge("drift_monitored_features_total", "Total number of monitored features")
g_pred_pos_rate_cur = Gauge(
    "prediction_positive_rate_current",
    "Share of positive (>50K) model predictions on current split",
)
g_pred_pos_rate_ref = Gauge(
    "prediction_positive_rate_reference",
    "Share of positive (>50K) model predictions on reference split",
)
g_target_pos_rate_cur = Gauge(
    "target_positive_rate_current",
    "Actual share of positive (>50K) class on current split",
)
g_feature_psi = Gauge(
    "feature_psi",
    "Population Stability Index (PSI) per monitored feature",
    ["feature"],
)
g_feature_pvalue = Gauge(
    "feature_drift_pvalue",
    "Evidently drift test p-value (KS / Chi-Square) per monitored feature",
    ["feature"],
)
g_disparate_impact_race = Gauge(
    "fairness_disparate_impact_race",
    "Disparate impact for protected attribute race (Non-White / White)",
)

_latest: dict[str, Any] = {}
_lock = threading.Lock()
_model: CatBoostClassifier | None = None


def _get_model() -> CatBoostClassifier:
    global _model
    if _model is None:
        _model = load_model()
    return _model


def _float(value: Any) -> float:
    if isinstance(value, dict):
        return float(value.get("value", np.nan))
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _quality_dict(metrics: dict[str, Any]) -> dict[str, float]:
    """Сопоставляет ключи-имена метрик Evidently с короткими именами (accuracy, f1, ...)."""
    mapping = {
        "Accuracy": "accuracy",
        "F1Score": "f1",
        "Precision": "precision",
        "Recall": "recall",
        "RocAuc": "roc_auc",
    }
    out: dict[str, float] = {}
    for key, value in metrics.items():
        for prefix, short in mapping.items():
            if key.startswith(prefix):
                out[short] = _float(value)
    return out


def _psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Вычисляет Population Stability Index (PSI) для числового признака."""
    quantiles = np.unique(np.quantile(ref.to_numpy(dtype=float), np.linspace(0.0, 1.0, bins + 1)))
    if len(quantiles) < 3:
        lo = float(min(ref.min(), cur.min()))
        hi = float(max(ref.max(), cur.max())) + 1e-6
        quantiles = np.linspace(lo, hi, bins + 1)
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    ref_share = np.histogram(ref, bins=quantiles)[0] / max(len(ref), 1)
    cur_share = np.histogram(cur, bins=quantiles)[0] / max(len(cur), 1)
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def _psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    """Вычисляет Population Stability Index (PSI) для категориального признака."""
    ref_str = ref.astype(str)
    cur_str = cur.astype(str)
    categories = sorted(set(ref_str).union(set(cur_str)))
    ref_share = ref_str.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    cur_share = cur_str.value_counts(normalize=True).reindex(categories, fill_value=0.0).to_numpy()
    ref_share = np.clip(ref_share, 1e-6, None)
    cur_share = np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def _extract_feature_pvalues(drift_data: dict[str, Any]) -> dict[str, float]:
    """Извлекает p-value теста дрейфа по каждому признаку из отчёта Evidently."""
    pvalues: dict[str, float] = {}
    for name, value in drift_data.get("metrics", {}).items():
        if name.startswith("ValueDrift(column=") and isinstance(value, (int, float)):
            col = name.split("column=")[-1].split(",")[0]
            pvalues[col] = float(value)
    return pvalues


def run_evaluation() -> dict[str, Any]:
    """Запускает полную оценку и записывает результаты в метрики Prometheus."""
    import time

    reference = load_split("reference")
    current = load_split("current")
    model = _get_model()

    drift = drift_report(reference, current)
    drifted = extract_drifted_columns(drift)
    n_cols = len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES)
    drift_share = len(drifted) / n_cols if n_cols else 0.0

    # p-value дрейфа таргета
    from driftmonitor.evidently_checks import target_drift_report

    target_drift = target_drift_report(reference, current)
    target_pvalue = _float(_first_value(target_drift))

    quality = quality_report(reference, current, model)
    q = _quality_dict(quality.get("metrics", {}))

    ref_pred, _ = predict_df(model, reference)
    cur_pred, _ = predict_df(model, current)
    fairness = evaluate_fairness(current, cur_pred)

    # Расширенные метрики для дашборда Grafana: PSI, p-value, prediction drift, race DI
    feature_psi: dict[str, float] = {
        col: round(_psi_numeric(reference[col], current[col]), 5) for col in config.NUMERIC_FEATURES
    }
    feature_psi.update(
        {
            col: round(_psi_categorical(reference[col], current[col]), 5)
            for col in config.CATEGORICAL_FEATURES
        }
    )
    feature_pvalues = _extract_feature_pvalues(drift)
    pred_pos_rate_ref = float(np.mean(ref_pred))
    pred_pos_rate_cur = float(np.mean(cur_pred))
    target_pos_rate_cur = float(current[config.TARGET_COL].mean())

    priv_race = (current["race"].astype(str) == "White").to_numpy()
    sr_race_priv = float(cur_pred[priv_race].mean()) if priv_race.any() else float("nan")
    sr_race_unpriv = float(cur_pred[~priv_race].mean()) if (~priv_race).any() else float("nan")
    di_race = (
        round(sr_race_unpriv / sr_race_priv, 5)
        if np.isfinite(sr_race_priv) and sr_race_priv > 0
        else 0.0
    )

    result = {
        "drifted_columns": drifted,
        "drift_share": drift_share,
        "target_drift_pvalue": target_pvalue,
        "quality": q,
        "fairness": fairness,
        "fairness_disparate_impact_race": di_race,
        "prediction_positive_rate_reference": round(pred_pos_rate_ref, 5),
        "prediction_positive_rate_current": round(pred_pos_rate_cur, 5),
        "feature_psi": feature_psi,
        "feature_pvalues": feature_pvalues,
        "timestamp": time.time(),
    }

    g_drift_count.set(len(drifted))
    g_drift_share.set(drift_share)
    g_total_features.set(n_cols)
    g_target_drift_pvalue.set(target_pvalue if np.isfinite(target_pvalue) else 0.0)

    def qget(key: str) -> float:
        return q.get(key, float("nan"))

    g_accuracy.set(qget("accuracy") if np.isfinite(qget("accuracy")) else 0.0)
    g_precision.set(qget("precision") if np.isfinite(qget("precision")) else 0.0)
    g_recall.set(qget("recall") if np.isfinite(qget("recall")) else 0.0)
    g_f1.set(qget("f1") if np.isfinite(qget("f1")) else 0.0)
    g_roc_auc.set(qget("roc_auc") if np.isfinite(qget("roc_auc")) else 0.0)
    g_disparate_impact.set(fairness["disparate_impact"])
    g_selection_rate_priv.set(fairness["selection_rate_privileged"])
    g_selection_rate_unpriv.set(fairness["selection_rate_unprivileged"])
    g_equal_opportunity_diff.set(fairness["equal_opportunity_difference"])
    g_disparate_impact_race.set(di_race)
    g_pred_pos_rate_ref.set(pred_pos_rate_ref)
    g_pred_pos_rate_cur.set(pred_pos_rate_cur)
    g_target_pos_rate_cur.set(target_pos_rate_cur)
    for col, psi_val in feature_psi.items():
        g_feature_psi.labels(feature=col).set(psi_val)
    for col, p_val in feature_pvalues.items():
        g_feature_pvalue.labels(feature=col).set(p_val)
    g_last_evaluation.set_to_current_time()

    global _latest
    _latest = result
    return result


def _first_value(data: dict[str, Any]) -> Any:
    for v in data.get("metrics", {}).values():
        return v
    return None


@app.on_event("startup")
def _startup() -> None:
    try:
        run_evaluation()
    except Exception as exc:  # pragma: no cover
        print(f"[startup] evaluation failed: {exc}", flush=True)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Any:
    return __import__("fastapi.responses", fromlist=["Response"]).Response(
        content=generate_latest(), media_type=CONTENT_TYPE_LATEST
    )


@app.post("/evaluate")
def evaluate() -> dict[str, Any]:
    return run_evaluation()


@app.get("/report/drift")
def get_drift_report() -> dict[str, Any]:
    with _lock:
        return _latest


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=config.PROMETHEUS_PORT)


if __name__ == "__main__":
    main()
