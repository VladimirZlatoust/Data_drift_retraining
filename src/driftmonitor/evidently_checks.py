"""Отчёты Evidently: дрейф данных, дрейф таргета и качество модели.

Построены на API Evidently 0.7 (`Report`, `DataDriftPreset`, `ValueDrift`,
`DriftedColumnsCount`, метрики классификации).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import (
    Accuracy,
    DriftedColumnsCount,
    F1Score,
    Precision,
    Recall,
    RocAuc,
    ValueDrift,
)
from evidently.presets import DataDriftPreset

from driftmonitor import config
from driftmonitor.data import feature_matrix


def data_definition() -> DataDefinition:
    """Строит общее описание данных Evidently (без колонок прогноза)."""
    return DataDefinition(
        numerical_columns=list(config.NUMERIC_FEATURES),
        categorical_columns=list(config.CATEGORICAL_FEATURES),
    )


def predict_df(model: CatBoostClassifier, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (метки прогноза, вероятности положительного класса) для датафрейма."""
    features, _ = feature_matrix(df)
    pool = Pool(features, cat_features=config.CATEGORICAL_FEATURES)
    proba = model.predict_proba(pool)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    """Запускает отчёт Evidently о дрейфе данных и возвращает машиночитаемый снапшот.

    Числовые колонки проверяются тестом Колмогорова-Смирнова (p-value),
    категориальные — тестом хи-квадрат (p-value); колонка помечается как
    дрейфующая, если её p-value опускается ниже 0.05.
    """
    cols = columns or (list(config.NUMERIC_FEATURES) + list(config.CATEGORICAL_FEATURES))
    report = Report(
        metrics=[
            DataDriftPreset(
                columns=cols,
                num_method="ks",
                cat_method="chisquare",
                num_threshold=0.05,
                cat_threshold=0.05,
            ),
            DriftedColumnsCount(),
        ]
    )
    snapshot = report.run(current, reference)
    return _snapshot_to_dict(snapshot)


def target_drift_report(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, Any]:
    """Детектирует дрейф распределения таргета."""
    report = Report(metrics=[ValueDrift(column=config.TARGET_COL)])
    snapshot = report.run(current, reference)
    return _snapshot_to_dict(snapshot)


def quality_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model: CatBoostClassifier,
) -> dict[str, Any]:
    """Метрики качества модели на текущей выборке против эталонной."""
    ref_pred, ref_proba = predict_df(model, reference)
    cur_pred, cur_proba = predict_df(model, current)

    ref_with_pred = reference.copy()
    ref_with_pred["prediction"] = ref_pred
    ref_with_pred["prediction_proba"] = ref_proba
    cur_with_pred = current.copy()
    cur_with_pred["prediction"] = cur_pred
    cur_with_pred["prediction_proba"] = cur_proba

    dd = data_definition()
    dd.classification = [
        BinaryClassification(
            target=config.TARGET_COL,
            prediction_labels="prediction",
            prediction_probas="prediction_proba",
            pos_label=1,
        )
    ]
    ref_ds = Dataset.from_pandas(ref_with_pred, data_definition=dd)
    cur_ds = Dataset.from_pandas(cur_with_pred, data_definition=dd)

    report = Report(metrics=[Accuracy(), F1Score(), Precision(), Recall(), RocAuc()])
    snapshot = report.run(cur_ds, ref_ds)
    return _snapshot_to_dict(snapshot)


def _snapshot_to_dict(snapshot: Any) -> dict[str, Any]:
    """Нормализует снапшот Evidently в {имя_метрики: значение}."""
    raw = snapshot.dict()
    metrics = {}
    for m in raw.get("metrics", []):
        name = m.get("metric_name", m.get("id", "unknown"))
        value = m.get("value")
        metrics[name] = value
    return {"metrics": metrics, "raw": raw}


def extract_drifted_columns(drift_data: dict[str, Any]) -> list[str]:
    """Возвращает список колонок, помеченных отчётом как дрейфующие."""
    drifted: list[str] = []
    for name, value in drift_data.get("metrics", {}).items():
        if name.startswith("ValueDrift") and isinstance(value, (int, float)) and value < 0.05:
            col = name.split("column=")[-1].split(",")[0]
            drifted.append(col)
    return drifted


def save_report(data: dict[str, Any], name: str) -> None:
    out = config.REPORTS_DIR / f"{name}.json"
    out.write_text(json.dumps(data.get("metrics", data), indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    from driftmonitor.data import load_split
    from driftmonitor.train import load_model

    ref = load_split("reference")
    cur = load_split("current")
    model = load_model()

    drift = drift_report(ref, cur)
    save_report(drift, "drift_report")
    target = target_drift_report(ref, cur)
    save_report(target, "target_drift_report")
    quality = quality_report(ref, cur, model)
    save_report(quality, "quality_report")

    print("drifted columns:", extract_drifted_columns(drift))
    print("target drift p-value:", target["metrics"])
    print("quality:", quality["metrics"])
