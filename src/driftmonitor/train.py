"""Обучение модели CatBoost с кросс-валидацией и подбором гиперпараметров."""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from driftmonitor import config
from driftmonitor.data import clean, feature_matrix, load_raw


def _features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    features, target = feature_matrix(df)
    return features, target.to_numpy()


def _fit_fold(
    features: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    params: dict[str, Any],
) -> np.ndarray:
    train_pool = Pool(
        features.iloc[train_idx], y[train_idx], cat_features=config.CATEGORICAL_FEATURES
    )
    model = CatBoostClassifier(**params)
    model.fit(train_pool)
    val_pool = Pool(features.iloc[val_idx], cat_features=config.CATEGORICAL_FEATURES)
    return model.predict_proba(val_pool)[:, 1]


def _cv_proba(
    features: pd.DataFrame,
    y: np.ndarray,
    params: dict[str, Any],
    folds: int = 3,
    random_state: int = config.RANDOM_STATE,
) -> np.ndarray:
    proba = np.zeros(len(y), dtype=float)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    for train_idx, val_idx in cv.split(features, y):
        proba[val_idx] = _fit_fold(features, y, train_idx, val_idx, params)
    return proba


def _metrics_from_proba(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def cross_validate(df: pd.DataFrame, params: dict[str, Any] | None = None) -> dict[str, float]:
    """Запускает стратифицированную кросс-валидацию CatBoost и возвращает метрики."""
    features, y = _features_and_target(df)
    proba = _cv_proba(features, y, params or config.CATBOOST_PARAMS, folds=config.CV_FOLDS)
    return _metrics_from_proba(y, proba)


def tune(df: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Перебор небольшой сетки параметров CatBoost на подвыборке с 3-кратной CV."""
    from sklearn.model_selection import ParameterGrid

    tune_df = df.sample(n=min(config.TUNE_SUBSAMPLE, len(df)), random_state=config.RANDOM_STATE)
    features, y = _features_and_target(tune_df)
    grid = list(ParameterGrid(config.CATBOOST_GRID))
    results: list[dict[str, Any]] = []
    best_score = -1.0
    best_params = config.CATBOOST_PARAMS.copy()

    for i, params in enumerate(grid, 1):
        fit_params = config.CATBOOST_PARAMS | params | {"iterations": config.TUNE_ITERATIONS}
        proba = _cv_proba(features, y, fit_params, folds=3)
        auc = float(roc_auc_score(y, proba))
        results.append({"params": params, "roc_auc": auc})
        print(f"[tune {i}/{len(grid)}] {params} -> AUC={auc:.4f}", flush=True)
        if auc > best_score:
            best_score = auc
            best_params = config.CATBOOST_PARAMS | params
    results.sort(key=lambda r: r["roc_auc"], reverse=True)
    return best_params, results


def train_final(
    df: pd.DataFrame, params: dict[str, Any]
) -> tuple[CatBoostClassifier, dict[str, float]]:
    """Обучает финальную модель на train/test-разбиении и оценивает на отложенном тесте."""
    train_df, test_df = train_test_split(
        df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=df["income"]
    )
    train_pool = Pool(*_features_and_target(train_df), cat_features=config.CATEGORICAL_FEATURES)
    test_features, test_y = _features_and_target(test_df)
    test_pool = Pool(test_features, cat_features=config.CATEGORICAL_FEATURES)

    model = CatBoostClassifier(**params)
    model.fit(train_pool)

    proba = model.predict_proba(test_pool)[:, 1]
    metrics = _metrics_from_proba(test_y, proba)
    metrics["n_trees"] = int(model.tree_count_)
    return model, metrics


def save_model(model: CatBoostClassifier) -> None:
    config.PATHS.model_file.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(config.PATHS.model_file))


def load_model() -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(str(config.PATHS.model_file))
    return model


def main() -> None:
    t0 = time.time()
    df = clean(load_raw())

    cv_metrics = cross_validate(df)
    print("CV metrics:", json.dumps(cv_metrics, indent=2), flush=True)

    best_params, tune_results = tune(df)
    print("Best params:", best_params, flush=True)

    model, holdout_metrics = train_final(df, best_params)
    save_model(model)

    summary = {
        "cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "best_params": best_params,
        "tuning_top5": tune_results[:5],
        "n_rows": len(df),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = config.ARTIFACTS_DIR / "training_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("Training done in", summary["elapsed_sec"], "s", flush=True)


if __name__ == "__main__":
    main()
