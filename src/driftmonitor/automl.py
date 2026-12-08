"""AutoML-переобучение на новых данных с помощью PyCaret.

Модуль решает задачу: на «новых» (сдвинутых) данных
запускается автоматический отбор и обучение на пяти алгоритмах
(Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost) с
кросс-валидацией и выбором лучшей модели по заданной метрике.

Ключевая особенность: сравнение алгоритмов ведётся не по точечной оценке,
а по интервальной (бутстрэп-доверительные интервалы на отложенной выборке),
что делает вывод статистически значимым. Дополнительно считается парный
бутстрэп-тест значимости разницы AUC между лучшей новой моделью (B) и
базовой моделью (A).
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from typing import Any

# Один поток OpenMP: предотвращает access violation в LightGBM при
# одновременной загрузке CatBoost/XGBoost/LightGBM в одном процессе.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from driftmonitor import config

# MLflow настраиваем на локальное SQLite-хранилище (поддерживает и трекинг, и Registry).
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{config.MLFLOW_DB.as_posix()}")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

# Пять (и более) алгоритмов AutoML в терминах идентификаторов PyCaret.
AUTOML_ALGORITHMS = ["lr", "rf", "xgboost", "lightgbm", "catboost"]

# Человекочитаемые имена алгоритмов для отчётов и презентации.
ALGO_NAMES = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}


@dataclass
class IntervalEstimate:
    """Интервальная (бутстрэп) оценка качества одной модели."""

    model: str
    metric: str
    mean: float
    ci_low: float
    ci_high: float
    values: list[float] = field(default_factory=list, repr=False)


def _bootstrap_metric(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric: str,
    n_boot: int = 1000,
    seed: int = config.RANDOM_STATE,
) -> IntervalEstimate:
    """Строит бутстрэп-доверительный интервал для метрики качества.

    Для каждой из `n_boot` ресэмпл-выборок с возвращением считается метрика
    (AUC / Accuracy / F1). Итоговая оценка — среднее, интервал — 2.5/97.5
    процентили. Это и есть интервальная, статистически значимая оценка.
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    rng = np.random.default_rng(seed)
    n = len(y_true)
    values: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = (proba[idx] >= 0.5).astype(int)
        # пропускаем вырожденные ресэмплы, где AUC не определён
        if metric == "auc":
            if len(np.unique(yt)) < 2:
                continue
            values.append(float(roc_auc_score(yt, proba[idx])))
        elif metric == "accuracy":
            values.append(float(accuracy_score(yt, yp)))
        elif metric == "f1":
            values.append(float(f1_score(yt, yp)))
    arr = np.asarray(values, dtype=float)
    return IntervalEstimate(
        model="",
        metric=metric,
        mean=float(arr.mean()),
        ci_low=float(np.percentile(arr, 2.5)),
        ci_high=float(np.percentile(arr, 97.5)),
        values=values,
    )


def _paired_difference_test(
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    y_true: np.ndarray,
    metric: str = "auc",
    n_boot: int = 1000,
    seed: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Парный бутстрэп-тест значимости разницы метрик между моделями A и B.

    На одних и тех же ресэмплах считаются метрики обеих моделей, берётся
    разница (B - A). Доверительный интервал разницы и двусторонний p-value
    позволяют сделать вывод: значимо ли отличается новая модель от базовой.
    """
    from sklearn.metrics import accuracy_score, roc_auc_score

    rng = np.random.default_rng(seed + 1)
    n = len(y_true)
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if metric == "auc":
            if len(np.unique(yt)) < 2:
                continue
            ma = roc_auc_score(yt, proba_a[idx])
            mb = roc_auc_score(yt, proba_b[idx])
        else:
            pa = (proba_a[idx] >= 0.5).astype(int)
            pb = (proba_b[idx] >= 0.5).astype(int)
            ma = accuracy_score(yt, pa)
            mb = accuracy_score(yt, pb)
        diffs.append(float(mb - ma))
    arr = np.asarray(diffs, dtype=float)
    # двусторонний p-value: доля ресэмплов с противоположным нулю знаком разницы
    p_value = float(2.0 * min((arr <= 0).mean(), (arr >= 0).mean()))
    p_value = min(max(p_value, 0.0), 1.0)
    ci_low = float(np.percentile(arr, 2.5))
    ci_high = float(np.percentile(arr, 97.5))
    return {
        "mean_diff": float(arr.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "significant": bool(p_value < 0.05 and (ci_low > 0 or ci_high < 0)),
    }


def _proba_from_pycaret(exp: Any, model: Any, df: pd.DataFrame) -> np.ndarray:
    """Возвращает вероятности положительного класса модели PyCaret на датафрейме.

    В PyCaret 3.x `prediction_score` — это уверенность в предсказанном классе
    (max(p0, p1)), а не вероятность положительного класса. Поэтому P(positive)
    восстанавливается по метке предсказания и уверенности.
    """
    pred = exp.predict_model(model, data=df)
    score = pred["prediction_score"].to_numpy(dtype=float)
    label = pred["prediction_label"].to_numpy(dtype=int)
    return np.where(label == 1, score, 1.0 - score)


def _patch_mlflow_compat() -> None:
    """Патч совместимости PyCaret 3.3 с MLflow 2.22.

    В MLflow 2.22 `_active_run_stack` стал `ThreadLocalVariable` без метода
    `copy()`, а PyCaret 3.3 обращается с ним как со списком. Заменяем его на
    обычный список в mlflow и в модуле логгера PyCaret (для демо достаточно).
    """
    try:
        import mlflow.tracking.fluent as _fluent

        if not hasattr(_fluent._active_run_stack, "copy"):
            # гибридный объект: одновременно список (API PyCaret) и
            # ThreadLocalVariable-подобный (API mlflow: get/set/...)
            class _CompatRunStack(list):
                def get(self) -> _CompatRunStack:
                    return self

                def set(self, value: Any) -> None:
                    self[:] = list(value)

                def get_all_thread_values(self) -> dict[int, Any]:
                    return {0: self}

            _plain: list[Any] = _CompatRunStack()
            _fluent._active_run_stack = _plain  # type: ignore[assignment]
            import pycaret.loggers.mlflow_logger as _pml

            _pml._active_run_stack = _plain  # type: ignore[assignment]
    except Exception as exc:  # pragma: no cover
        print(f"[automl] mlflow-compat patch skipped: {exc}", flush=True)


def run_automl(
    train_df: pd.DataFrame,
    baseline_proba: np.ndarray | None = None,
    target_col: str = config.TARGET_COL,
    metric: str = "auc",
    test_size: float = 0.25,
    n_boot: int = 1000,
    log_experiment: bool = True,
) -> dict[str, Any]:
    """Запускает PyCaret AutoML и возвращает лучшую модель и интервальные оценки.

    Параметры:
        train_df: «новый» датафрейм с признаками и таргетом.
        baseline_proba: вероятности базовой модели A на отложенной выборке
            (для парного теста значимости; если None — тест пропускается).
        metric: метрика выбора лучшей модели (auc / accuracy / f1).
        test_size: доля отложенной выборки для интервальных оценок.
        n_boot: число бутстрэп-ресэмплов.
        log_experiment: включить автоматический лог PyCaret в MLflow.

    Возвращает словарь с leaderboard, интервальными оценками, лучшей моделью
    и результатом парного теста значимости.
    """
    from sklearn.model_selection import train_test_split

    # ставим патч совместимости MLflow до импорта PyCaret
    _patch_mlflow_compat()
    from pycaret.classification import ClassificationExperiment

    # 1) откладываем стратифицированную тестовую выборку для интервальных оценок
    train_df = train_df.dropna(subset=[target_col]).reset_index(drop=True)
    fit_df, test_df = train_test_split(
        train_df,
        test_size=test_size,
        random_state=config.RANDOM_STATE,
        stratify=train_df[target_col],
    )
    y_test = test_df[target_col].astype(int).to_numpy()

    # 2) настраиваем эксперимент PyCaret с автоматическим логом в MLflow
    exp = ClassificationExperiment()
    exp.setup(
        data=fit_df,
        target=target_col,
        session_id=config.RANDOM_STATE,
        categorical_features=list(config.CATEGORICAL_FEATURES),
        numeric_features=list(config.NUMERIC_FEATURES),
        normalize=False,
        transformation=False,
        log_experiment=log_experiment,
        experiment_name="adult_retrain",
        log_profile=False,
        log_plots=False,
        verbose=False,
        html=False,
    )

    # 3) сравнение моделей с кросс-валидацией — автоматический подбор PyCaret
    sort_metric = {"auc": "AUC", "accuracy": "Accuracy", "f1": "F1"}.get(metric, "AUC")
    best = exp.compare_models(
        include=AUTOML_ALGORITHMS, cross_validation=True, sort=sort_metric, verbose=False
    )
    leaderboard = exp.pull()
    leaderboard_dict = leaderboard.to_dict(orient="records")

    # 4) интервальные (бутстрэп) оценки на отложенной выборке для каждого алгоритма
    interval_rows: list[dict[str, Any]] = []
    proba_by_algo: dict[str, np.ndarray] = {}
    model_objects: dict[str, Any] = {}
    for algo in AUTOML_ALGORITHMS:
        try:
            model_obj = exp.create_model(algo, cross_validation=True, verbose=False)
        except Exception as exc:  # pragma: no cover - сбой одного алгоритма не критичен
            print(f"[automl] алгоритм {algo} пропущен: {exc}", flush=True)
            continue
        model_objects[algo] = model_obj
        proba = _proba_from_pycaret(exp, model_obj, test_df)
        proba_by_algo[algo] = proba
        est = _bootstrap_metric(y_test, proba, metric, n_boot=n_boot)
        interval_rows.append(
            {
                "algorithm_id": algo,
                "algorithm": ALGO_NAMES.get(algo, algo),
                "metric": metric,
                "mean": round(est.mean, 5),
                "ci_low": round(est.ci_low, 5),
                "ci_high": round(est.ci_high, 5),
            }
        )
    interval_rows.sort(key=lambda r: r["mean"], reverse=True)

    # 5) выбор лучшей модели по интервальной оценке (макс. среднее бутстрэп-метрики)
    best_algo = interval_rows[0]["algorithm_id"] if interval_rows else None
    best_name = ALGO_NAMES.get(best_algo, best_algo) if best_algo else str(best)

    # 6) парный тест значимости: лучшая новая модель B против базовой A
    significance: dict[str, Any] = {"performed": False}
    if baseline_proba is not None and best_algo in proba_by_algo:
        best_proba = proba_by_algo[best_algo]
        if len(best_proba) == len(baseline_proba) == len(y_test):
            significance = {
                "performed": True,
                "model_a": "baseline_catboost",
                "model_b": ALGO_NAMES.get(best_algo, best_algo),
                "metric": metric,
                **_paired_difference_test(
                    baseline_proba, best_proba, y_test, metric, n_boot=n_boot
                ),
            }

    # 7) сохраняем лучшую по интервальной оценке модель и артефакты
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = config.MODELS_DIR / "pycaret_best_model"
    best_obj = model_objects.get(best_algo, best) if best_algo else best
    exp.save_model(best_obj, str(best_path))

    result = {
        "metric": metric,
        "leaderboard": leaderboard_dict,
        "interval_estimates": interval_rows,
        "best_model_name": best_name,
        "best_model_algorithm": best_name,
        "significance_test": significance,
        "n_fit": len(fit_df),
        "n_test": len(test_df),
        "n_boot": int(n_boot),
    }
    (config.ARTIFACTS_DIR / "automl_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def main() -> None:
    """CLI-точка входа: переобучение на «новых» (текущих) данных."""
    from driftmonitor.data import load_split

    current = load_split("current")
    print(f"[automl] строк в новых данных: {len(current)}", flush=True)
    result = run_automl(current)
    print(json.dumps(result, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
