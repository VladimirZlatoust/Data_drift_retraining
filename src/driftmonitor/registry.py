"""Регистрация лучшей модели в MLflow Model Registry (этап 3 задания).

После AutoML-переобучения лучшая модель (PyCaret) регистрируется в MLflow
Model Registry через python-API. Модели назначается стадия ``Staging``;
после проверки метрик (порог качества) она переводится в ``Production``.
"""

from __future__ import annotations

import json
import os
from typing import Any

import mlflow
import mlflow.pyfunc
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

from driftmonitor import config

# MLflow на локальном SQLite-хранилище (трекинг + Registry).
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{config.MLFLOW_DB.as_posix()}")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# Имя зарегистрированной модели в Registry.
REGISTERED_MODEL_NAME = "adult_income_classifier"

# Порог качества для автоперевода в Production (по ROC AUC).
PROMOTE_AUC_THRESHOLD = 0.85


class _PyCaretWrapper(PythonModel):
    """Обёртка pyfunc, хранящая обученную модель PyCaret внутри себя.

    Модель сериализуется вместе с обёрткой (cloudpickle), поэтому отдельная
    загрузка артефакта не требуется.
    """

    def __init__(self, model: Any = None) -> None:
        self.model = model

    def predict(self, context: Any, model_input: Any, params: dict[str, Any] | None = None) -> Any:
        return self.model.predict(model_input)


def _tracking_uri() -> str:
    return os.environ["MLFLOW_TRACKING_URI"]


def register_best_model(
    model_path: str | None = None,
    metrics: dict[str, float] | None = None,
    name: str = REGISTERED_MODEL_NAME,
) -> dict[str, Any]:
    """Регистрирует лучшую модель в MLflow Registry и ставит стадию Staging.

    Параметры:
        model_path: путь к сохранённой модели PyCaret (без расширения).
        metrics: словарь метрик качества для логирования.
        name: имя модели в Registry.

    Возвращает словарь с run_id, version и стадией.
    """
    model_path = model_path or str(config.MODELS_DIR / "pycaret_best_model")
    metrics = metrics or {}

    # загружаем модель PyCaret и оборачиваем в pyfunc (модель внутри обёртки)
    from pycaret.classification import load_model

    model_obj = load_model(model_path)

    mlflow.set_tracking_uri(_tracking_uri())
    client = MlflowClient()

    # 1) запускаем новый run и логируем pyfunc-модель
    mlflow.set_experiment("adult_registry")
    with mlflow.start_run(run_name="register_best") as run:
        run_id = run.info.run_id
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=_PyCaretWrapper(model_obj),
        )
        # логируем метрики и параметры
        for key, value in metrics.items():
            try:
                mlflow.log_metric(key, float(value))
            except (TypeError, ValueError):
                mlflow.log_param(key, value)
        mlflow.log_param("model_path", model_path)

    model_uri = f"runs:/{run_id}/model"

    # 2) регистрируем версию модели в Registry
    registered = mlflow.register_model(model_uri, name)
    version = registered.version

    # 3) назначаем стадию Staging
    client.transition_model_version_stage(
        name=name, version=version, stage="Staging", archive_existing_versions=False
    )

    result = {
        "registered_model": name,
        "run_id": run_id,
        "version": int(version),
        "stage": "Staging",
        "model_uri": model_uri,
        "metrics": metrics,
    }
    (config.ARTIFACTS_DIR / "registry_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def verify_and_promote(
    name: str = REGISTERED_MODEL_NAME,
    version: int | None = None,
    auc_threshold: float = PROMOTE_AUC_THRESHOLD,
) -> dict[str, Any]:
    """Проверяет метрики версии и переводит её из Staging в Production.

    Если ROC AUC версии не ниже порога — стадия меняется на Production.
    """
    mlflow.set_tracking_uri(_tracking_uri())
    client = MlflowClient()

    if version is None:
        versions = client.search_model_versions(f"name='{name}'")
        # берём последнюю версию
        version = max(int(v.version) for v in versions)

    mv = client.get_model_version(name=name, version=str(version))
    run = client.get_run(mv.run_id)
    auc = float(run.data.metrics.get("roc_auc", run.data.metrics.get("AUC", 0.0)))

    promoted = auc >= auc_threshold
    if promoted:
        client.transition_model_version_stage(
            name=name, version=version, stage="Production", archive_existing_versions=True
        )
    stage = "Production" if promoted else "Staging"

    result = {
        "registered_model": name,
        "version": int(version),
        "roc_auc": auc,
        "threshold": auc_threshold,
        "promoted": promoted,
        "stage": stage,
    }
    (config.ARTIFACTS_DIR / "promotion_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def main() -> None:
    """CLI: регистрация лучшей модели и перевод в Production при успехе."""
    automl_path = config.ARTIFACTS_DIR / "automl_result.json"
    metrics: dict[str, float] = {}
    if automl_path.exists():
        automl = json.loads(automl_path.read_text(encoding="utf-8"))
        # берём метрику лучшей модели из интервальной оценки
        for row in automl.get("interval_estimates", []):
            if row["algorithm"] == automl.get("best_model_algorithm"):
                metrics["roc_auc"] = row["mean"]
                metrics["ci_low"] = row["ci_low"]
                metrics["ci_high"] = row["ci_high"]
                break

    reg = register_best_model(metrics=metrics)
    print("Registered:", json.dumps(reg, indent=2, default=str), flush=True)
    promo = verify_and_promote(version=reg["version"])
    print("Promotion:", json.dumps(promo, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
