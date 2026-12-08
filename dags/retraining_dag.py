"""Airflow DAG: мониторинг дрифта -> переобучение -> A/B-тест.

DAG реализует этап 1 задания. Первое событие DAG — проверка дрифта (Evidently)
через HTTP-сервис ``retrain-runner``. Если дрифт превышает порог, срабатывает
ветка переобучения: сервис запускает полный цикл (PyCaret AutoML -> MLflow
Registry -> Flask A/B-тест). Если дрифта нет — DAG завершается задачей-заглушкой.

Такой подход держит образ Airflow «чистым»: тяжёлый ML-процесс выполняется в
отдельном контейнере с полным окружением (retrain-runner), а DAG лишь
оркестрирует шаги по HTTP.

Запуск:
    * по требованию (schedule=None) — из UI Airflow или ``airflow tasks test``;
    * либо по расписанию (например, @daily), заменив schedule.
"""

from __future__ import annotations

from datetime import datetime

import requests
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator

# Адрес сервиса retrain-runner (имя сервиса в docker-compose).
RUNNER_URL = "http://retrain-runner:5002"


def _check_drift() -> dict:
    """Первое событие DAG: проверка дрифта через retrain-runner."""
    resp = requests.get(f"{RUNNER_URL}/drift", timeout=600)
    resp.raise_for_status()
    return resp.json()


def _decide_branch(**context) -> str:
    """Ветвление: переобучение только при обнаруженном дрите."""
    drift = context["ti"].xcom_pull(task_ids="check_drift")
    if drift and drift.get("trigger_retrain"):
        return "retrain"
    return "no_retrain"


def _run_pipeline() -> dict:
    """Запуск полного цикла переобучения + A/B через retrain-runner."""
    resp = requests.post(f"{RUNNER_URL}/run", timeout=60)
    resp.raise_for_status()
    return resp.json()


with DAG(
    dag_id="drift_retraining_ab",
    description="Мониторинг дрифта, переобучение (PyCaret) и A/B-тест",
    start_date=datetime(2024, 1, 1),
    schedule=None,  # запуск по требованию; для регулярного — "@daily"
    catchup=False,
    tags=["drift", "retraining", "pycaret", "mlflow", "ab"],
) as dag:
    # 1) проверка дрифта — первое событие DAG
    check_drift_task = PythonOperator(
        task_id="check_drift",
        python_callable=_check_drift,
    )

    # 2) ветвление по результату проверки
    decide_task = BranchPythonOperator(
        task_id="decide",
        python_callable=_decide_branch,
    )

    # 3) переобучение + регистрация + A/B (ветка при дрите)
    retrain_task = PythonOperator(
        task_id="retrain",
        python_callable=_run_pipeline,
    )

    # 4) заглушка, если дрифта нет
    no_retrain_task = EmptyOperator(task_id="no_retrain")

    # граф задач
    check_drift_task >> decide_task >> [retrain_task, no_retrain_task]
