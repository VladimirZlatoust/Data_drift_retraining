"""
Сквозной цикл: мониторинг дрифта -> переобучение -> Registry -> A/B-тест.

Оркестратор связывает все этапы задания в один запуск (используется и как
CLI ``drift-retrain``, и как задача Airflow DAG):

1. проверка дрифта (Evidently) на reference/current;
2. AutoML-переобучение на новых данных (PyCaret, >=5 алгоритмов);
3. регистрация лучшей модели в MLflow Registry (Staging -> Production);
4. расчёт объёма выборки и догрузка данных для A/B-теста;
5. запуск Flask A/B-роутера, эмуляция нагрузки в два потока;
6. сбор метрик, статистический анализ и вывод.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from driftmonitor import config


def check_drift() -> dict[str, Any]:
    """Шаг 1: проверка дрифта данных между reference и current."""
    from driftmonitor.data import load_split
    from driftmonitor.evidently_checks import drift_report, extract_drifted_columns

    reference = load_split("reference")
    current = load_split("current")
    drift = drift_report(reference, current)
    drifted = extract_drifted_columns(drift)
    n_cols = len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES)
    share = len(drifted) / n_cols if n_cols else 0.0
    result = {
        "drifted_columns": drifted,
        "drift_share": round(share, 5),
        "drift_detected": share > 0.0,
        "threshold": config.ALERT_HIGH_DRIFT_COLUMNS,
        "trigger_retrain": share > config.ALERT_HIGH_DRIFT_COLUMNS or len(drifted) > 0,
    }
    (config.ARTIFACTS_DIR / "drift_check.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def run_retrain() -> dict[str, Any]:
    """Шаг 2-3: AutoML-переобучение и регистрация модели в MLflow."""
    from driftmonitor.automl import run_automl
    from driftmonitor.data import load_split
    from driftmonitor.registry import register_best_model, verify_and_promote

    current = load_split("current")
    automl = run_automl(current, metric="auc", n_boot=config.AB_N_BOOT, log_experiment=True)

    # метрики лучшей модели для лога в Registry
    metrics: dict[str, float] = {}
    for row in automl["interval_estimates"]:
        if row["algorithm"] == automl["best_model_algorithm"]:
            metrics = {"roc_auc": row["mean"], "ci_low": row["ci_low"], "ci_high": row["ci_high"]}
            break

    reg = register_best_model(metrics=metrics)
    promo = verify_and_promote(version=reg["version"])
    return {"automl": automl, "registry": reg, "promotion": promo}


def run_ab_test() -> dict[str, Any]:
    """Шаг 4-6: A/B-тест через Flask, нагрузка, анализ."""
    from werkzeug.serving import make_server

    from driftmonitor import ab_service
    from driftmonitor.ab_analysis import analyze
    from driftmonitor.ab_sample import required_sample_size

    # догружаем данные под расчётный объём выборки
    ss = required_sample_size()
    load_models_and_data = ab_service.load_models
    load_models_and_data()
    ab_service.load_dataset(ss["n_total"])

    # запускаем Flask в фоновом потоке
    server = make_server("127.0.0.1", 5000, ab_service.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(1.0)

    try:
        # эмуляция нагрузки в два потока (A и B) — по числу запросов = объём выборки
        load = ab_service.generate_load(n_requests=ss["n_total"], workers=16)
        time.sleep(0.5)
        stats = ab_service._state
        n_a, n_b = stats["n_a"], stats["n_b"]
    finally:
        server.shutdown()

    analysis = analyze()
    return {
        "sample_size": ss,
        "load": load,
        "n_a": n_a,
        "n_b": n_b,
        "analysis": analysis,
    }


def run_pipeline() -> dict[str, Any]:
    """Полный цикл с проверкой дрифта как триггера."""
    t0 = time.time()
    drift = check_drift()
    print("Drift:", json.dumps(drift, indent=2, default=str), flush=True)

    if not drift["trigger_retrain"]:
        print("[retrain] дрифт не превысил порог — переобучение не запускается.", flush=True)
        return {"drift": drift, "retrained": False}

    retrain = run_retrain()
    print("Retrain best:", retrain["automl"]["best_model_algorithm"], flush=True)
    print("Promotion:", retrain["promotion"], flush=True)

    ab = run_ab_test()
    print("A/B verdict:", ab["analysis"].get("verdict"), flush=True)

    result = {
        "drift": drift,
        "retrained": True,
        "best_model": retrain["automl"]["best_model_algorithm"],
        "registry": retrain["registry"],
        "promotion": retrain["promotion"],
        "ab": ab,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (config.ARTIFACTS_DIR / "retrain_pipeline_result.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def main() -> None:
    """CLI-точка входа полного цикла."""
    run_pipeline()


if __name__ == "__main__":
    main()
