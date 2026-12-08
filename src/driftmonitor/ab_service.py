"""Flask API-роутер для A/B-теста (этап 4 задания).

Роутер по случайному правилу (или заданной доле трафика) направляет запросы
на модель «A» (текущая, Production — CatBoost) и модель «B» (новая, Staging —
лучшая модель PyCaret). Каждый запрос логируется: версия модели, входные
признаки, предсказание, фактическая метка. Долю трафика между моделями можно
менять динамически. Для эмуляции нагрузки предусмотрен генератор запросов в
несколько потоков.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from driftmonitor import config

app = Flask(__name__)

# Состояние A/B-сервиса.
_state: dict[str, Any] = {
    "split_b": config.AB_DEFAULT_SPLIT,  # доля трафика на модель B
    "model_a": None,  # базовая модель (CatBoost)
    "model_b": None,  # новая модель (PyCaret)
    "dataset": None,  # догруженный датасет A/B
    "log_path": config.AB_LOG_DIR / "requests.csv",
    "lock": threading.Lock(),
    "n_a": 0,
    "n_b": 0,
}


def _ensure_log() -> None:
    """Создаёт CSV-файл лога с заголовком, если его ещё нет."""
    log_path: Path = _state["log_path"]
    if not log_path.exists():
        pd.DataFrame(
            columns=[
                "request_id",
                "model",
                "row_index",
                "prediction",
                "proba",
                "actual",
                "features",
                "ts",
            ]
        ).to_csv(log_path, index=False)


def load_models() -> None:
    """Загружает базовую (A) и новую (B) модели."""
    from catboost import CatBoostClassifier, Pool

    if _state["model_a"] is None:
        model_a = CatBoostClassifier()
        model_a.load_model(str(config.PATHS.model_file))
        _state["model_a"] = model_a
    if _state["model_b"] is None:
        from pycaret.classification import load_model

        _state["model_b"] = load_model(str(config.MODELS_DIR / "pycaret_best_model"))
    # Pool нужен для базовой CatBoost-модели
    _state["pool_cls"] = Pool


def load_dataset(n_total: int | None = None) -> pd.DataFrame:
    """Догружает датасет A/B (если ещё не загружен)."""
    if _state["dataset"] is None:
        from driftmonitor.ab_sample import load_ab_dataset

        _state["dataset"] = load_ab_dataset(n_total)
        _ensure_log()
    return _state["dataset"]


def _predict_a(features: pd.DataFrame) -> tuple[int, float]:
    """Предсказание базовой модели A (CatBoost)."""
    model_a = _state["model_a"]
    pool = _state["pool_cls"](features, cat_features=config.CATEGORICAL_FEATURES)
    proba = float(model_a.predict_proba(pool)[0, 1])
    return int(proba >= 0.5), proba


def _predict_b(features: pd.DataFrame) -> tuple[int, float]:
    """Предсказание новой модели B (PyCaret)."""
    model_b = _state["model_b"]
    proba = float(np.asarray(model_b.predict_proba(features))[0, 1])
    return int(proba >= 0.5), proba


def _route_and_log(row_index: int) -> dict[str, Any]:
    """Маршрутизирует один запрос в A или B, логирует результат."""
    df = _state["dataset"]
    row = df.iloc[row_index]
    features = row[list(config.NUMERIC_FEATURES) + list(config.CATEGORICAL_FEATURES)].to_frame().T
    actual = int(row[config.TARGET_COL])

    # выбор модели по доле трафика
    use_b = np.random.default_rng().random() < _state["split_b"]
    model_name = "B" if use_b else "A"
    if use_b:
        pred, proba = _predict_b(features)
    else:
        pred, proba = _predict_a(features)

    with _state["lock"]:
        _state["n_b" if use_b else "n_a"] += 1
        record = {
            "request_id": f"{int(time.time() * 1000)}_{row_index}",
            "model": model_name,
            "row_index": int(row_index),
            "prediction": int(pred),
            "proba": round(proba, 6),
            "actual": actual,
            "features": json.dumps(features.iloc[0].to_dict(), default=str),
            "ts": time.time(),
        }
        pd.DataFrame([record]).to_csv(_state["log_path"], mode="a", header=False, index=False)
    return {"model": model_name, "prediction": int(pred), "proba": round(proba, 6)}


@app.get("/health")
def health() -> Any:
    return jsonify({"status": "ok", "n_a": _state["n_a"], "n_b": _state["n_b"]})


@app.post("/predict")
def predict() -> Any:
    """Принимает {index: i} или {features: {...}} и возвращает предсказание."""
    payload = request.get_json(force=True) or {}
    if "index" in payload:
        return jsonify(_route_and_log(int(payload["index"])))
    return jsonify({"error": "index required"}), 400


@app.post("/config")
def set_config() -> Any:
    """Динамически меняет долю трафика на модель B: {split: 0.3}."""
    payload = request.get_json(force=True) or {}
    if "split" in payload:
        _state["split_b"] = float(payload["split"])
    return jsonify({"split_b": _state["split_b"]})


@app.get("/config")
def get_config() -> Any:
    return jsonify({"split_b": _state["split_b"]})


@app.get("/stats")
def stats() -> Any:
    return jsonify({"n_a": _state["n_a"], "n_b": _state["n_b"], "split_b": _state["split_b"]})


@app.post("/reset")
def reset() -> Any:
    """Сбрасывает счётчики и лог."""
    with _state["lock"]:
        _state["n_a"] = 0
        _state["n_b"] = 0
    _state["log_path"].unlink(missing_ok=True)
    _ensure_log()
    return jsonify({"status": "reset"})


def generate_load(
    n_requests: int, workers: int = 16, base_url: str = "http://127.0.0.1:5000"
) -> dict[str, Any]:
    """Эмулирует нагрузку трафика в несколько потоков (два потока A и B)."""
    import requests

    df = _state["dataset"]
    n_rows = len(df)
    rng = np.random.default_rng(config.RANDOM_STATE)
    indices = rng.integers(0, n_rows, size=n_requests).tolist()

    def _send(i: int) -> None:
        try:
            requests.post(f"{base_url}/predict", json={"index": int(i)}, timeout=30)
        except Exception as exc:  # pragma: no cover
            print(f"[ab] load error: {exc}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_send, indices))
    elapsed = round(time.time() - t0, 2)
    return {"n_requests": n_requests, "workers": workers, "elapsed_sec": elapsed}


def main() -> None:
    """Запускает Flask A/B-сервис."""
    from driftmonitor.ab_sample import required_sample_size

    load_models()
    load_dataset(required_sample_size()["n_total"])
    app.run(host="0.0.0.0", port=5000, threaded=True)


if __name__ == "__main__":
    main()
