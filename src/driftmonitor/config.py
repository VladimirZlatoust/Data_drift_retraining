"""Конфигурация проекта мониторинга дрейфа данных.

Единый источник истины для параметров датасета, модели, симуляции дрейфа
и мониторинга.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Корень проекта можно переопределить переменной окружения (для Docker/Airflow,
# где пакет установлен в site-packages, а данные монтируются в /opt/project).
PROJECT_ROOT = Path(
    os.environ.get("DRIFT_PROJECT_ROOT", Path(__file__).resolve().parent.parent.parent)
)
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
AB_LOG_DIR = PROJECT_ROOT / "artifacts" / "ab"

for _d in (DATA_DIR, ARTIFACTS_DIR, REPORTS_DIR, MODELS_DIR, MLRUNS_DIR, AB_LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5

NUMERIC_FEATURES = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

TARGET_COL = "income"
POS_LABEL = ">50K"
NEG_LABEL = "<=50K"
FAIRNESS_COL = "sex"
FAIRNESS_POSITIVE = "Male"
FAIRNESS_NEGATIVE = "Female"

# Колонки с большим числом пропусков в исходном датасете Adult.
MISSING_COLS = ["workclass", "occupation", "native-country"]
MISSING_CATEGORY = "Never-worked"

CATBOOST_PARAMS = {
    "iterations": 400,
    "learning_rate": 0.05,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "random_seed": RANDOM_STATE,
    "verbose": False,
    "thread_count": 8,
    "allow_writing_files": False,
}

CATBOOST_GRID = {
    "depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
}

TUNE_SUBSAMPLE = 20_000
TUNE_ITERATIONS = 250

# Симуляция дрейфа, применяемая к рабочей/текущей выборке.
AGE_DRIFT_YEARS = 5
AGE_DRIFT_NOISE = 2.0
TARGET_DRIFT_POSITIVE_RATE = 0.35  # повышение доли >50K для текущей выборки

# Экспортёр Prometheus.
PROMETHEUS_PORT = 8000
ALERT_HIGH_DRIFT_COLUMNS = 0.4
ALERT_FAIRNESS_IMPACT_RATIO = 0.8
ALERT_ACCURACY_DROP = 0.05

EVIDENTLY_DRIFT_METHOD_NUM = "ks"
EVIDENTLY_DRIFT_METHOD_CAT = "psi"

# Параметры A/B-теста (этап 3-5 задания).
AB_BASELINE_RATE = 0.20  # базовая доля положительного класса (модель A)
AB_MDE = 0.03  # минимальный размер эффекта (абсолютный сдвиг доли), который хотим поймать
AB_ALPHA = 0.05  # уровень значимости
AB_POWER = 0.80  # мощность теста
AB_DEFAULT_SPLIT = 0.50  # доля трафика на модель B по умолчанию (50/50)
AB_N_BOOT = 2000  # число бутстрэп-ресэмплов для анализа A/B
AB_LOAD_PER_WORKER = 0.002  # имитируемая задержка обработки одного запроса, сек


@dataclass
class DriftConfig:
    """Параметры, управляющие синтетическим дрейфом, вносимым в текущую выборку."""

    age_drift_years: int = AGE_DRIFT_YEARS
    age_drift_noise: float = AGE_DRIFT_NOISE
    target_positive_rate: float = TARGET_DRIFT_POSITIVE_RATE

    def describe(self) -> dict[str, float | int | str]:
        return {
            "age_drift_years": self.age_drift_years,
            "age_drift_noise": self.age_drift_noise,
            "target_positive_rate": self.target_positive_rate,
        }


DEFAULT_DRIFT_CONFIG = DriftConfig()
ENABLE_DRIFT = True


@dataclass
class Paths:
    """Разрешённые пути проекта."""

    root: Path = PROJECT_ROOT
    data: Path = DATA_DIR
    artifacts: Path = ARTIFACTS_DIR
    reports: Path = REPORTS_DIR
    models: Path = MODELS_DIR
    model_file: Path = field(default=MODELS_DIR / "catboost_model.cbm")
    reference_file: Path = field(default=ARTIFACTS_DIR / "reference.csv")
    current_file: Path = field(default=ARTIFACTS_DIR / "current.csv")
    metrics_file: Path = field(default=ARTIFACTS_DIR / "metrics.json")


PATHS = Paths()
