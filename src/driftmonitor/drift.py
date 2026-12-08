"""Создание разбиения reference/current и симуляция синтетического дрейфа.

Эталонная (reference) выборка остаётся чистой. В рабочую (current) выборку
вносится синтетический дрейф признака `age` и дрейф распределения таргета
`income`, имитирующий ситуацию, когда обслуживаемая моделью популяция сместилась.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from driftmonitor import config
from driftmonitor.data import clean, load_raw, save_split


def make_splits(
    clean_df: pd.DataFrame, seed: int = config.RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение на эталон (60%) и текущую выборку (40%)."""
    from sklearn.model_selection import train_test_split

    reference, current = train_test_split(
        clean_df,
        test_size=0.4,
        random_state=seed,
        stratify=clean_df[config.TARGET_COL],
    )
    return reference.reset_index(drop=True), current.reset_index(drop=True)


def inject_drift(
    current: pd.DataFrame,
    age_drift_years: int = config.AGE_DRIFT_YEARS,
    age_drift_noise: float = config.AGE_DRIFT_NOISE,
    target_positive_rate: float = config.TARGET_DRIFT_POSITIVE_RATE,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Применяет организованный дрейф к текущей выборке.

    * age: прибавляет `age_drift_years` плюс гауссовский шум (дрейф признака).
    * income: передискретизирует положительный класс так, чтобы его доля
      достигла `target_positive_rate` (дрейф таргета/априорных вероятностей).
    """
    rng = np.random.default_rng(seed)
    drifted = current.copy()

    # 1) дрейф признака age
    noise = rng.normal(0, age_drift_noise, size=len(drifted))
    drifted["age"] = (drifted["age"] + age_drift_years + noise).clip(lower=17)

    # 2) дрейф таргета: сдвигаем распределение целевого класса вверх
    n = len(drifted)
    n_positive_target = int(n * target_positive_rate)
    positive = drifted[drifted[config.TARGET_COL] == 1]
    negative = drifted[drifted[config.TARGET_COL] == 0]
    if len(positive) < n_positive_target:
        # передискретизируем положительные до нужной доли, уменьшаем отрицательные, сохраняя n
        extra = positive.sample(
            n=n_positive_target - len(positive), replace=True, random_state=seed
        )
        positive = pd.concat([positive, extra], ignore_index=True)
    else:
        positive = positive.sample(n=n_positive_target, random_state=seed)
    negative = negative.sample(n=n - n_positive_target, random_state=seed)
    drifted = (
        pd.concat([positive, negative], ignore_index=True)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return drifted


def build_splits(force: bool = False) -> dict[str, Any]:
    """Создаёт и сохраняет разбивки reference/current с симуляцией дрейфа."""
    if not force and config.PATHS.reference_file.exists() and config.PATHS.current_file.exists():
        return {"cached": True, **config.DEFAULT_DRIFT_CONFIG.describe()}

    clean_df = clean(load_raw())
    reference, current = make_splits(clean_df)
    current_drifted = inject_drift(current)

    save_split("reference", reference)
    save_split("current", current_drifted)

    ref_rate = float(reference[config.TARGET_COL].mean())
    cur_rate = float(current_drifted[config.TARGET_COL].mean())
    summary = {
        "reference_rows": len(reference),
        "current_rows": len(current_drifted),
        "reference_target_rate": round(ref_rate, 4),
        "current_target_rate": round(cur_rate, 4),
        "reference_age_mean": round(float(reference["age"].mean()), 2),
        "current_age_mean": round(float(current_drifted["age"].mean()), 2),
        **config.DEFAULT_DRIFT_CONFIG.describe(),
    }
    (config.ARTIFACTS_DIR / "splits_summary.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(build_splits())
