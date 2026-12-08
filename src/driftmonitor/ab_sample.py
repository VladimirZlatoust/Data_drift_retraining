"""Расчёт объёма выборки для A/B-теста и догрузка данных (этап 3 задания).

Корректный объём новой выборки для статистической значимости A/B-теста
рассчитывается через анализ мощности для сравнения двух долей (two-proportion
z-test). Дополнительное количество объектов догружается из того же источника
базового датасета (OpenML ``adult``), с применением свежего дрейфа.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from driftmonitor import config


def required_sample_size(
    p1: float = config.AB_BASELINE_RATE,
    mde: float = config.AB_MDE,
    alpha: float = config.AB_ALPHA,
    power: float = config.AB_POWER,
) -> dict[str, Any]:
    """Считает необходимый объём выборки на одну группу A/B-теста.

    Используется формула для двухпропорционного z-теста:
        n = (z_{1-alpha/2} * sqrt(2*p̄*(1-p̄)) +
             z_{power} * sqrt(p1*(1-p1) + p2*(1-p2)))^2 / (p2 - p1)^2

    где p2 = p1 + mde, p̄ = (p1 + p2) / 2.
    """
    p2 = p1 + mde
    p_bar = (p1 + p2) / 2.0
    z_alpha = norm.ppf(1.0 - alpha / 2.0)
    z_beta = norm.ppf(power)
    numerator = (
        z_alpha * np.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_per_group = int(np.ceil(numerator / (mde**2)))
    return {
        "p1_baseline": p1,
        "p2_target": round(p2, 5),
        "mde": mde,
        "alpha": alpha,
        "power": power,
        "z_alpha": round(float(z_alpha), 5),
        "z_beta": round(float(z_beta), 5),
        "n_per_group": n_per_group,
        "n_total": n_per_group * 2,
    }


def load_ab_dataset(
    n_total: int | None = None,
    seed: int = config.RANDOM_STATE + 7,
    apply_drift: bool = True,
) -> pd.DataFrame:
    """Догружает дополнительные объекты из источника базового датасета.

    Берёт сырой датасет Adult (кэш OpenML), очищает его, добирает ровно
    `n_total` строк (с возвращением, если нужно больше, чем есть в источнике)
    и применяет свежий дрейф, чтобы A/B-тест шёл на «новых» данных.
    """
    from driftmonitor.data import clean, load_raw
    from driftmonitor.drift import inject_drift

    if n_total is None:
        n_total = required_sample_size()["n_total"]

    clean_df = clean(load_raw())
    replace = n_total > len(clean_df)
    sample = clean_df.sample(n=n_total, replace=replace, random_state=seed).reset_index(drop=True)

    if apply_drift:
        # свежий seed, чтобы догруженные данные имели собственный дрейф
        sample = inject_drift(sample, seed=seed)

    # сохраняем артефакт с описанием выборки
    info = {
        "n_total": len(sample),
        "n_source_rows": len(clean_df),
        "with_replacement": bool(replace),
        "seed": seed,
        "apply_drift": apply_drift,
        "target_rate": round(float(sample[config.TARGET_COL].mean()), 5),
    }
    (config.ARTIFACTS_DIR / "ab_dataset_info.json").write_text(
        json.dumps(info, indent=2, default=str), encoding="utf-8"
    )
    return sample


def main() -> None:
    """CLI: расчёт объёма выборки и догрузка данных A/B."""
    ss = required_sample_size()
    print("Sample size:", json.dumps(ss, indent=2), flush=True)
    df = load_ab_dataset(ss["n_total"])
    print(f"Загружено строк A/B: {len(df)}", flush=True)


if __name__ == "__main__":
    main()
