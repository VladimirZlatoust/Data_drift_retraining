"""Загрузка, очистка, предобработка и EDA датасета Adult.

Датасет Adult (Census Income) загружается из OpenML через scikit-learn.
Мы очищаем его, приводим таргет к бинарной метке, предоставляем конвейер
предобработки и формируем небольшой отчёт разведочного анализа данных.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from driftmonitor import config

RAW_CAT_COLS = [*config.CATEGORICAL_FEATURES, config.TARGET_COL]
NUMERIC_COLS = config.NUMERIC_FEATURES


def load_raw() -> pd.DataFrame:
    """Загружает исходный датасет Adult из OpenML (с кэшированием на диск)."""
    from sklearn.datasets import fetch_openml

    cache = config.DATA_DIR / "adult_raw.csv"
    if cache.exists():
        return pd.read_csv(cache)
    bunch = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    df.to_csv(cache, index=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Очищает датасет.

    * Нормализует имена колонок.
    * Приводит таргет income к бинарной метке 0/1.
    * Заменяет пропуски в категориальных колонках явной категорией.
    """
    out = df.copy()
    out.columns = [str(c).strip().lower().replace("-", "_").replace(" ", "_") for c in out.columns]
    # в кадре OpenML version=2 колонка таргета называется "class"
    if "class" in out.columns and config.TARGET_COL not in out.columns:
        out = out.rename(columns={"class": config.TARGET_COL})
    # hours-per-week уже превращается в hours_per_week благодаря замене выше
    # таргет -> бинарный
    target = out[config.TARGET_COL].astype(str).str.strip()
    out[config.TARGET_COL] = np.where(target == config.POS_LABEL, 1, 0).astype(int)

    # категориальные колонки остаются обычными строками для catboost / evidently
    for col in config.CATEGORICAL_FEATURES:
        out[col] = out[col].astype("string").fillna(config.MISSING_CATEGORY).astype(str).str.strip()
        out[col] = out[col].replace({"?": config.MISSING_CATEGORY, "nan": config.MISSING_CATEGORY})
        out[col] = out[col].replace({"": config.MISSING_CATEGORY})

    # удаляем дубликаты строк; неиспользуемая education_num остаётся (она числовая)
    out = out.drop_duplicates().reset_index(drop=True)
    return out


def build_preprocessor() -> ColumnTransformer:
    """Масштабирование числовых признаков + one-hot (для эталонного sklearn-конвейера)."""
    numeric = Pipeline([("scaler", StandardScaler())])
    categorical = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_COLS),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ]
    )


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Разделяет очищенный датафрейм на признаки и таргет."""
    features = df[NUMERIC_COLS + config.CATEGORICAL_FEATURES].copy()
    target = df[config.TARGET_COL].astype(int)
    return features, target


def catboost_pool(df: pd.DataFrame):
    """Строит структуру типа CatBoost Pool из сырых категориальных значений."""
    from catboost import Pool

    features, target = feature_matrix(df)
    return Pool(features, target, cat_features=config.CATEGORICAL_FEATURES)


def eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Считает сводку разведочного анализа данных в виде словаря."""
    summary: dict[str, Any] = {
        "n_rows": len(df),
        "n_columns": int(df.shape[1]),
        "missing_values": int(df[config.CATEGORICAL_FEATURES].isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_counts": df[config.TARGET_COL].value_counts().to_dict(),
        "target_rate": float(df[config.TARGET_COL].mean()),
        "age_stats": df["age"].describe().round(2).to_dict(),
        "hours_stats": df[config.NUMERIC_FEATURES[-1]].describe().round(2).to_dict(),
        "sex_counts": df[config.FAIRNESS_COL].value_counts().to_dict(),
        "race_counts": df["race"].value_counts().head().to_dict(),
        "education_counts": df["education"].value_counts().head().to_dict(),
        "native_country_top": df["native_country"].value_counts().head(5).to_dict(),
        "capital_gain_nonzero_share": float((df["capital_gain"] > 0).mean()),
    }
    return summary


def save_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Сохраняет машиночитаемую EDA-сводку рядом с артефактами."""
    import json

    summary = eda_summary(df)
    out = config.ARTIFACTS_DIR / "eda_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def load_split(name: str) -> pd.DataFrame:
    """Загружает ранее сохранённую выборку (`reference` или `current`)."""
    path = config.PATHS.reference_file if name == "reference" else config.PATHS.current_file
    return pd.read_csv(path)


def save_split(name: str, df: pd.DataFrame) -> None:
    path = config.PATHS.reference_file if name == "reference" else config.PATHS.current_file
    df.to_csv(path, index=False)
