"""Генерация графиков для презентации из реальных артефактов проекта."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from driftmonitor import config

PLOTS_DIR = config.REPORTS_DIR / "plots"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def plot_eda(clean_df: pd.DataFrame) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    axes[0, 0].hist(clean_df["age"], bins=40, color="#4C78A8", alpha=0.85)
    axes[0, 0].set_title("Age distribution")
    axes[0, 0].set_xlabel("age")

    axes[0, 1].bar(
        [
            f"<=50K\n({(clean_df['income'] == 0).sum()})",
            f">50K\n({(clean_df['income'] == 1).sum()})",
        ],
        [(clean_df["income"] == 0).mean(), (clean_df["income"] == 1).mean()],
        color=["#72B7B2", "#E45756"],
    )
    axes[0, 1].set_title("Target (income) distribution")
    axes[0, 1].set_ylabel("share")

    axes[1, 0].hist(clean_df["hours_per_week"], bins=40, color="#54A24B", alpha=0.85)
    axes[1, 0].set_title("Hours per week")
    axes[1, 0].set_xlabel("hours")

    sex = clean_df["sex"].value_counts()
    axes[1, 1].bar(sex.index.astype(str), sex.values, color=["#4C78A8", "#F58518"])
    axes[1, 1].set_title("Sex (protected attribute)")

    fig.tight_layout()
    out = PLOTS_DIR / "eda.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_drift(reference: pd.DataFrame, current: pd.DataFrame) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(
        reference["age"],
        bins=40,
        alpha=0.6,
        label=f"reference (mean {reference['age'].mean():.1f})",
        color="#4C78A8",
    )
    axes[0].hist(
        current["age"],
        bins=40,
        alpha=0.6,
        label=f"current (mean {current['age'].mean():.1f})",
        color="#E45756",
    )
    axes[0].set_title("Age drift (reference vs current)")
    axes[0].set_xlabel("age")
    axes[0].legend()

    ref_rate = reference["income"].mean()
    cur_rate = current["income"].mean()
    axes[1].bar(["reference", "current"], [ref_rate, cur_rate], color=["#4C78A8", "#E45756"])
    axes[1].set_title("Target drift (share of >50K)")
    axes[1].set_ylabel("share")
    for i, v in enumerate([ref_rate, cur_rate]):
        axes[1].text(i, v + 0.01, f"{v:.2%}", ha="center")

    fig.tight_layout()
    out = PLOTS_DIR / "drift.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_drifted_columns(drifted: list[str], n_total: int) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    n = len(drifted)
    ax.barh([f"{c}" for c in drifted][::-1], np.ones(n), color="#E45756", alpha=0.85)
    ax.set_title(f"Evidently detected {n} drifted columns out of {n_total}")
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    fig.tight_layout()
    out = PLOTS_DIR / "drifted_columns.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_fairness(fairness: dict[str, Any]) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    sr_priv = fairness.get("selection_rate_privileged", 0)
    sr_unpriv = fairness.get("selection_rate_unprivileged", 0)
    axes[0].bar(
        ["Male (privileged)", "Female (unprivileged)"],
        [sr_priv, sr_unpriv],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set_title("Selection rate by sex")
    axes[0].set_ylabel("selection rate")
    for i, v in enumerate([sr_priv, sr_unpriv]):
        axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center")

    di = fairness.get("disparate_impact", 0)
    axes[1].bar(
        ["disparate impact"],
        [di],
        color="#E45756" if di < config.ALERT_FAIRNESS_IMPACT_RATIO else "#54A24B",
    )
    axes[1].axhline(
        config.ALERT_FAIRNESS_IMPACT_RATIO, color="black", linestyle="--", label="threshold 0.8"
    )
    axes[1].set_title("Disparate impact (bias indicator)")
    axes[1].set_ylim(0, 1.2)
    axes[1].text(0, di + 0.03, f"{di:.3f}", ha="center")
    axes[1].legend()

    fig.tight_layout()
    out = PLOTS_DIR / "fairness.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_training(training: dict[str, Any]) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cv = training.get("cv_metrics", {})
    holdout = training.get("holdout_metrics", {})
    tuning = training.get("tuning_top5", [])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_vals = [cv.get(m, 0) for m in metrics]
    hold_vals = [holdout.get(m, 0) for m in metrics]
    x = np.arange(len(metrics))
    w = 0.38
    axes[0].bar(x - w / 2, cv_vals, w, label="CV (mean)", color="#4C78A8")
    axes[0].bar(x + w / 2, hold_vals, w, label="Holdout", color="#54A24B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("CatBoost model quality")
    axes[0].legend()

    if tuning:
        labels = [
            f"d={t['params'].get('depth')}, lr={t['params'].get('learning_rate')}" for t in tuning
        ]
        vals = [t.get("roc_auc", 0) for t in tuning]
        axes[1].barh(labels[::-1], vals[::-1], color="#72B7B2")
        axes[1].set_title("Hyperparameter tuning (AUC)")
        axes[1].set_xlim(0.9, 1)
    fig.tight_layout()
    out = PLOTS_DIR / "training.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_quality(quality: dict[str, Any]) -> Path:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    mapping = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC AUC",
    }
    names = [mapping.get(k, k) for k in quality]
    vals = list(quality.values())
    colors = ["#54A24B" if v >= 0.7 else "#E45756" for v in vals]
    ax.bar(names, vals, color=colors)
    ax.set_ylim(0, 1)
    ax.set_title("Model quality on the drifted (current) split")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center")
    fig.tight_layout()
    out = PLOTS_DIR / "quality.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def generate_all() -> dict[str, Path]:
    from driftmonitor.data import clean, load_raw, load_split

    clean_df = clean(load_raw())
    reference = load_split("reference")
    current = load_split("current")

    training = _load_json(config.ARTIFACTS_DIR / "training_summary.json")
    pipeline = _load_json(config.ARTIFACTS_DIR / "pipeline_result.json")

    plots: dict[str, Path] = {}
    plots["eda"] = plot_eda(clean_df)
    plots["drift"] = plot_drift(reference, current)
    plots["drifted_columns"] = plot_drifted_columns(
        pipeline.get("drifted_columns", []),
        len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES),
    )
    plots["fairness"] = plot_fairness(pipeline.get("fairness", {}))
    plots["training"] = plot_training(training)
    plots["quality"] = plot_quality(_shorten_quality(pipeline.get("quality", {})))
    return plots


def _shorten_quality(quality: dict[str, Any]) -> dict[str, float]:
    mapping = {
        "Accuracy": "accuracy",
        "F1Score": "f1",
        "Precision": "precision",
        "Recall": "recall",
        "RocAuc": "roc_auc",
    }
    out: dict[str, float] = {}
    for k, v in quality.items():
        for prefix, short in mapping.items():
            if k.startswith(prefix):
                out[short] = float(v)
    return out


if __name__ == "__main__":
    plots = generate_all()
    for name, path in plots.items():
        print(name, "->", path)
