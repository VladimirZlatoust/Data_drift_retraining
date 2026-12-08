"""Сбор метрик и анализ результатов A/B-теста (этап 5 задания).

Читает лог запросов A/B, считает ML-метрики (Accuracy, Precision, Recall,
F1, ROC AUC) и бизнес-метрику (доля положительных прогнозов / conversion)
для каждой модели, после чего проверяет статистическую значимость различий:

* двухпропорционный z-тест и хи-квадрат для категориальных метрик;
* t-тест для сравнения средних (вероятностей);
* бутстрэп-тест для ROC AUC.

Вывод: значимо ли отличается переобученная модель B от базовой A.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm, ttest_ind

from driftmonitor import config


def _two_proportion_test(x1: int, n1: int, x2: int, n2: int, alpha: float = 0.05) -> dict[str, Any]:
    """Двухпропорционный z-тест и доверительный интервал разницы долей (p2 - p1)."""
    p1 = x1 / n1 if n1 else 0.0
    p2 = x2 / n2 if n2 else 0.0
    p_pool = (x1 + x2) / (n1 + n2) if (n1 + n2) else 0.0
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) if n1 and n2 else 0.0
    z = (p2 - p1) / se_pool if se_pool > 0 else 0.0
    p_value = float(2 * (1 - norm.cdf(abs(z)))) if se_pool > 0 else 1.0
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if n1 and n2 else 0.0
    z_crit = norm.ppf(1 - alpha / 2)
    ci_low = (p2 - p1) - z_crit * se_diff
    ci_high = (p2 - p1) + z_crit * se_diff
    return {
        "p1": round(p1, 5),
        "p2": round(p2, 5),
        "diff": round(p2 - p1, 5),
        "ci_low": round(float(ci_low), 5),
        "ci_high": round(float(ci_high), 5),
        "z": round(float(z), 5),
        "p_value": round(p_value, 6),
        "significant": bool(p_value < alpha),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Считает ML-метрики качества для одной модели."""
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 5)
        if len(np.unique(y_true)) > 1
        else 0.0,
        "positive_rate": round(float(y_pred.mean()), 5),
        "n": len(y_true),
    }


def analyze(log_path: str | None = None) -> dict[str, Any]:
    """Анализирует лог A/B и возвращает метрики, тесты и вывод."""
    log_path = log_path or str(config.AB_LOG_DIR / "requests.csv")
    df = pd.read_csv(log_path)
    if df.empty:
        return {"error": "empty log", "log_path": log_path}

    results: dict[str, Any] = {"log_path": log_path, "n_total": len(df), "groups": {}}

    for model in ("A", "B"):
        g = df[df["model"] == model]
        if g.empty:
            continue
        y_true = g["actual"].astype(int).to_numpy()
        y_pred = g["prediction"].astype(int).to_numpy()
        proba = g["proba"].astype(float).to_numpy()
        results["groups"][model] = _metrics(y_true, y_pred, proba)

    a = df[df["model"] == "A"]
    b = df[df["model"] == "B"]
    tests: dict[str, Any] = {}

    if not a.empty and not b.empty:
        # 1) accuracy: двухпропорционный z-тест
        a_correct = int((a["prediction"] == a["actual"]).sum())
        b_correct = int((b["prediction"] == b["actual"]).sum())
        tests["accuracy"] = _two_proportion_test(a_correct, len(a), b_correct, len(b))

        # 2) positive rate (conversion): z-тест
        a_pos = int((a["prediction"] == 1).sum())
        b_pos = int((b["prediction"] == 1).sum())
        tests["positive_rate"] = _two_proportion_test(a_pos, len(a), b_pos, len(b))

        # 3) хи-квадрат для таблицы 2x2 (верно/неверно)
        contingency = np.array(
            [
                [a_correct, len(a) - a_correct],
                [b_correct, len(b) - b_correct],
            ]
        )
        chi2, chi_p, _, _ = chi2_contingency(contingency)
        tests["chi_square_accuracy"] = {
            "chi2": round(float(chi2), 5),
            "p_value": round(float(chi_p), 6),
            "significant": bool(chi_p < 0.05),
        }

        # 4) t-тест для сравнения средних вероятностей
        t_stat, t_p = ttest_ind(a["proba"].astype(float), b["proba"].astype(float), equal_var=False)
        tests["ttest_proba"] = {
            "t_stat": round(float(t_stat), 5),
            "p_value": round(float(t_p), 6),
            "significant": bool(t_p < 0.05),
        }

        # 5) ROC AUC: бутстрэп-разница (непарный)
        rng = np.random.default_rng(config.RANDOM_STATE)
        auc_a = results["groups"]["A"]["roc_auc"]
        auc_b = results["groups"]["B"]["roc_auc"]
        diffs = []
        for _ in range(config.AB_N_BOOT):
            ia = rng.integers(0, len(a), size=len(a))
            ib = rng.integers(0, len(b), size=len(b))
            from sklearn.metrics import roc_auc_score

            ya, pa = a["actual"].to_numpy()[ia], a["proba"].to_numpy()[ia]
            yb, pb = b["actual"].to_numpy()[ib], b["proba"].to_numpy()[ib]
            if len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
                continue
            diffs.append(roc_auc_score(yb, pb) - roc_auc_score(ya, pa))
        arr = np.asarray(diffs)
        p_auc = float(2 * min((arr <= 0).mean(), (arr >= 0).mean()))
        tests["roc_auc"] = {
            "auc_a": auc_a,
            "auc_b": auc_b,
            "mean_diff": round(float(arr.mean()), 5),
            "ci_low": round(float(np.percentile(arr, 2.5)), 5),
            "ci_high": round(float(np.percentile(arr, 97.5)), 5),
            "p_value": round(min(max(p_auc, 0.0), 1.0), 6),
            "significant": bool(p_auc < 0.05),
        }

    results["tests"] = tests
    results["verdict"] = _verdict(results)
    (config.ARTIFACTS_DIR / "ab_analysis.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    return results


def _verdict(results: dict[str, Any]) -> str:
    """Формирует текстовый вывод по результатам A/B-теста."""
    groups = results.get("groups", {})
    if "A" not in groups or "B" not in groups:
        return "Недостаточно данных для обеих моделей."
    acc = results.get("tests", {}).get("accuracy", {})
    auc = results.get("tests", {}).get("roc_auc", {})
    b_better_acc = acc.get("diff", 0) > 0 and acc.get("significant", False)
    b_better_auc = auc.get("mean_diff", 0) > 0 and auc.get("significant", False)
    if b_better_acc or b_better_auc:
        return (
            "Модель B статистически значимо лучше базовой A — рекомендуется перевести в Production."
        )
    if (acc.get("diff", 0) < 0 and acc.get("significant", False)) or (
        auc.get("mean_diff", 0) < 0 and auc.get("significant", False)
    ):
        return "Модель B статистически значимо хуже базовой A — оставить A в Production."
    return "Статистически значимых различий между A и B не обнаружено — модели эквивалентны."


def main() -> None:
    """CLI: анализ A/B-теста."""
    res = analyze()
    print(json.dumps(res, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
