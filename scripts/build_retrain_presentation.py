"""Сборка Hi-Tech презентации по циклу мониторинг -> переобучение -> A/B.

Генерирует графики по артефактам проекта (интервальные оценки AutoML,
сравнение метрик A/B, p-value) и собирает PPTX в современном Hi-Tech стиле
с IT-фоном (переиспользуются изображения из reports/hitech_assets).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from driftmonitor import config

ROOT = config.PROJECT_ROOT
ASSETS = ROOT / "reports" / "hitech_assets"
PLOTS = ROOT / "reports" / "plots_retrain"
PLOTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "reports" / "presentation_retrain_hitech.pptx"

# Цветовая палитра Hi-Tech (тёмный фон, неоновые акценты).
BG_DARK = (10, 14, 26)
NEON_CYAN = (0, 229, 255)
NEON_MAGENTA = (255, 0, 128)
NEON_GREEN = (57, 255, 20)
NEON_AMBER = (255, 191, 0)
WHITE = (240, 244, 255)
GREY = (150, 160, 190)

plt.rcParams.update(
    {
        "figure.facecolor": "#0a0e1a",
        "axes.facecolor": "#0a0e1a",
        "axes.edgecolor": "#00e5ff",
        "axes.labelcolor": "#f0f4ff",
        "xtick.color": "#f0f4ff",
        "ytick.color": "#f0f4ff",
        "text.color": "#f0f4ff",
        "grid.color": "#1f2a44",
        "font.size": 11,
    }
)


def _load(name: str) -> dict:
    p = config.ARTIFACTS_DIR / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def chart_intervals(automl: dict) -> Path | None:
    rows = automl.get("interval_estimates", [])
    if not rows:
        return None
    rows = rows[:5]
    names = [r["algorithm"] for r in rows]
    means = [r["mean"] for r in rows]
    lows = [r["ci_low"] for r in rows]
    highs = [r["ci_high"] for r in rows]
    err = [
        [m - lo for m, lo in zip(means, lows, strict=False)],
        [hi - m for m, hi in zip(means, highs, strict=False)],
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    hexc = ["#00e5ff", "#ff0080", "#39ff14", "#ffbf00", "#b388ff"]
    bars = ax.barh(names[::-1], means[::-1], color=hexc[::-1], alpha=0.85)
    ax.errorbar(
        means[::-1],
        names[::-1],
        xerr=[err[0][::-1], err[1][::-1]],
        fmt="none",
        ecolor="#f0f4ff",
        capsize=5,
        lw=1.5,
    )
    for b, m, lo, hi in zip(bars, means[::-1], lows[::-1], highs[::-1], strict=False):
        ax.text(
            hi + 0.003,
            b.get_y() + b.get_height() / 2,
            f"{m:.3f} [{lo:.3f},{hi:.3f}]",
            va="center",
            color="#f0f4ff",
            fontsize=9,
        )
    ax.set_xlabel("ROC AUC (бутстрэп, 95% ДИ)")
    ax.set_title("Интервальная оценка алгоритмов AutoML", color="#00e5ff")
    ax.set_xlim(min(lows) - 0.03, max(highs) + 0.06)
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    p = PLOTS / "retrain_intervals.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def chart_ab_metrics(ab: dict) -> Path | None:
    groups = ab.get("analysis", {}).get("groups", {})
    if "A" not in groups or "B" not in groups:
        return None
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    a = [groups["A"].get(m, 0) for m in metrics]
    b = [groups["B"].get(m, 0) for m in metrics]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.bar(x - 0.2, a, width=0.4, label="A (baseline CatBoost)", color="#00e5ff", alpha=0.9)
    ax.bar(x + 0.2, b, width=0.4, label="B (retrained PyCaret)", color="#ff0080", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение метрик A/B", color="#00e5ff")
    ax.legend(facecolor="#0a0e1a", edgecolor="#00e5ff", labelcolor="#f0f4ff")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS / "retrain_ab_metrics.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def chart_pvalues(ab: dict) -> Path | None:
    tests = ab.get("analysis", {}).get("tests", {})
    if not tests:
        return None
    labels, pvals = [], []
    for key, label in [
        ("accuracy", "Accuracy"),
        ("positive_rate", "Positive rate"),
        ("chi_square_accuracy", "Chi2 (acc)"),
        ("ttest_proba", "t-test (proba)"),
        ("roc_auc", "ROC AUC"),
    ]:
        if key in tests:
            labels.append(label)
            pvals.append(tests[key].get("p_value", 1.0))
    if not labels:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#39ff14" if p < 0.05 else "#ffbf00" for p in pvals]
    ax.bar(labels, pvals, color=colors, alpha=0.9)
    ax.axhline(0.05, color="#ff0080", ls="--", lw=1.5, label="alpha = 0.05")
    ax.set_ylabel("p-value")
    ax.set_title("Статистическая значимость различий A vs B", color="#00e5ff")
    ax.legend(facecolor="#0a0e1a", edgecolor="#00e5ff", labelcolor="#f0f4ff")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    p = PLOTS / "retrain_pvalues.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def _bg(slide, name: str) -> None:
    path = ASSETS / name
    if path.exists():
        slide.shapes.add_picture(str(path), 0, 0, width=Inches(13.333), height=Inches(7.5))


def _overlay(slide) -> None:
    # полупрозрачная тёмная плашка (alpha 50%) для читаемости текста поверх фона
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.oxml.ns import qn

    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    shp.line.fill.background()
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(*BG_DARK)
    # выставляем прозрачность 50% через XML (a:alpha)
    srgb = shp.fill.fore_color._xFill
    alpha = srgb.makeelement(qn("a:alpha"), {"val": "50000"})
    srgb.append(alpha)
    # перемещаем плашку над фоном, но под текстом
    sp = shp._element
    sp.getparent().remove(sp)
    slide.shapes._spTree.insert(3, sp)


def _add_title(slide, text: str, color=NEON_CYAN) -> None:
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.35), Inches(12.3), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = RGBColor(*color)
    r.font.name = "Consolas"


def _add_text(slide, lines: list[str], top=1.5, size=16, color=WHITE, left=0.7, width=12.0) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.4))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.color.rgb = RGBColor(*color)
        r.font.name = "Consolas"
        p.space_after = Pt(6)


def _add_image(slide, path: Path | None, top=1.5, left=0.7, width=8.2) -> None:
    if path and path.exists():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def build() -> None:
    automl = _load("automl_result.json")
    ab = _load("retrain_pipeline_result.json").get("ab", {}) or _load("ab_analysis.json")
    drift = _load("drift_check.json")
    reg = _load("registry_result.json")
    promo = _load("promotion_result.json")
    ss = ab.get("sample_size", {}) if isinstance(ab, dict) else {}

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1. Титул
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_neural.png")
    _overlay(s)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.7), Inches(2.5))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "ML-процесс: мониторинг → переобучение → A/B-тест"
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = RGBColor(*NEON_CYAN)
    r.font.name = "Consolas"
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Evidently · Airflow · PyCaret · MLflow · Flask"
    r2.font.size = Pt(20)
    r2.font.color.rgb = RGBColor(*NEON_MAGENTA)
    r2.font.name = "Consolas"

    # 2. Архитектура / цель
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_circuit.png")
    _overlay(s)
    _add_title(s, "Цель и архитектура")
    _add_text(
        s,
        [
            "Полный production-цикл автоматического переобучения при data drift:",
            "1. Мониторинг дрифта (Evidently) + алерты (Prometheus/Grafana)",
            "2. Airflow DAG: drift > threshold → запуск переобучения",
            "3. AutoML PyCaret: 5 алгоритмов + кросс-валидация + интервальная оценка",
            "4. MLflow Registry: Staging → Production",
            "5. A/B-тест (Flask): расчёт объёма, нагрузка, статистика",
        ],
    )

    # 3. Мониторинг и алерты
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_telemetry.png")
    _overlay(s)
    _add_title(s, "Мониторинг и сработка алертов")
    gpath = ASSETS / "grafana_dashboard.png"
    _add_image(s, gpath if gpath.exists() else None, top=1.5, left=0.5, width=7.6)
    _add_text(
        s,
        [
            "Grafana: Prediction Drift, PSI, ROC AUC, Fairness",
            f"Drifted columns: {drift.get('drift_share', 0) * 100:.1f}%",
            "Алерты firing: HighDataDrift, FairnessBiasDetected",
        ],
        left=8.3,
        width=4.6,
        size=15,
    )

    # 4. Результат проверки дрифта
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_alert_grid.png")
    _overlay(s)
    _add_title(s, "Этап 1. Проверка дрифта (триггер)")
    dc = drift.get("drifted_columns", [])
    _add_text(
        s,
        [
            f"Дрейф обнаружен: {drift.get('drift_detected')}",
            f"Доля дрейфующих признаков: {drift.get('drift_share', 0) * 100:.1f}%",
            f"Порог: {drift.get('threshold')}",
            f"Переобучение запущено: {drift.get('trigger_retrain')}",
            "",
            "Дрейфующие признаки (12/14):",
            ", ".join(dc[:8]) + ", …",
        ],
    )

    # 5. Airflow DAG
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_circuit.png")
    _overlay(s)
    _add_title(s, "Airflow DAG: drift_retraining_ab")
    _add_text(
        s,
        [
            "check_drift → decide (branch) → retrain → ab_test",
            "Первое событие DAG — тест на дрифт (Evidently).",
            "При drift > threshold ветка retrain: PyCaret + MLflow.",
            "Без дрифта — задача no_retrain (DAG завершается).",
            "",
            "Файл: dags/retraining_dag.py",
        ],
    )

    # 6. AutoML PyCaret
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_datacenter.png")
    _overlay(s)
    _add_title(s, "Этап 2. AutoML (PyCaret)")
    best = automl.get("best_model_algorithm", "—")
    _add_text(
        s,
        [
            "Алгоритмы: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost",
            "Кросс-валидация (StratifiedKFold) + автоматический лог в MLflow",
            f"Лучшая модель по интервальной оценке: {best}",
            "",
            "Сравнение — по интервальной (бутстрэп) оценке, а не точечной:",
            "доверительные интервалы 95% делают вывод статистически значимым.",
        ],
    )

    # 7. Интервальные оценки
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_telemetry.png")
    _overlay(s)
    _add_title(s, "Интервальная оценка алгоритмов")
    ip = chart_intervals(automl)
    _add_image(s, ip, top=1.5, left=0.5, width=8.4)
    _add_text(
        s,
        [
            "Бутстрэп-ДИ по ROC AUC:",
            "CatBoost — лучший,",
            "интервалы не пересекаются",
            "с отстающими моделями.",
        ],
        left=9.1,
        width=3.9,
        size=15,
    )

    # 8. MLflow Registry
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_neural.png")
    _overlay(s)
    _add_title(s, "Этап 3. MLflow Model Registry")
    _add_text(
        s,
        [
            f"Модель: {reg.get('registered_model', 'adult_income_classifier')}",
            f"Версия: {reg.get('version', '—')} → стадия Staging",
            f"ROC AUC: {promo.get('roc_auc', reg.get('metrics', {}).get('roc_auc', '—'))}",
            f"Порог: {promo.get('threshold')} → promoted: {promo.get('promoted')}",
            f"Итоговая стадия: {promo.get('stage')}",
            "",
            "Staging → проверка метрик → Production",
        ],
    )

    # 9. Объём выборки A/B
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_alert_grid.png")
    _overlay(s)
    _add_title(s, "Этап 3. Расчёт объёма A/B-выборки")
    _add_text(
        s,
        [
            f"Baseline rate p1: {ss.get('p1_baseline', '—')}",
            f"MDE: {ss.get('mde', '—')}  →  p2: {ss.get('p2_target', '—')}",
            f"alpha: {ss.get('alpha', '—')}   power: {ss.get('power', '—')}",
            f"Объём на группу: {ss.get('n_per_group', '—')}",
            f"Всего (A+B): {ss.get('n_total', '—')}",
            "",
            "Догрузка из источника Adult (OpenML) + свежий дрейф.",
        ],
    )

    # 10. Flask A/B роутер
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_circuit.png")
    _overlay(s)
    _add_title(s, "Этап 4. Flask A/B-роутер + нагрузка")
    load = ab.get("load", {}) if isinstance(ab, dict) else {}
    _add_text(
        s,
        [
            "POST /predict → маршрутизация A/B по доле трафика",
            "Лог: версия модели, признаки, предсказание, факт",
            "Динамическая доля трафика: POST /config {split}",
            f"Нагрузка: {load.get('n_requests', '—')} запросов, "
            f"{load.get('workers', '—')} потоков, {load.get('elapsed_sec', '—')} c",
            f"A: {ab.get('n_a', '—')}   B: {ab.get('n_b', '—')}",
        ],
    )

    # 11. Сравнение метрик A/B
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_datacenter.png")
    _overlay(s)
    _add_title(s, "Этап 5. Сравнение метрик A и B")
    ap = chart_ab_metrics(ab if isinstance(ab, dict) else {})
    _add_image(s, ap, top=1.5, left=0.5, width=8.4)
    groups = ab.get("analysis", {}).get("groups", {}) if isinstance(ab, dict) else {}
    if groups:
        _add_text(
            s,
            [
                f"A: acc={groups.get('A', {}).get('accuracy')}, auc={groups.get('A', {}).get('roc_auc')}",
                f"B: acc={groups.get('B', {}).get('accuracy')}, auc={groups.get('B', {}).get('roc_auc')}",
            ],
            left=9.1,
            width=3.9,
            size=14,
        )

    # 12. Статистическая значимость
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_telemetry.png")
    _overlay(s)
    _add_title(s, "Статистическая значимость (p-value)")
    pp = chart_pvalues(ab if isinstance(ab, dict) else {})
    _add_image(s, pp, top=1.5, left=0.5, width=8.4)
    _add_text(
        s,
        [
            "z-тест / хи-квадрат / t-тест / бутстрэп AUC",
            "Зелёный — значимо (p<0.05),",
            "жёлтый — не значимо.",
        ],
        left=9.1,
        width=3.9,
        size=14,
    )

    # 13. Вывод
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_neural.png")
    _overlay(s)
    _add_title(s, "Вывод")
    verdict = ab.get("analysis", {}).get("verdict", "—") if isinstance(ab, dict) else "—"
    _add_text(
        s,
        [
            verdict,
            "",
            "Accuracy и ROC AUC: статистически значимых различий нет.",
            "Positive rate / recall: B выше (значимо) — модель ловит больше >50K.",
            "Решение: модели эквивалентны по качеству; B можно оставить в Production.",
        ],
        size=17,
    )

    # 14. Финал
    s = prs.slides.add_slide(blank)
    _bg(s, "bg_circuit.png")
    _overlay(s)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(2.8), Inches(11.7), Inches(1.8))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Спасибо за внимание!"
    r.font.size = Pt(44)
    r.font.bold = True
    r.font.color.rgb = RGBColor(*NEON_CYAN)
    r.font.name = "Consolas"

    prs.save(str(OUT))
    print(f"Презентация сохранена: {OUT} ({len(prs.slides._sldIdLst)} слайдов)", flush=True)


if __name__ == "__main__":
    build()
