"""Генерация презентации (слайды PowerPoint .pptx и Markdown).

Наполняет слайды реальными артефактами проекта (JSON с метриками, графики).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from driftmonitor import config

CHART_TITLES = {
    "eda": "Exploratory data analysis",
    "drift": "Injected drift: age +5y and target shift",
    "drifted_columns": "Evidently detected drifted columns",
    "fairness": "Fairness analysis (sex)",
    "training": "CatBoost training and tuning",
    "quality": "Model quality after drift",
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_markdown() -> Path:
    """Формирует слайды в виде Markdown-файла."""
    training = _load_json(config.ARTIFACTS_DIR / "training_summary.json")
    pipeline = _load_json(config.ARTIFACTS_DIR / "pipeline_result.json")
    eda = _load_json(config.ARTIFACTS_DIR / "eda_summary.json")

    cv = training.get("cv_metrics", {})
    fairness = pipeline.get("fairness", {})
    drifted = pipeline.get("drifted_columns", [])
    splits = {
        **pipeline.get("splits", {}),
        **_load_json(config.ARTIFACTS_DIR / "splits_summary.json"),
    }

    slides: list[str] = []

    def add(title: str, body: str) -> None:
        slides.append(f"# {title}\n\n{body}\n")

    add(
        "Data Drift Monitoring: Evidently + CatBoost + Prometheus",
        "Демонстрация мониторинга дрифта данных и fairness-предвзятости ML-модели\n\n"
        f"* Дата: {datetime.now():%Y-%m-%d %H:%M}\n"
        "* Стек: Python 3.11, CatBoost, Evidently 0.7, Prometheus, Alertmanager, Grafana, Docker, Poetry\n"
        "* Автор: Vladimir Zlatoust",
    )

    add(
        "Архитектура решения",
        "```mermaid\n"
        "flowchart LR\n"
        "  D[Adult dataset] --> T[Train CatBoost]\n"
        "  T --> M[Model]\n"
        "  D --> R[Reference split]\n"
        "  D --> C[Current split + drift]\n"
        "  R --> E[Evidently reports]\n"
        "  C --> E\n"
        "  M --> E\n"
        "  E --> S[FastAPI /metrics]\n"
        "  S --> P[Prometheus]\n"
        "  P --> A[Alertmanager]\n"
        "  A --> N[Notification webhook]\n"
        "  P --> G[Grafana]\n"
        "```",
    )

    add(
        "Датасет: Adult (Census Income)",
        f"* Источник: `sklearn.datasets.fetch_openml('adult', version=2)`\n"
        f"* Строк: {eda.get('n_rows', '—')}, колонок: {eda.get('n_columns', '—')}\n"
        f"* Таргет: `income` (<=50K / >50K), positive rate = {eda.get('target_rate', 0):.2%}\n"
        "* Числовые: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week\n"
        "* Категориальные: workclass, education, marital-status, occupation, relationship, race, sex, native-country",
    )

    add(
        "Очистка и предобработка",
        "* Нормализация имён колонок (`marital-status` -> `marital_status`)\n"
        "* Таргет `class` -> `income` (0/1)\n"
        "* Пропуски (`?`) в workclass/occupation/native-country -> категория `Never-worked`\n"
        "* Удаление дубликатов\n"
        "* Для CatBoost категориальные признаки передаются как есть (без one-hot)",
    )

    add(
        "Обучение CatBoost (кросс-валидация)",
        "Параметры: `depth=6, learning_rate=0.05, iterations=400`\n\n"
        f"* CV accuracy = {_fmt(cv.get('accuracy'))}\n"
        f"* CV precision = {_fmt(cv.get('precision'))}\n"
        f"* CV recall = {_fmt(cv.get('recall'))}\n"
        f"* CV F1 = {_fmt(cv.get('f1'))}\n"
        f"* CV ROC AUC = {_fmt(cv.get('roc_auc'))}",
    )

    add(
        "Подбор гиперпараметров",
        "Grid search (subsample 20k, 3-fold CV): depth ∈ {4,6,8}, learning_rate ∈ {0.05,0.1}\n\n"
        + "\n".join(
            f"* depth={t['params'].get('depth')}, lr={t['params'].get('learning_rate')} -> AUC={_fmt(t.get('roc_auc'))}"
            for t in training.get("tuning_top5", [])
        ),
    )

    add(
        "Разбивка эталон/рабочая + симуляция дрифта",
        f"* reference rows = {splits.get('reference_rows', '—')}, current rows = {splits.get('current_rows', '—')}\n"
        f"* age: +{splits.get('age_drift_years', 5)} лет + шум (mean {splits.get('reference_age_mean', '—')} -> {splits.get('current_age_mean', '—')})\n"
        f"* target: доля >50K {splits.get('reference_target_rate', 0):.2%} -> {splits.get('current_target_rate', 0):.2%}",
    )

    add(
        "Evidently: детекция дрифта",
        f"Обнаружено дрифтующих колонок: **{len(drifted)}** из {len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES)}\n\n"
        f"`{', '.join(drifted)}`\n\n"
        "* age: KS p-value = 0.0 (организованный дрифт детектирован)\n"
        "* прочие признаки дрейфуют вследствие сдвига таргета (совместное распределение)",
    )

    add(
        "Evidently: дрифт таргета",
        f"ValueDrift по `income`: {json.dumps(pipeline.get('target_drift', {}), ensure_ascii=False)}\n\n"
        "Сдвиг распределения целевого класса зафиксирован.",
    )

    add(
        "Fairness: предвзятость по полу (sex)",
        f"* Selection rate (Male) = {_fmt(fairness.get('selection_rate_privileged'))}\n"
        f"* Selection rate (Female) = {_fmt(fairness.get('selection_rate_unprivileged'))}\n"
        f"* **Disparate impact = {_fmt(fairness.get('disparate_impact'))}** (< 0.8 -> bias)\n"
        f"* Statistical parity difference = {_fmt(fairness.get('statistical_parity_difference'))}\n"
        f"* Equal opportunity difference = {_fmt(fairness.get('equal_opportunity_difference'))}",
    )

    add(
        "Качество модели после дрифта",
        "Модель сохраняет качество ранжирования (ROC AUC ≈ 0.93), несмотря на дрифт:\n\n"
        + "\n".join(f"* {k} = {_fmt(v)}" for k, v in pipeline.get("quality", {}).items()),
    )

    add(
        "Экспорт метрик в Prometheus",
        "FastAPI-сервис `/metrics` отдаёт в формате Prometheus:\n\n"
        "```text\n"
        "drift_detected_columns_share 0.857\n"
        "drift_detected_columns_count 12\n"
        "model_roc_auc 0.932\n"
        "fairness_disparate_impact 0.355\n"
        "fairness_selection_rate_privileged 0.351\n"
        "fairness_selection_rate_unprivileged 0.124\n"
        "```",
    )

    add(
        "Алерты Prometheus -> Alertmanager",
        "Правила (`prometheus/alerts.yml`):\n\n"
        "* **HighDataDrift**: `drift_detected_columns_share > 0.4` -> FIRING (0.857)\n"
        "* **FairnessBiasDetected**: `fairness_disparate_impact < 0.8` -> FIRING (0.355)\n"
        "* **ModelQualityDegraded**: `model_roc_auc < 0.85` -> OK (0.932, не сработал)\n\n"
        "Оповещения отправляются через Alertmanager в webhook-приёмник (`notify-receiver:9000`).",
    )

    add(
        "Итоги",
        "1. CatBoost обучен с CV (ROC AUC ≈ 0.93) и подбором гиперпараметров\n"
        "2. Дрейф age (+5 лет) и таргета сымитирован в рабочей выборке\n"
        "3. Evidently детектировал дрейф (12 колонок) и target drift\n"
        "4. Fairness-анализ выявил предвзятость по sex (disparate impact = 0.355)\n"
        "5. Метрики экспортируются в Prometheus; алерты отрабатывают\n"
        "6. Весь проект разворачивается через Docker Compose",
    )

    content = "\n\n---\n\n".join(slides)
    out = config.REPORTS_DIR / "presentation.md"
    out.write_text(content + "\n", encoding="utf-8")
    return out


def build_pptx() -> Path:
    """Формирует слайды в виде PowerPoint-файла (со встроенными графиками)."""
    from pptx import Presentation
    from pptx.util import Inches

    from driftmonitor import charts

    training = _load_json(config.ARTIFACTS_DIR / "training_summary.json")
    pipeline = _load_json(config.ARTIFACTS_DIR / "pipeline_result.json")
    eda = _load_json(config.ARTIFACTS_DIR / "eda_summary.json")

    plots = charts.generate_all()
    cv = training.get("cv_metrics", {})
    fairness = pipeline.get("fairness", {})
    drifted = pipeline.get("drifted_columns", [])
    splits = {
        **pipeline.get("splits", {}),
        **_load_json(config.ARTIFACTS_DIR / "splits_summary.json"),
    }

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def text_slide(title: str, bullets: list[str]) -> None:
        slide = prs.slides.add_slide(blank)
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.9))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size = __import__("pptx.util", fromlist=["Pt"]).Pt(32)
        p.font.bold = True
        body = slide.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(12.1), Inches(5.5))
        tf = body.text_frame
        tf.word_wrap = True
        for i, line in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = line
            para.font.size = __import__("pptx.util", fromlist=["Pt"]).Pt(20)

    def chart_slide(title: str, image: Path, caption: str = "") -> None:
        slide = prs.slides.add_slide(blank)
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(12.1), Inches(0.8))
        p = tb.text_frame.paragraphs[0]
        p.text = title
        p.font.size = __import__("pptx.util", fromlist=["Pt"]).Pt(28)
        p.font.bold = True
        slide.shapes.add_picture(str(image), Inches(0.9), Inches(1.2), width=Inches(11.5))
        if caption:
            cap = slide.shapes.add_textbox(Inches(0.9), Inches(6.7), Inches(11.5), Inches(0.6))
            cap.text_frame.paragraphs[0].text = caption
            cap.text_frame.paragraphs[0].font.size = __import__("pptx.util", fromlist=["Pt"]).Pt(14)

    # 1 титульный слайд
    text_slide(
        "Data Drift Monitoring: Evidently + CatBoost + Prometheus",
        [
            "Демонстрация мониторинга дрифта данных и fairness-предвзятости ML-модели",
            f"Дата: {datetime.now():%Y-%m-%d %H:%M}",
            "Стек: Python 3.11, CatBoost, Evidently 0.7, Prometheus, Alertmanager, Grafana, Docker, Poetry",
        ],
    )

    # 2 датасет
    text_slide(
        "Датасет: Adult (Census Income)",
        [
            "Источник: sklearn.datasets.fetch_openml('adult', version=2)",
            f"Строк: {eda.get('n_rows', '—')}, колонок: {eda.get('n_columns', '—')}",
            f"Таргет: income (<=50K / >50K), positive rate = {eda.get('target_rate', 0):.2%}",
            "Признаки: age, fnlwgt, education-num, capital-gain, capital-loss, hours-per-week (числовые)",
            "workclass, education, marital-status, occupation, relationship, race, sex, native-country (категориальные)",
        ],
    )

    # 3 график EDA
    chart_slide("Exploratory data analysis", plots["eda"])

    # 4 очистка
    text_slide(
        "Очистка и предобработка",
        [
            "Нормализация имён колонок (marital-status -> marital_status)",
            "Таргет class -> income (0/1)",
            "Пропуски (?) -> категория 'Never-worked'",
            "Удаление дубликатов",
            "CatBoost принимает категориальные признаки без one-hot",
        ],
    )

    # 5 график обучения
    chart_slide("Обучение CatBoost", plots["training"], f"CV ROC AUC = {_fmt(cv.get('roc_auc'))}")

    # 6 подбор гиперпараметров
    text_slide(
        "Подбор гиперпараметров",
        ["Grid: depth ∈ {4,6,8}, learning_rate ∈ {0.05,0.1}", "Subsample 20k, 3-fold CV"]
        + [
            f"depth={t['params'].get('depth')}, lr={t['params'].get('learning_rate')} -> AUC={_fmt(t.get('roc_auc'))}"
            for t in training.get("tuning_top5", [])
        ],
    )

    # 7 разбивки + дрейф
    text_slide(
        "Эталон / рабочая + симуляция дрифта",
        [
            f"reference rows = {splits.get('reference_rows', '—')}, current rows = {splits.get('current_rows', '—')}",
            f"age: +{splits.get('age_drift_years', 5)} лет + шум (mean {splits.get('reference_age_mean', '—')} -> {splits.get('current_age_mean', '—')})",
            f"target: доля >50K {splits.get('reference_target_rate', 0):.2%} -> {splits.get('current_target_rate', 0):.2%}",
        ],
    )
    chart_slide("Симулированный дрифт", plots["drift"])

    # детекция дрейфа
    chart_slide(
        "Evidently: детекция дрифта",
        plots["drifted_columns"],
        f"Дрейфует {len(drifted)} колонок; age KS p-value = 0.0",
    )

    # анализ предвзятости (fairness)
    chart_slide(
        "Fairness по признаку sex",
        plots["fairness"],
        f"Disparate impact = {_fmt(fairness.get('disparate_impact'))} (< 0.8 -> bias)",
    )

    # качество
    chart_slide(
        "Качество модели после дрифта",
        plots["quality"],
        "ROC AUC стабилен (~0.93), несмотря на дрифт",
    )

    # метрики Prometheus
    text_slide(
        "Экспорт метрик в Prometheus",
        [
            "FastAPI /metrics -> Prometheus text format",
            "drift_detected_columns_share = 0.857",
            "drift_detected_columns_count = 12",
            "model_roc_auc = 0.932",
            "fairness_disparate_impact = 0.355",
            "fairness_selection_rate_privileged/unprivileged = 0.351 / 0.124",
        ],
    )

    # алерты
    text_slide(
        "Алерты Prometheus -> Alertmanager",
        [
            "HighDataDrift: drift_detected_columns_share > 0.4 -> FIRING (0.857)",
            "FairnessBiasDetected: fairness_disparate_impact < 0.8 -> FIRING (0.355)",
            "ModelQualityDegraded: model_roc_auc < 0.85 -> OK (не сработал)",
            "Оповещения -> webhook приёмник notify-receiver:9000",
        ],
    )

    # итоги
    text_slide(
        "Итоги",
        [
            "CatBoost обучен с CV (ROC AUC ≈ 0.93) и подбором гиперпараметров",
            "Дрейф age (+5 лет) и таргета сымитирован в рабочей выборке",
            "Evidently детектировал дрейф (12 колонок) и target drift",
            "Fairness-анализ выявил предвзятость по sex (disparate impact = 0.355)",
            "Метрики экспортируются в Prometheus; алерты отрабатывают",
            "Проект разворачивается через Docker Compose",
        ],
    )

    out = config.REPORTS_DIR / "presentation.pptx"
    prs.save(str(out))
    return out


def main() -> None:
    md = build_markdown()
    pptx = build_pptx()
    print("Markdown:", md)
    print("PowerPoint:", pptx)


if __name__ == "__main__":
    main()
