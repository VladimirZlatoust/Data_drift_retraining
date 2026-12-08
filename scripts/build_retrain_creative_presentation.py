"""Сборка креативной Hi-Tech презентации по циклу мониторинг -> переобучение -> A/B.

Генерирует дополнительные IT-фоны (1920x1080) в стиле ``reports/hitech_assets``
(MLOps pipeline, Model Registry, A/B Traffic Split, Statistical Matrix),
обновлённые Hi-Tech графики по актуальным ``artifacts/*.json`` и собирает
``reports/presentation_retrain_creative.pptx`` (14 слайдов, 16:9), сохраняя
разбивку по слайдам и содержание базовой презентации ``presentation_retrain_hitech.pptx``.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from driftmonitor import config

ROOT = config.PROJECT_ROOT
ASSETS = ROOT / "reports" / "hitech_assets"
PLOTS = ROOT / "reports" / "plots_retrain_creative"
PLOTS.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "reports" / "presentation_retrain_creative.pptx"

# Единая Hi-Tech палитра (в стиле presentation_hitech.pptx).
BG_DEEP = (8, 12, 26)
CARD_DARK = (14, 22, 46)       # #0E162E — основная стеклянная панель
CARD_ELEV = (18, 28, 56)       # #121C38 — KPI-карточка
CYAN = (0, 240, 255)           # #00F0FF — главный неон
PURPLE = (168, 85, 247)        # #A855F7 — акцент AutoML / MLflow
GREEN = (16, 185, 129)         # #10B981 — норма / Production / значимо
AMBER = (245, 158, 11)         # #F59E0B — предупреждение / Staging
ROSE = (244, 63, 94)           # #F43F5E — алерт / дрейф / B-серия
WHITE = (241, 245, 249)        # #F1F5F9 — основной текст
MUTED = (148, 163, 184)        # #94A3B8 — подписи и метаданные
DIM_LINE = (30, 46, 84)        # #1E2E54 — тонкая сетка

FONT_HEAD = "Segoe UI"
FONT_MONO = "Consolas"

plt.rcParams.update(
    {
        "figure.facecolor": "#0E162E",
        "axes.facecolor": "#0B1124",
        "axes.edgecolor": "#1E3A5F",
        "axes.labelcolor": "#E2E8F0",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#E2E8F0",
        "text.color": "#F1F5F9",
        "grid.color": "#1E2E54",
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
    }
)


def _load(name: str) -> dict[str, Any]:
    """Читает JSON-артефакт проекта."""
    path = config.ARTIFACTS_DIR / name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Генерация 4 дополнительных IT-фонов 1920x1080 в стиле hitech_assets
# ---------------------------------------------------------------------------


def _base_canvas(w: int = 1920, h: int = 1080, tint: tuple[int, int, int] = (10, 24, 52)) -> Image.Image:
    """Создаёт тёмный радиальный градиент с тонкой технологической сеткой."""
    y, x = np.ogrid[0:h, 0:w]
    cx, cy = w * 0.65, h * 0.42
    dist = np.sqrt(((x - cx) / (w * 0.7)) ** 2 + ((y - cy) / (h * 0.7)) ** 2)
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** 1.6

    arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        arr[:, :, c] = BG_DEEP[c] + falloff * tint[c]

    # Едва заметная перспектива технологической сетки
    arr[::64, :, 0] += 5
    arr[::64, :, 1] += 12
    arr[::64, :, 2] += 20
    arr[:, ::64, 0] += 5
    arr[:, ::64, 1] += 12
    arr[:, ::64, 2] += 20

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _glow_layer(w: int, h: int, draw_fn: Any, blur: float = 12.0) -> Image.Image:
    """Рисует светящийся неоновый слой с гауссовым размытием."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw_fn(draw)
    blurred = layer.filter(ImageFilter.GaussianBlur(radius=blur))
    return Image.alpha_composite(blurred, layer)


def generate_extra_backgrounds() -> dict[str, Path]:
    """Генерирует 4 новых IT-фона 1920x1080 в reports/hitech_assets."""
    w, h = 1920, 1080
    out: dict[str, Path] = {}

    # 1. bg_pipeline.png — узлы MLOps-конвейера и потоки данных
    p1 = ASSETS / "bg_pipeline.png"
    base = _base_canvas(w, h, tint=(8, 42, 68))

    def _draw_pipeline(d: ImageDraw.ImageDraw) -> None:
        rng = np.random.default_rng(101)
        # Диагональные световые шины данных
        for offset in range(-200, 1400, 140):
            pts = [
                (0, offset),
                (520, offset + 120),
                (960, offset + 120),
                (1420, offset - 60),
                (1920, offset - 60),
            ]
            d.line(pts, fill=(0, 240, 255, 75), width=2)
        # Узлы оркестрации DAG
        nodes = [
            (280, 320), (620, 240), (620, 560), (980, 380),
            (1320, 260), (1320, 620), (1640, 440), (1560, 820),
        ]
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (5, 7)]
        for i, j in edges:
            d.line([nodes[i], nodes[j]], fill=(168, 85, 247, 130), width=3)
        for nx, ny in nodes:
            d.ellipse((nx - 26, ny - 26, nx + 26, ny + 26), outline=(0, 240, 255, 190), width=3)
            d.ellipse((nx - 10, ny - 10, nx + 10, ny + 10), fill=(0, 240, 255, 220))
        # Мелкие частицы телеметрии
        for _ in range(90):
            px, py = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(2, 5))
            d.ellipse((px - r, py - r, px + r, py + r), fill=(0, 240, 255, 120))

    img1 = Image.alpha_composite(base.convert("RGBA"), _glow_layer(w, h, _draw_pipeline, 10.0)).convert("RGB")
    img1.save(p1)
    out["bg_pipeline.png"] = p1

    # 2. bg_registry.png — гексагональная матрица хранилища версий MLflow
    p2 = ASSETS / "bg_registry.png"
    base2 = _base_canvas(w, h, tint=(38, 16, 72))

    def _draw_registry(d: ImageDraw.ImageDraw) -> None:
        r = 56
        dx = r * 1.732
        dy = r * 1.5
        for row in range(12):
            for col in range(22):
                cx = col * dx + (dx / 2 if row % 2 else 0)
                cy = row * dy
                # Свечение сильнее справа и в центре
                dist = math.hypot(cx - 1350, cy - 460)
                if dist > 780:
                    continue
                alpha = int(max(25, 155 * (1 - dist / 780)))
                pts = [
                    (cx + r * 0.88 * math.cos(math.radians(60 * k - 30)),
                     cy + r * 0.88 * math.sin(math.radians(60 * k - 30)))
                    for k in range(6)
                ]
                color = (168, 85, 247, alpha) if (row + col) % 3 else (0, 240, 255, alpha)
                d.polygon(pts, outline=color, width=2)
        # Вертикальные каналы версий
        for vx in [1240, 1420, 1600]:
            d.line([(vx, 120), (vx, 960)], fill=(16, 185, 129, 90), width=2)
            for vy in [260, 480, 700]:
                d.ellipse((vx - 12, vy - 12, vx + 12, vy + 12), fill=(16, 185, 129, 170))

    img2 = Image.alpha_composite(base2.convert("RGBA"), _glow_layer(w, h, _draw_registry, 9.0)).convert("RGB")
    img2.save(p2)
    out["bg_registry.png"] = p2

    # 3. bg_ab_split.png — раздвоение трафика A (Cyan) и B (Rose)
    p3 = ASSETS / "bg_ab_split.png"
    base3 = _base_canvas(w, h, tint=(24, 24, 58))

    def _draw_ab_split(d: ImageDraw.ImageDraw) -> None:
        xs = np.linspace(0, w, 240)
        for k in range(7):
            amp = 32 + k * 14
            phase = k * 0.45
            # Поток A уходит вверх (Cyan)
            ys_a = 540 - (xs / w) ** 1.35 * (220 + k * 24) + np.sin(xs / 140 + phase) * amp * 0.5
            pts_a = list(zip(xs.tolist(), ys_a.tolist(), strict=False))
            d.line(pts_a, fill=(0, 240, 255, 95), width=2)
            # Поток B уходит вниз (Rose)
            ys_b = 540 + (xs / w) ** 1.35 * (220 + k * 24) + np.cos(xs / 140 + phase) * amp * 0.5
            pts_b = list(zip(xs.tolist(), ys_b.tolist(), strict=False))
            d.line(pts_b, fill=(244, 63, 94, 95), width=2)
        # Узел маршрутизатора по центру слева
        d.ellipse((320, 470, 460, 610), outline=(0, 240, 255, 190), width=3)
        d.ellipse((355, 505, 425, 575), outline=(244, 63, 94, 180), width=2)

    img3 = Image.alpha_composite(base3.convert("RGBA"), _glow_layer(w, h, _draw_ab_split, 11.0)).convert("RGB")
    img3.save(p3)
    out["bg_ab_split.png"] = p3

    # 4. bg_stats_wave.png — статистические распределения и доверительные полосы
    p4 = ASSETS / "bg_stats_wave.png"
    base4 = _base_canvas(w, h, tint=(12, 46, 56))

    def _draw_stats(d: ImageDraw.ImageDraw) -> None:
        xs = np.linspace(0, w, 300)
        curves = [
            (680, 220, 320, (0, 240, 255, 120)),
            (1180, 240, 360, (16, 185, 129, 120)),
            (1420, 190, 260, (245, 158, 11, 100)),
        ]
        for mu, sigma, peak, col in curves:
            ys = 840 - peak * np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
            pts = list(zip(xs.tolist(), ys.tolist(), strict=False))
            d.line(pts, fill=col, width=3)
            # Вертикальные маркеры доверительного интервала
            for bound in (mu - 1.96 * sigma * 0.5, mu + 1.96 * sigma * 0.5):
                d.line([(bound, 360), (bound, 880)], fill=(col[0], col[1], col[2], 65), width=2)
        # Тонкие горизонтальные уровни значимости
        for gy in [420, 560, 700, 840]:
            d.line([(120, gy), (1800, gy)], fill=(30, 58, 95, 90), width=1)

    img4 = Image.alpha_composite(base4.convert("RGBA"), _glow_layer(w, h, _draw_stats, 10.0)).convert("RGB")
    img4.save(p4)
    out["bg_stats_wave.png"] = p4

    return out


# ---------------------------------------------------------------------------
# Обновлённые Hi-Tech графики (высокий DPI, прозрачная стилистика карточек)
# ---------------------------------------------------------------------------


def chart_intervals_creative(automl: dict[str, Any]) -> Path | None:
    """Строит Lollipop + 95% CI график для интервальной оценки алгоритмов AutoML."""
    rows = automl.get("interval_estimates", [])
    if not rows:
        return None
    rows = rows[:5]
    names = [r["algorithm"] for r in rows][::-1]
    means = [r["mean"] for r in rows][::-1]
    lows = [r["ci_low"] for r in rows][::-1]
    highs = [r["ci_high"] for r in rows][::-1]
    colors = ["#94A3B8", "#F59E0B", "#10B981", "#A855F7", "#00F0FF"]

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    y = np.arange(len(names))

    # Фоновые направляющие полосы
    ax.hlines(y, min(lows) - 0.015, means, color=colors, alpha=0.35, lw=10, capstyle="round")
    # 95% доверительный интервал (толстая неоновая линия + засечки)
    for yi, lo, hi, m, c in zip(y, lows, highs, means, colors, strict=False):
        ax.plot([lo, hi], [yi, yi], color=c, lw=3.8, solid_capstyle="round", zorder=3)
        ax.plot([lo, lo], [yi - 0.14, yi + 0.14], color=c, lw=2.0, zorder=3)
        ax.plot([hi, hi], [yi - 0.14, yi + 0.14], color=c, lw=2.0, zorder=3)
        ax.scatter([m], [yi], color="#0E162E", edgecolor=c, s=110, lw=2.6, zorder=4)
        ax.text(
            hi + 0.0025,
            yi,
            f"{m:.4f}  [{lo:.4f}, {hi:.4f}]",
            va="center",
            color="#F1F5F9" if yi == len(names) - 1 else "#CBD5E1",
            fontsize=9.5,
            fontweight="bold" if yi == len(names) - 1 else "normal",
        )

    ax.axvline(0.85, color="#F43F5E", ls="--", lw=1.3, alpha=0.75, label="Порог Production (0.85)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("ROC AUC (бутстрэп, 95% ДИ)", fontsize=10.5)
    ax.set_title("Интервальная оценка алгоритмов AutoML (n_boot = 2000)", color="#00F0FF", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(min(lows) - 0.018, max(highs) + 0.036)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", facecolor="#0E162E", edgecolor="#1E3A5F", labelcolor="#F1F5F9", fontsize=9)
    fig.tight_layout()
    p = PLOTS / "retrain_intervals_creative.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def chart_ab_metrics_creative(ab: dict[str, Any]) -> Path | None:
    """Строит группированный график A vs B с подписями значений и дельтами."""
    groups = ab.get("analysis", {}).get("groups", {})
    if "A" not in groups or "B" not in groups:
        return None
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC AUC"]
    a = [groups["A"].get(m, 0.0) for m in metrics]
    b = [groups["B"].get(m, 0.0) for m in metrics]
    x = np.arange(len(metrics))
    w = 0.36

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    bars_a = ax.bar(x - w / 2, a, width=w, label="A — baseline CatBoost", color="#00F0FF", alpha=0.92, edgecolor="#0E162E", lw=1.2)
    bars_b = ax.bar(x + w / 2, b, width=w, label="B — retrained PyCaret", color="#F43F5E", alpha=0.92, edgecolor="#0E162E", lw=1.2)

    for bar, val in zip(bars_a, a, strict=False):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", color="#00F0FF", fontsize=8.8, fontweight="bold")
    for bar, val in zip(bars_b, b, strict=False):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", color="#FDA4AF", fontsize=8.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Значение метрики", fontsize=10.5)
    ax.set_title("Сравнение метрик A vs B на рабочем потоке", color="#00F0FF", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", facecolor="#0E162E", edgecolor="#1E3A5F", labelcolor="#F1F5F9", fontsize=9.5)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p = PLOTS / "retrain_ab_metrics_creative.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


def chart_pvalues_creative(ab: dict[str, Any]) -> Path | None:
    """Строит горизонтальную диаграмму p-value с порогом alpha = 0.05."""
    tests = ab.get("analysis", {}).get("tests", {})
    if not tests:
        return None
    mapping = [
        ("accuracy", "Accuracy (z-тест)"),
        ("chi_square_accuracy", "Accuracy (хи-квадрат)"),
        ("roc_auc", "ROC AUC (бутстрэп)"),
        ("positive_rate", "Positive rate (z-тест)"),
        ("ttest_proba", "Вероятности (t-тест)"),
    ]
    labels, pvals = [], []
    for key, label in mapping:
        if key in tests:
            labels.append(label)
            pvals.append(float(tests[key].get("p_value", 1.0)))
    if not labels:
        return None

    y = np.arange(len(labels))[::-1]
    colors = ["#10B981" if p < 0.05 else "#F59E0B" for p in pvals]

    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    bars = ax.barh(y, [max(p, 0.008) for p in pvals], color=colors, alpha=0.9, height=0.55)
    ax.axvline(0.05, color="#F43F5E", ls="--", lw=1.8, label="Уровень значимости alpha = 0.05")
    ax.axvspan(0, 0.05, color="#10B981", alpha=0.10)

    for bar, p in zip(bars, pvals, strict=False):
        tag = "значимо" if p < 0.05 else "не значимо"
        txt = f"p = {p:.4f} ({tag})" if p >= 0.0001 else f"p < 0.0001 ({tag})"
        ax.text(
            max(p, 0.008) + 0.02,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            color="#10B981" if p < 0.05 else "#FDE68A",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("p-value", fontsize=10.5)
    ax.set_title("Статистическая значимость различий A vs B", color="#00F0FF", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="lower right", facecolor="#0E162E", edgecolor="#1E3A5F", labelcolor="#F1F5F9", fontsize=9.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p = PLOTS / "retrain_pvalues_creative.png"
    fig.savefig(p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------
# Примитивы вёрстки (в стиле presentation_hitech.pptx)
# ---------------------------------------------------------------------------


def _set_alpha(shape: Any, pct: int) -> None:
    """Устанавливает прозрачность заливки фигуры (pct от 0 до 100, где 100 = непрозрачно)."""
    srgb = shape.fill.fore_color._xFill
    # Удаляем старый alpha, если есть
    for old in list(srgb):
        if old.tag.endswith("alpha"):
            srgb.remove(old)
    alpha = srgb.makeelement(qn("a:alpha"), {"val": str(int(pct * 1000))})
    srgb.append(alpha)


def _add_bg(slide: Any, img_name: str, dim_alpha: int = 58) -> None:
    """Добавляет IT-фон 16:9 и полупрозрачную тёмную вуаль для высокой контрастности."""
    path = ASSETS / img_name
    if path.exists():
        slide.shapes.add_picture(str(path), 0, 0, width=Inches(13.333), height=Inches(7.5))
    veil = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    veil.line.fill.background()
    veil.fill.solid()
    veil.fill.fore_color.rgb = RGBColor(*BG_DEEP)
    _set_alpha(veil, dim_alpha)


def _add_chrome(
    slide: Any,
    section_tag: str,
    title: str,
    slide_num: int,
    total_slides: int = 14,
    accent: tuple[int, int, int] = CYAN,
) -> None:
    """Добавляет фирменную шапку Hi-Tech: верхнюю неоновую полосу, тег, заголовок и счётчик."""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.065))
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor(*accent)

    # Тег раздела (// 01 / ...)
    tb_tag = slide.shapes.add_textbox(Inches(0.65), Inches(0.24), Inches(9.5), Inches(0.32))
    tf_tag = tb_tag.text_frame
    tf_tag.margin_left = tf_tag.margin_top = tf_tag.margin_right = tf_tag.margin_bottom = 0
    r_tag = tf_tag.paragraphs[0].add_run()
    r_tag.text = section_tag
    r_tag.font.name = FONT_MONO
    r_tag.font.size = Pt(11.5)
    r_tag.font.bold = True
    r_tag.font.color.rgb = RGBColor(*accent)

    # Основной заголовок
    tb_title = slide.shapes.add_textbox(Inches(0.65), Inches(0.55), Inches(11.2), Inches(0.65))
    tf_title = tb_title.text_frame
    tf_title.margin_left = tf_title.margin_top = tf_title.margin_right = tf_title.margin_bottom = 0
    tf_title.word_wrap = True
    r_t = tf_title.paragraphs[0].add_run()
    r_t.text = title
    r_t.font.name = FONT_HEAD
    r_t.font.size = Pt(27)
    r_t.font.bold = True
    r_t.font.color.rgb = RGBColor(*WHITE)

    # Номер слайда справа (02 / 14)
    tb_num = slide.shapes.add_textbox(Inches(11.55), Inches(0.30), Inches(1.15), Inches(0.4))
    tf_num = tb_num.text_frame
    tf_num.margin_left = tf_num.margin_top = tf_num.margin_right = tf_num.margin_bottom = 0
    p_num = tf_num.paragraphs[0]
    p_num.alignment = PP_ALIGN.RIGHT
    r_n = p_num.add_run()
    r_n.text = f"{slide_num:02d} / {total_slides:02d}"
    r_n.font.name = FONT_MONO
    r_n.font.size = Pt(12)
    r_n.font.bold = True
    r_n.font.color.rgb = RGBColor(*MUTED)


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    border_color: tuple[int, int, int] = CYAN,
    fill_color: tuple[int, int, int] = CARD_DARK,
    fill_alpha: int = 88,
    border_pt: float = 1.25,
    rounded: bool = True,
) -> Any:
    """Рисует полупрозрачную «стеклянную» карточку с неоновой рамкой."""
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        with contextlib.suppress(Exception):
            shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(*fill_color)
    _set_alpha(shp, fill_alpha)
    shp.line.color.rgb = RGBColor(*border_color)
    shp.line.width = Pt(border_pt)
    return shp


def _add_kpi_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    value: str,
    subtitle: str,
    accent: tuple[int, int, int] = CYAN,
    value_size: int = 26,
) -> None:
    """Рисует KPI-карточку (заголовок-метка, крупное значение, пояснение)."""
    _add_card(slide, left, top, width, height, border_color=accent, fill_color=CARD_ELEV, fill_alpha=90)
    # Верхняя тонкая акцентная полоска внутри карточки
    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left + 0.16), Inches(top + 0.12), Inches(0.55), Inches(0.05)
    )
    strip.line.fill.background()
    strip.fill.solid()
    strip.fill.fore_color.rgb = RGBColor(*accent)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.22), Inches(width - 0.36), Inches(height - 0.32))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label
    r1.font.name = FONT_MONO
    r1.font.size = Pt(10.5)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(*MUTED)
    p1.space_after = Pt(4)

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = value
    r2.font.name = FONT_MONO
    r2.font.size = Pt(value_size)
    r2.font.bold = True
    r2.font.color.rgb = RGBColor(*accent)
    p2.space_after = Pt(4)

    if subtitle:
        p3 = tf.add_paragraph()
        r3 = p3.add_run()
        r3.text = subtitle
        r3.font.name = FONT_HEAD
        r3.font.size = Pt(11.5)
        r3.font.color.rgb = RGBColor(*WHITE)


def _add_bullets(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    accent: tuple[int, int, int] = CYAN,
    font_size: int = 15,
    space_after: int = 10,
) -> None:
    """Добавляет список буллетов с цветным маркером и опциональным жирным префиксом."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)

        rm = p.add_run()
        rm.text = "▸ "
        rm.font.name = FONT_MONO
        rm.font.size = Pt(font_size)
        rm.font.bold = True
        rm.font.color.rgb = RGBColor(*accent)

        if lead:
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT_HEAD
            rl.font.size = Pt(font_size)
            rl.font.bold = True
            rl.font.color.rgb = RGBColor(*WHITE)

        rb = p.add_run()
        rb.text = body
        rb.font.name = FONT_HEAD
        rb.font.size = Pt(font_size)
        rb.font.color.rgb = RGBColor(*WHITE if not lead else (218, 226, 240))


def _add_badge(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    accent: tuple[int, int, int] = CYAN,
    font_size: int = 12,
) -> None:
    """Рисует компактный бейдж / чип (например, имя технологии или дрейфующего признака)."""
    shp = _add_card(slide, left, top, width, height, border_color=accent, fill_color=CARD_ELEV, fill_alpha=92, border_pt=1.0)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MONO
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = RGBColor(*WHITE)


def _add_arrow_right(slide: Any, left: float, top: float, width: float = 0.32, height: float = 0.28, color: tuple[int, int, int] = CYAN) -> None:
    """Рисует неоновую стрелку вправо между блоками схемы."""
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    arr.line.fill.background()
    arr.fill.solid()
    arr.fill.fore_color.rgb = RGBColor(*color)


def _add_picture_fit(slide: Any, path: Path | None, box_left: float, box_top: float, box_w: float, box_h: float) -> None:
    """Вписывает изображение в контейнер с сохранением пропорций и центрированием."""
    if not path or not path.exists():
        return
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = box_w / box_h
    if ratio > box_ratio:
        w = box_w
        h = box_w / ratio
    else:
        h = box_h
        w = box_h * ratio
    left = box_left + (box_w - w) / 2
    top = box_top + (box_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


# ---------------------------------------------------------------------------
# Сборка 14 слайдов креативной презентации
# ---------------------------------------------------------------------------


def build() -> None:
    generate_extra_backgrounds()

    automl = _load("automl_result.json")
    pipeline = _load("retrain_pipeline_result.json")
    ab = pipeline.get("ab", {}) if isinstance(pipeline, dict) else {}
    if not ab:
        ab = {"analysis": _load("ab_analysis.json")}
    drift = _load("drift_check.json")
    reg = _load("registry_result.json")
    promo = _load("promotion_result.json")
    ss = ab.get("sample_size", {}) if isinstance(ab, dict) else {}
    load_info = ab.get("load", {}) if isinstance(ab, dict) else {}
    analysis = ab.get("analysis", {}) if isinstance(ab, dict) else {}
    groups = analysis.get("groups", {}) if isinstance(analysis, dict) else {}
    tests = analysis.get("tests", {}) if isinstance(analysis, dict) else {}

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =======================================================================
    # СЛАЙД 1. Титул
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_neural.png", dim_alpha=46)
    # Неоновая верхняя и нижняя рамки
    top_bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.08))
    top_bar.line.fill.background()
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = RGBColor(*CYAN)

    _add_card(s, 0.80, 1.25, 11.73, 5.05, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=86, border_pt=1.5)
    # Левая вертикальная неоновая полоса акцента
    vbar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.80), Inches(1.25), Inches(0.10), Inches(5.05))
    vbar.line.fill.background()
    vbar.fill.solid()
    vbar.fill.fore_color.rgb = RGBColor(*CYAN)

    tb = s.shapes.add_textbox(Inches(1.25), Inches(1.65), Inches(10.9), Inches(2.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "// AUTOMATED MLOPS LIFECYCLE · DATA DRIFT → RETRAINING → A/B TESTING"
    r0.font.name = FONT_MONO
    r0.font.size = Pt(13)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(*CYAN)
    p0.space_after = Pt(14)

    p1 = tf.add_paragraph()
    r1 = p1.add_run()
    r1.text = "ML-процесс:\nмониторинг → переобучение → A/B-тест"
    r1.font.name = FONT_HEAD
    r1.font.size = Pt(40)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(*WHITE)
    p1.space_after = Pt(16)

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = "Evidently · Airflow · PyCaret · MLflow · Flask"
    r2.font.name = FONT_MONO
    r2.font.size = Pt(19)
    r2.font.bold = True
    r2.font.color.rgb = RGBColor(*PURPLE)

    # Пять чипов стека внизу титульной карточки
    stack = [
        ("Evidently", CYAN),
        ("Airflow", PURPLE),
        ("PyCaret", GREEN),
        ("MLflow", AMBER),
        ("Flask", ROSE),
    ]
    for idx, (label, col) in enumerate(stack):
        _add_badge(s, 1.25 + idx * 2.15, 5.25, 1.95, 0.52, label, accent=col, font_size=13)

    # =======================================================================
    # СЛАЙД 2. Цель и архитектура (визуальная схема из 5 блоков + стрелки)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_pipeline.png", dim_alpha=54)
    _add_chrome(s, "// 01 / ARCHITECTURE & GOAL", "Цель и архитектура", 2, accent=CYAN)

    # Верхняя вводная строка-баннер
    _add_card(s, 0.65, 1.42, 12.03, 0.72, border_color=CYAN, fill_color=CARD_ELEV, fill_alpha=88)
    tb = s.shapes.add_textbox(Inches(0.90), Inches(1.56), Inches(11.5), Inches(0.45))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = "Полный production-цикл автоматического переобучения при data drift:"
    r.font.name = FONT_HEAD
    r.font.size = Pt(17)
    r.font.bold = True
    r.font.color.rgb = RGBColor(*WHITE)

    steps = [
        ("01", "МОНИТОРИНГ", "Мониторинг дрифта (Evidently) + алерты (Prometheus/Grafana)", CYAN),
        ("02", "AIRFLOW DAG", "Airflow DAG: drift > threshold → запуск переобучения", PURPLE),
        ("03", "AUTOML", "AutoML PyCaret: 5 алгоритмов + кросс-валидация + интервальная оценка", GREEN),
        ("04", "REGISTRY", "MLflow Registry: Staging → Production", AMBER),
        ("05", "A/B-ТЕСТ", "A/B-тест (Flask): расчёт объёма, нагрузка, статистика", ROSE),
    ]
    card_w = 2.16
    gap = 0.31
    for i, (num, tag, desc, col) in enumerate(steps):
        x = 0.65 + i * (card_w + gap)
        _add_card(s, x, 2.45, card_w, 4.35, border_color=col, fill_color=CARD_DARK, fill_alpha=90, border_pt=1.5)
        # Номер этапа в круге-бейдж
        _add_badge(s, x + 0.18, 2.68, 0.62, 0.44, num, accent=col, font_size=14)
        tb_s = s.shapes.add_textbox(Inches(x + 0.18), Inches(3.28), Inches(card_w - 0.36), Inches(3.3))
        tf_s = tb_s.text_frame
        tf_s.word_wrap = True
        p_t = tf_s.paragraphs[0]
        r_t = p_t.add_run()
        r_t.text = tag
        r_t.font.name = FONT_MONO
        r_t.font.size = Pt(12.5)
        r_t.font.bold = True
        r_t.font.color.rgb = RGBColor(*col)
        p_t.space_after = Pt(10)

        p_d = tf_s.add_paragraph()
        r_d = p_d.add_run()
        r_d.text = f"{i + 1}. {desc}"
        r_d.font.name = FONT_HEAD
        r_d.font.size = Pt(13.5)
        r_d.font.color.rgb = RGBColor(*WHITE)

        if i < len(steps) - 1:
            _add_arrow_right(s, x + card_w + 0.04, 4.45, width=0.23, height=0.24, color=col)

    # =======================================================================
    # СЛАЙД 3. Мониторинг и сработка алертов (как слайд 14 в presentation_hitech)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_telemetry.png", dim_alpha=54)
    _add_chrome(s, "// 02 / MONITORING & ALERTS", "Мониторинг и сработка алертов", 3, accent=ROSE)

    # Левая карточка со скриншотом Grafana
    _add_card(s, 0.65, 1.42, 8.45, 5.55, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    gpath = ASSETS / "grafana_dashboard.png"
    _add_picture_fit(s, gpath if gpath.exists() else None, 0.78, 1.54, 8.19, 5.31)

    # Правая колонка: KPI-карточки + панель состава метрик
    drift_pct = f"{drift.get('drift_share', 0) * 100:.1f}%"
    _add_kpi_card(s, 9.32, 1.42, 3.36, 1.55, "DRIFTED COLUMNS", drift_pct, "Порог сработки: 40.0%", accent=ROSE, value_size=30)
    _add_kpi_card(s, 9.32, 3.17, 3.36, 1.68, "АЛЕРТЫ FIRING", "2 ACTIVE", "HighDataDrift, FairnessBiasDetected", accent=AMBER, value_size=22)
    _add_card(s, 9.32, 5.05, 3.36, 1.92, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        9.50,
        5.22,
        3.00,
        1.65,
        [
            ("Grafana:", "Prediction Drift, PSI, ROC AUC, Fairness"),
            ("Алерты firing:", "HighDataDrift, FairnessBiasDetected"),
        ],
        accent=CYAN,
        font_size=12.5,
        space_after=8,
    )

    # =======================================================================
    # СЛАЙД 4. Этап 1. Проверка дрифта (триггер)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_alert_grid.png", dim_alpha=56)
    _add_chrome(s, "// 03 / STAGE 1 · DRIFT TRIGGER", "Этап 1. Проверка дрифта (триггер)", 4, accent=ROSE)

    dc = drift.get("drifted_columns", [])
    n_drifted = len(dc)
    n_total_cols = len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES)

    # 4 KPI-карточки в верхнем ряду
    _add_kpi_card(s, 0.65, 1.45, 2.82, 1.55, "ДРЕЙФ ОБНАРУЖЕН", str(drift.get("drift_detected")), "Статус Evidently", accent=ROSE, value_size=26)
    _add_kpi_card(s, 3.72, 1.45, 2.82, 1.55, "ДОЛЯ ДРЕЙФУЮЩИХ", drift_pct, f"Признаков: {n_drifted} / {n_total_cols}", accent=AMBER, value_size=26)
    _add_kpi_card(s, 6.79, 1.45, 2.82, 1.55, "ПОРОГ (THRESHOLD)", str(drift.get("threshold")), "ALERT_HIGH_DRIFT", accent=CYAN, value_size=26)
    _add_kpi_card(s, 9.86, 1.45, 2.82, 1.55, "ПЕРЕОБУЧЕНИЕ ЗАПУЩЕНО", str(drift.get("trigger_retrain")), "Триггер сработал", accent=GREEN, value_size=26)

    # Нижняя карточка: матрица бейджей дрейфующих признаков (12/14)
    _add_card(s, 0.65, 3.28, 12.03, 3.65, border_color=ROSE, fill_color=CARD_DARK, fill_alpha=90)
    tb_h = s.shapes.add_textbox(Inches(0.95), Inches(3.48), Inches(11.4), Inches(0.45))
    rh = tb_h.text_frame.paragraphs[0].add_run()
    rh.text = f"Дрейфующие признаки ({n_drifted}/{n_total_cols}):"
    rh.font.name = FONT_HEAD
    rh.font.size = Pt(18)
    rh.font.bold = True
    rh.font.color.rgb = RGBColor(*WHITE)

    # Сетка 4 x 3 бейджей для всех 12 признаков
    cols_grid = 4
    badge_w, badge_h = 2.68, 0.64
    for idx, feat in enumerate(dc[:12]):
        r_idx, c_idx = divmod(idx, cols_grid)
        bx = 0.95 + c_idx * (badge_w + 0.22)
        by = 4.10 + r_idx * (badge_h + 0.24)
        col = ROSE if feat in ("age", "education_num", "capital_gain", "hours_per_week") else AMBER
        _add_badge(s, bx, by, badge_w, badge_h, feat, accent=col, font_size=13)

    # =======================================================================
    # СЛАЙД 5. Airflow DAG: drift_retraining_ab (интерактивная визуальная схема DAG)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_circuit.png", dim_alpha=54)
    _add_chrome(s, "// 04 / ORCHESTRATION · AIRFLOW", "Airflow DAG: drift_retraining_ab", 5, accent=PURPLE)

    # Верхняя карточка со схемой графа DAG
    _add_card(s, 0.65, 1.45, 12.03, 2.75, border_color=PURPLE, fill_color=CARD_DARK, fill_alpha=90)
    # Узлы основной ветки: check_drift -> decide -> retrain -> ab_test
    _add_badge(s, 0.98, 2.05, 2.25, 0.80, "check_drift", accent=CYAN, font_size=14)
    _add_arrow_right(s, 3.33, 2.33, 0.34, 0.24, CYAN)
    _add_badge(s, 3.77, 2.05, 2.35, 0.80, "decide (branch)", accent=AMBER, font_size=13.5)
    _add_arrow_right(s, 6.22, 2.15, 0.34, 0.24, GREEN)
    _add_badge(s, 6.66, 1.75, 2.30, 0.72, "retrain", accent=GREEN, font_size=14)
    _add_arrow_right(s, 9.06, 1.99, 0.34, 0.24, GREEN)
    _add_badge(s, 9.50, 1.75, 2.80, 0.72, "ab_test", accent=ROSE, font_size=14)
    # Альтернативная ветка: no_retrain
    _add_badge(s, 6.66, 3.10, 2.30, 0.68, "no_retrain", accent=MUTED, font_size=13.5)
    tb_br = s.shapes.add_textbox(Inches(4.55), Inches(3.25), Inches(2.05), Inches(0.4))
    r_br = tb_br.text_frame.paragraphs[0].add_run()
    r_br.text = "без дрифта ──▶"
    r_br.font.name = FONT_MONO
    r_br.font.size = Pt(11.5)
    r_br.font.color.rgb = RGBColor(*MUTED)

    # Нижняя карточка с описанием логики и путём к файлу
    _add_card(s, 0.65, 4.45, 12.03, 2.48, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        0.95,
        4.68,
        11.4,
        2.10,
        [
            ("Цепочка:", "check_drift → decide (branch) → retrain → ab_test"),
            ("Триггер:", "Первое событие DAG — тест на дрифт (Evidently)."),
            ("Ветка retrain:", "При drift > threshold ветка retrain: PyCaret + MLflow."),
            ("Ветка no_retrain:", "Без дрифта — задача no_retrain (DAG завершается)."),
            ("Файл:", "dags/retraining_dag.py"),
        ],
        accent=PURPLE,
        font_size=14.5,
        space_after=6,
    )

    # =======================================================================
    # СЛАЙД 6. Этап 2. AutoML (PyCaret)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_datacenter.png", dim_alpha=54)
    _add_chrome(s, "// 05 / STAGE 2 · AUTOML PYCARET", "Этап 2. AutoML (PyCaret)", 6, accent=GREEN)

    best = automl.get("best_model_algorithm", "CatBoost")
    best_row = next((r for r in automl.get("interval_estimates", []) if r.get("algorithm") == best), {})
    best_mean = best_row.get("mean", 0.93512)

    # 5 бейджей алгоритмов в верхнем ряду
    algos = [
        ("Logistic Regression", MUTED),
        ("Random Forest", PURPLE),
        ("XGBoost", AMBER),
        ("LightGBM", GREEN),
        ("CatBoost ★", CYAN),
    ]
    for idx, (name, col) in enumerate(algos):
        _add_badge(s, 0.65 + idx * 2.44, 1.48, 2.28, 0.68, name, accent=col, font_size=12.5)

    # Левая большая карточка: методология AutoML
    _add_card(s, 0.65, 2.42, 7.75, 4.50, border_color=GREEN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        0.95,
        2.72,
        7.15,
        3.95,
        [
            ("Алгоритмы:", "Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost"),
            ("Валидация и трекинг:", "Кросс-валидация (StratifiedKFold) + автоматический лог в MLflow"),
            ("Интервальная оценка:", "Сравнение — по интервальной (бутстрэп) оценке, а не точечной: доверительные интервалы 95% делают вывод статистически значимым."),
        ],
        accent=GREEN,
        font_size=15.5,
        space_after=14,
    )

    # Правая колонка: 2 KPI-карточки победителя и объёма выборок
    _add_kpi_card(
        s, 8.65, 2.42, 4.03, 2.12,
        "ЛУЧШАЯ МОДЕЛЬ (95% ДИ)", best, f"ROC AUC: {best_mean:.5f}", accent=CYAN, value_size=30
    )
    _add_kpi_card(
        s, 8.65, 4.78, 4.03, 2.14,
        "ОБУЧЕНИЕ / ТЕСТ / БУТСТРЭП",
        f"{automl.get('n_fit', 14637)} / {automl.get('n_test', 4879)}",
        f"Ресэмплов n_boot: {automl.get('n_boot', 2000)}",
        accent=PURPLE,
        value_size=22,
    )

    # =======================================================================
    # СЛАЙД 7. Интервальная оценка алгоритмов (график + KPI-выводы)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_stats_wave.png", dim_alpha=52)
    _add_chrome(s, "// 06 / BOOTSTRAP CONFIDENCE INTERVALS", "Интервальная оценка алгоритмов", 7, accent=CYAN)

    ip = chart_intervals_creative(automl)
    _add_card(s, 0.65, 1.42, 8.55, 5.52, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=92)
    _add_picture_fit(s, ip, 0.78, 1.54, 8.29, 5.28)

    _add_kpi_card(
        s, 9.42, 1.42, 3.26, 1.68,
        "ЛИДЕР: CATBOOST",
        f"{best_mean:.5f}",
        f"95% ДИ: [{best_row.get('ci_low', 0.9286):.4f}, {best_row.get('ci_high', 0.94105):.4f}]",
        accent=CYAN,
        value_size=26,
    )
    _add_card(s, 9.42, 3.30, 3.26, 3.64, border_color=PURPLE, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        9.60,
        3.52,
        2.90,
        3.25,
        [
            ("Бутстрэп-ДИ по ROC AUC:", "CatBoost — лучший."),
            ("Значимость:", "Интервалы не пересекаются с отстающими моделями (Logistic Regression 0.8871)."),
        ],
        accent=PURPLE,
        font_size=14,
        space_after=12,
    )

    # =======================================================================
    # СЛАЙД 8. Этап 3. MLflow Model Registry (жизненный цикл Staging -> Production)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_registry.png", dim_alpha=54)
    _add_chrome(s, "// 07 / STAGE 3 · MLFLOW MODEL REGISTRY", "Этап 3. MLflow Model Registry", 8, accent=AMBER)

    model_name = reg.get("registered_model", "adult_income_classifier")
    version = reg.get("version", "—")
    auc_val = promo.get("roc_auc", reg.get("metrics", {}).get("roc_auc", "—"))
    thresh_val = promo.get("threshold", 0.85)
    promoted = promo.get("promoted", True)
    final_stage = promo.get("stage", "Production")

    # Верхний визуальный пайплайн перехода стадий: Staging -> Проверка метрик -> Production
    _add_card(s, 0.65, 1.45, 12.03, 1.60, border_color=AMBER, fill_color=CARD_DARK, fill_alpha=90)
    _add_badge(s, 1.00, 1.82, 3.00, 0.84, f"v{version} · Staging", accent=AMBER, font_size=16)
    _add_arrow_right(s, 4.18, 2.11, 0.42, 0.26, AMBER)
    _add_badge(s, 4.78, 1.82, 3.60, 0.84, f"Проверка: AUC {auc_val} ≥ {thresh_val}", accent=CYAN, font_size=13.5)
    _add_arrow_right(s, 8.56, 2.11, 0.42, 0.26, GREEN)
    _add_badge(s, 9.16, 1.82, 3.15, 0.84, f"Итог: {final_stage}", accent=GREEN, font_size=16)

    # Нижний ряд: 3 KPI-карточки + пояснение
    _add_kpi_card(s, 0.65, 3.32, 4.15, 1.75, "ЗАРЕГИСТРИРОВАННАЯ МОДЕЛЬ", model_name, f"Версия: {version} → стадия Staging", accent=CYAN, value_size=17)
    _add_kpi_card(s, 5.05, 3.32, 3.65, 1.75, "ROC AUC / ПОРОГ", f"{auc_val}", f"Порог: {thresh_val} → promoted: {promoted}", accent=GREEN, value_size=26)
    _add_kpi_card(s, 8.95, 3.32, 3.73, 1.75, "ИТОГОВАЯ СТАДИЯ", str(final_stage), "Автоперевод по порогу качества", accent=AMBER, value_size=26)

    _add_card(s, 0.65, 5.32, 12.03, 1.58, border_color=GREEN, fill_color=CARD_DARK, fill_alpha=88)
    _add_bullets(
        s,
        0.95,
        5.55,
        11.4,
        1.15,
        [
            ("Жизненный цикл:", "Staging → проверка метрик → Production"),
            ("Модель и версия:", f"Модель: {model_name} | Версия: {version} | ROC AUC: {auc_val} | Порог: {thresh_val} → promoted: {promoted}"),
        ],
        accent=GREEN,
        font_size=14.5,
        space_after=8,
    )

    # =======================================================================
    # СЛАЙД 9. Этап 3. Расчёт объёма A/B-выборки
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_stats_wave.png", dim_alpha=54)
    _add_chrome(s, "// 08 / STAGE 3 · A/B SAMPLE SIZE", "Этап 3. Расчёт объёма A/B-выборки", 9, accent=CYAN)

    p1_base = ss.get("p1_baseline", 0.2)
    mde = ss.get("mde", 0.03)
    p2_tgt = ss.get("p2_target", 0.23)
    alpha = ss.get("alpha", 0.05)
    power = ss.get("power", 0.8)
    n_grp = ss.get("n_per_group", 2943)
    n_tot = ss.get("n_total", 5886)

    # Верхний ряд: параметры статистического расчёта
    _add_kpi_card(s, 0.65, 1.45, 3.82, 1.65, "BASELINE RATE p1", str(p1_base), f"MDE: {mde}  →  p2: {p2_tgt}", accent=CYAN, value_size=28)
    _add_kpi_card(s, 4.75, 1.45, 3.82, 1.65, "ОШИБКИ I / II РОДА", f"α={alpha}  |  1-β={power}", f"alpha: {alpha}   power: {power}", accent=PURPLE, value_size=22)
    _add_kpi_card(s, 8.85, 1.45, 3.83, 1.65, "ОБЪЁМ НА ГРУППУ", f"{n_grp}", "Минимальный размер выборки A / B", accent=AMBER, value_size=28)

    # Нижний ряд: крупный итоговый блок + источник данных
    _add_kpi_card(s, 0.65, 3.38, 4.65, 3.52, "ВСЕГО ЗАПРОСОВ (A + B)", f"{n_tot}", f"{n_grp} (группа A) + {n_grp} (группа B)", accent=GREEN, value_size=44)
    _add_card(s, 5.55, 3.38, 7.13, 3.52, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        5.85,
        3.72,
        6.55,
        2.95,
        [
            ("Параметры теста:", f"Baseline rate p1: {p1_base} | MDE: {mde} → p2: {p2_tgt}"),
            ("Статистическая мощность:", f"alpha: {alpha}, power: {power}"),
            ("Расчётный объём:", f"Объём на группу: {n_grp} | Всего (A+B): {n_tot}"),
            ("Догрузка данных:", "Догрузка из источника Adult (OpenML) + свежий дрейф."),
        ],
        accent=CYAN,
        font_size=15,
        space_after=12,
    )

    # =======================================================================
    # СЛАЙД 10. Этап 4. Flask A/B-роутер + нагрузка
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_ab_split.png", dim_alpha=52)
    _add_chrome(s, "// 09 / STAGE 4 · FLASK A/B ROUTER", "Этап 4. Flask A/B-роутер + нагрузка", 10, accent=ROSE)

    n_req = load_info.get("n_requests", 5886)
    workers = load_info.get("workers", 16)
    elapsed = load_info.get("elapsed_sec", "—")
    n_a = ab.get("n_a", "—")
    n_b = ab.get("n_b", "—")

    # Верхний ряд: 4 KPI нагрузки и сплита
    _add_kpi_card(s, 0.65, 1.45, 2.82, 1.55, "ЗАПРОСОВ В ТЕСТЕ", str(n_req), "Эмуляция нагрузки", accent=CYAN, value_size=28)
    _add_kpi_card(s, 3.72, 1.45, 2.82, 1.55, "ПОТОКОВ / ВРЕМЯ", f"{workers} / {elapsed} с", f"{workers} потоков, {elapsed} c", accent=PURPLE, value_size=22)
    _add_kpi_card(s, 6.79, 1.45, 2.82, 1.55, "ТРАФИК ГРУППА A", str(n_a), "Baseline CatBoost", accent=CYAN, value_size=28)
    _add_kpi_card(s, 9.86, 1.45, 2.82, 1.55, "ТРАФИК ГРУППА B", str(n_b), "Retrained PyCaret", accent=ROSE, value_size=28)

    # Нижняя часть: слева архитектура маршрутизации, справа API и логирование
    _add_card(s, 0.65, 3.28, 5.80, 3.65, border_color=ROSE, fill_color=CARD_DARK, fill_alpha=90)
    _add_badge(s, 0.95, 4.65, 1.95, 0.78, "POST /predict", accent=CYAN, font_size=13)
    _add_arrow_right(s, 3.00, 4.92, 0.30, 0.24, CYAN)
    _add_badge(s, 3.40, 3.78, 2.75, 0.82, f"Model A · {n_a} req", accent=CYAN, font_size=13.5)
    _add_badge(s, 3.40, 5.45, 2.75, 0.82, f"Model B · {n_b} req", accent=ROSE, font_size=13.5)
    tb_sp = s.shapes.add_textbox(Inches(0.95), Inches(3.52), Inches(5.2), Inches(0.4))
    rsp = tb_sp.text_frame.paragraphs[0].add_run()
    rsp.text = "Маршрутизация A/B по доле трафика"
    rsp.font.name = FONT_MONO
    rsp.font.size = Pt(12)
    rsp.font.bold = True
    rsp.font.color.rgb = RGBColor(*MUTED)

    _add_card(s, 6.72, 3.28, 5.96, 3.65, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        7.00,
        3.62,
        5.40,
        3.10,
        [
            ("Эндпоинт:", "POST /predict → маршрутизация A/B по доле трафика"),
            ("Логирование:", "Лог: версия модели, признаки, предсказание, факт"),
            ("Управление:", "Динамическая доля трафика: POST /config {split}"),
            ("Нагрузка:", f"{n_req} запросов, {workers} потоков, {elapsed} c | A: {n_a}, B: {n_b}"),
        ],
        accent=ROSE,
        font_size=14.5,
        space_after=12,
    )

    # =======================================================================
    # СЛАЙД 11. Этап 5. Сравнение метрик A и B
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_ab_split.png", dim_alpha=56)
    _add_chrome(s, "// 10 / STAGE 5 · A/B METRICS", "Этап 5. Сравнение метрик A и B", 11, accent=CYAN)

    ap = chart_ab_metrics_creative(ab)
    _add_card(s, 0.65, 1.42, 8.55, 5.52, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=92)
    _add_picture_fit(s, ap, 0.78, 1.54, 8.29, 5.28)

    ga = groups.get("A", {})
    gb = groups.get("B", {})
    _add_kpi_card(
        s, 9.42, 1.42, 3.26, 1.72,
        "МОДЕЛЬ A (BASELINE)",
        f"AUC {ga.get('roc_auc', '—')}",
        f"acc={ga.get('accuracy', '—')} | recall={ga.get('recall', '—')}",
        accent=CYAN,
        value_size=22,
    )
    _add_kpi_card(
        s, 9.42, 3.34, 3.26, 1.72,
        "МОДЕЛЬ B (RETRAINED)",
        f"AUC {gb.get('roc_auc', '—')}",
        f"acc={gb.get('accuracy', '—')} | recall={gb.get('recall', '—')}",
        accent=ROSE,
        value_size=22,
    )
    _add_kpi_card(
        s, 9.42, 5.26, 3.26, 1.68,
        "ОБЪЁМ ЛОГА (A + B)",
        f"{analysis.get('n_total', '—')}",
        f"A: {ga.get('n', '—')} | B: {gb.get('n', '—')}",
        accent=PURPLE,
        value_size=24,
    )

    # =======================================================================
    # СЛАЙД 12. Статистическая значимость (p-value)
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_telemetry.png", dim_alpha=54)
    _add_chrome(s, "// 11 / STATISTICAL SIGNIFICANCE", "Статистическая значимость (p-value)", 12, accent=GREEN)

    pp = chart_pvalues_creative(ab)
    _add_card(s, 0.65, 1.42, 8.55, 5.52, border_color=GREEN, fill_color=CARD_DARK, fill_alpha=92)
    _add_picture_fit(s, pp, 0.78, 1.54, 8.29, 5.28)

    p_acc = tests.get("accuracy", {}).get("p_value", "—")
    p_auc = tests.get("roc_auc", {}).get("p_value", "—")
    p_pos = tests.get("positive_rate", {}).get("p_value", "—")

    _add_kpi_card(
        s, 9.42, 1.42, 3.26, 1.55,
        "ACCURACY / POSITIVE RATE",
        f"p={p_acc}",
        f"Positive rate: p={p_pos}",
        accent=AMBER,
        value_size=20,
    )
    _add_kpi_card(
        s, 9.42, 3.17, 3.26, 1.55,
        "ROC AUC (БУТСТРЭП)",
        f"p={p_auc}",
        f"diff={tests.get('roc_auc', {}).get('mean_diff', '—')}",
        accent=GREEN if isinstance(p_auc, (int, float)) and p_auc < 0.05 else AMBER,
        value_size=22,
    )
    _add_card(s, 9.42, 4.92, 3.26, 2.02, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s,
        9.60,
        5.10,
        2.90,
        1.75,
        [
            ("Критерии:", "z-тест / хи-квадрат / t-тест / бутстрэп AUC"),
            ("Цвета:", "Зелёный — значимо (p<0.05), жёлтый — не значимо."),
        ],
        accent=GREEN,
        font_size=12.5,
        space_after=8,
    )

    # =======================================================================
    # СЛАЙД 13. Вывод
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_neural.png", dim_alpha=52)
    _add_chrome(s, "// 12 / CONCLUSION & DECISION", "Вывод", 13, accent=CYAN)

    verdict = analysis.get("verdict", "—")
    auc_sig = tests.get("roc_auc", {}).get("significant", False)
    verdict_accent = AMBER if auc_sig else GREEN

    # Верхняя баннер-карточка вердикта
    _add_card(s, 0.65, 1.48, 12.03, 1.45, border_color=verdict_accent, fill_color=CARD_ELEV, fill_alpha=92, border_pt=1.75)
    vstrip = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.48), Inches(0.12), Inches(1.45))
    vstrip.line.fill.background()
    vstrip.fill.solid()
    vstrip.fill.fore_color.rgb = RGBColor(*verdict_accent)

    tb_v = s.shapes.add_textbox(Inches(1.02), Inches(1.66), Inches(11.4), Inches(1.1))
    tf_v = tb_v.text_frame
    tf_v.word_wrap = True
    pv0 = tf_v.paragraphs[0]
    rv0 = pv0.add_run()
    rv0.text = "ИТОГОВЫЙ ВЕРДИКТ A/B-АНАЛИЗА"
    rv0.font.name = FONT_MONO
    rv0.font.size = Pt(11.5)
    rv0.font.bold = True
    rv0.font.color.rgb = RGBColor(*verdict_accent)
    pv0.space_after = Pt(6)

    pv1 = tf_v.add_paragraph()
    rv1 = pv1.add_run()
    rv1.text = verdict
    rv1.font.name = FONT_HEAD
    rv1.font.size = Pt(21)
    rv1.font.bold = True
    rv1.font.color.rgb = RGBColor(*WHITE)

    # Нижняя часть: 3 карточки разбора выводов
    acc_line = (
        f"A={ga.get('accuracy', '—')} vs B={gb.get('accuracy', '—')} (p={p_acc}) — значимых различий нет."
    )
    auc_line = (
        f"A={ga.get('roc_auc', '—')} vs B={gb.get('roc_auc', '—')} (p={p_auc}, diff={tests.get('roc_auc', {}).get('mean_diff', '—')})."
    )
    rec_line = (
        f"Positive rate: {ga.get('positive_rate', '—')} → {gb.get('positive_rate', '—')} (p={p_pos}); "
        f"Recall: {ga.get('recall', '—')} → {gb.get('recall', '—')} — B ловит больше >50K."
    )

    _add_card(s, 0.65, 3.22, 3.82, 3.68, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s, 0.88, 3.50, 3.36, 3.15,
        [("Accuracy:", acc_line)],
        accent=CYAN, font_size=14.5, space_after=8,
    )

    _add_card(s, 4.75, 3.22, 3.82, 3.68, border_color=AMBER, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s, 4.98, 3.50, 3.36, 3.15,
        [("ROC AUC:", auc_line)],
        accent=AMBER, font_size=14.5, space_after=8,
    )

    _add_card(s, 8.85, 3.22, 3.83, 3.68, border_color=GREEN, fill_color=CARD_DARK, fill_alpha=90)
    _add_bullets(
        s, 9.08, 3.50, 3.36, 3.15,
        [("Positive rate / Recall:", rec_line)],
        accent=GREEN, font_size=14.5, space_after=8,
    )

    # =======================================================================
    # СЛАЙД 14. Финал
    # =======================================================================
    s = prs.slides.add_slide(blank)
    _add_bg(s, "bg_pipeline.png", dim_alpha=46)
    fbar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.08))
    fbar.line.fill.background()
    fbar.fill.solid()
    fbar.fill.fore_color.rgb = RGBColor(*CYAN)

    _add_card(s, 1.35, 2.00, 10.63, 3.50, border_color=CYAN, fill_color=CARD_DARK, fill_alpha=88, border_pt=1.5)
    tb_f = s.shapes.add_textbox(Inches(1.75), Inches(2.55), Inches(9.83), Inches(2.40))
    tf_f = tb_f.text_frame
    tf_f.word_wrap = True
    pf0 = tf_f.paragraphs[0]
    pf0.alignment = PP_ALIGN.CENTER
    rf0 = pf0.add_run()
    rf0.text = "// END OF PIPELINE · READY FOR Q&A"
    rf0.font.name = FONT_MONO
    rf0.font.size = Pt(13)
    rf0.font.bold = True
    rf0.font.color.rgb = RGBColor(*PURPLE)
    pf0.space_after = Pt(14)

    pf1 = tf_f.add_paragraph()
    pf1.alignment = PP_ALIGN.CENTER
    rf1 = pf1.add_run()
    rf1.text = "Спасибо за внимание!"
    rf1.font.name = FONT_HEAD
    rf1.font.size = Pt(46)
    rf1.font.bold = True
    rf1.font.color.rgb = RGBColor(*CYAN)
    pf1.space_after = Pt(14)

    pf2 = tf_f.add_paragraph()
    pf2.alignment = PP_ALIGN.CENTER
    rf2 = pf2.add_run()
    rf2.text = "Evidently · Airflow · PyCaret · MLflow · Flask"
    rf2.font.name = FONT_MONO
    rf2.font.size = Pt(15)
    rf2.font.color.rgb = RGBColor(*MUTED)

    prs.save(str(OUT))
    print(f"Креативная презентация сохранена: {OUT} ({len(prs.slides)} слайдов)", flush=True)


if __name__ == "__main__":
    build()
