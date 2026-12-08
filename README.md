# Data Drift Monitoring: Evidently + CatBoost + Prometheus

Демонстрационный проект мониторинга дрифта данных и fairness-предвзятости ML-модели
на табличном датасете **Adult (Census Income)**.

## Что делает проект

1. Загружает датасет `adult` из `sklearn.datasets.fetch_openml` и очищает его.
2. Обучает **CatBoost** (бинарная классификация дохода) с кросс-валидацией и подбором гиперпараметров.
3. Разбивает данные на **эталонную** (reference) и **рабочую** (current) выборки.
4. Симитирует **дрифт** в рабочей выборке: `age` +5 лет + шум, и сдвиг распределения таргета.
5. Запускает **Evidently** для детекции дрифта признаков и таргета.
6. Считает **fairness**-метрики по признаку `sex` (disparate impact и др.).
7. Экспортирует метрики в **Prometheus** через FastAPI `/metrics`.
8. Настраивает **Alertmanager** и алерты; оповещения уходят в webhook-приёмник.
9. Дашборд **Grafana** («Data Drift Monitoring», http://localhost:3000) с 4 ключевыми панелями (**Prediction Drift**, **Top-5 PSI признаков**, **F1 / ROC AUC / Accuracy** с порогом `0.85`, **Fairness DI** по `sex` и `race`), верхней KPI-полосой и блоком **P-value of features**.


## Архитектура

```mermaid
flowchart LR
  D[Adult dataset] --> T[Train CatBoost]
  T --> M[Model]
  D --> R[Reference split]
  D --> C[Current split + drift]
  R --> E[Evidently reports]
  C --> E
  M --> E
  E --> S[FastAPI /metrics]
  S --> P[Prometheus]
  P --> A[Alertmanager]
  A --> N[Notification webhook]
  P --> G[Grafana]
```

## Требования

* Python 3.11
* [Poetry](https://python-poetry.org/)
* Docker Desktop (для Prometheus / Alertmanager / Grafana)

## Установка

> **Windows + нелатинское имя пользователя.** Если логин Windows содержит
> кириллицу, Poetry создаёт окружение внутри `C:\Users\<имя>\...` и консольные
> скрипты (`poetry run ...`) могут падать с ошибкой «Системе не удается найти
> указанный путь» (cmd.exe искажает кириллический путь). Решение — хранить
> окружение внутри проекта:
>
> ```powershell
> poetry config virtualenvs.in-project true
> poetry install   # создаст .venv в корне проекта
> ```

```bash
# 1. Виртуальное окружение через Poetry
poetry install

# 2. Обучение модели (CV + подбор гиперпараметров, ~4 мин)
poetry run drift-train

# 3. Создание разбивок с дрифтом и запуск Evidently
poetry run drift-pipeline

# 4. Запуск мониторинга (FastAPI + Prometheus + Alertmanager + Grafana)
docker compose up --build
```

После запуска:

| Сервис | URL |
|--------|-----|
| FastAPI /metrics | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000 (admin / admin) |
| Notification receiver | http://localhost:9000/latest |

## Структура

```
src/driftmonitor/
  config.py           # параметры датасета, модели, дрифта, портов
  data.py             # загрузка, очистка, предобработка, EDA
  train.py            # CatBoost: CV + grid search + финальная модель
  drift.py            # разбивка reference/current + симуляция дрифта
  evidently_checks.py # Evidently отчёты (drift, target drift, quality)
  fairness.py         # fairness-метрики (disparate impact и др.)
  service.py          # FastAPI-сервис + Prometheus метрики
  pipeline.py         # end-to-end конвейер
  charts.py           # графики для презентации
 
prometheus/           # prometheus.yml + alerts.yml
alertmanager/         # alertmanager.yml
grafana/              # provisioning (uid: prometheus) + дашборд Data Drift Monitoring
scripts/
  notify_receiver.py           # приёмник оповещений
```

## Дашборд Grafana («Data Drift Monitoring»)

Доступен сразу на главной странице http://localhost:3000 (анонимный просмотр включён, логин администратора `admin` / `admin`, автообновление 15с):

* **Верхняя KPI-полоса:** `# of drifted features` (`12 / 14`), `Share of drifted features` (`85.7%`), `Model ROC AUC` (`0.932`), `Fairness DI (sex)` (`0.355`).
* **1. Prediction Drift:** доля предсказаний `>50K` во времени (`28.3%` на current против эталонных `20.0%` и фактического таргета `35.0%`).
* **2. Top-5 PSI признаков:** горизонтальный Bar Gauge с цветовой индикацией (`<0.10` норма, `0.10–0.20` умеренный, `≥0.20` сильный дрейф — `age = 0.2273` выделяется красным).
* **3. F1 / ROC AUC / Accuracy:** тренды качества классификации + пунктирная пороговая линия алерта `ROC AUC = 0.85`.
* **4. Fairness (DI):** датчики Disparate Impact по защищённым признакам `sex` (`0.355`) и `race` (`0.625`) с порогом `0.80` (правило 4/5).
* **Detailed information:** `P-value of features` (KS / Chi-Square по всем 14 признакам с порогом `0.05`) и `Selection Rate by sex` (`Male` vs `Female`).

## Алерты

| Алерт | Условие | Статус |
|-------|---------|--------|
| HighDataDrift | `drift_detected_columns_share > 0.4` | firing |
| FairnessBiasDetected | `fairness_disparate_impact < 0.8` | firing |
| ModelQualityDegraded | `model_roc_auc < 0.85` | ok |

## Линтер и форматтер

```bash
poetry run ruff check .
poetry run ruff format .
poetry run mypy src
```

## Тесты

```bash
poetry run pytest
```

## Презентация

```bash
# -> reports/presentation_retrain_hitech.pptx
```

## Полный цикл: мониторинг → переобучение → A/B-тест

Проект расширен автоматическим переобучением по триггеру дрифта и A/B-тестом.

### Компоненты

| Модуль | Роль |
|--------|------|
| `src/driftmonitor/automl.py` | PyCaret AutoML: 5 алгоритмов + CV + интервальная (бутстрэп) оценка |
| `src/driftmonitor/registry.py` | MLflow Model Registry: Staging → Production |
| `src/driftmonitor/ab_sample.py` | Расчёт объёма A/B-выборки + догрузка из OpenML Adult |
| `src/driftmonitor/ab_service.py` | Flask A/B-роутер: split трафика, нагрузка, лог |
| `src/driftmonitor/ab_analysis.py` | z-тест / χ² / t-тест / бутстрэп AUC, вывод |
| `src/driftmonitor/retrain.py` | Оркестратор полного цикла (`drift-retrain`) |
| `src/driftmonitor/retrain_runner.py` | HTTP-триггер цикла для Airflow (порт 5002) |
| `dags/retraining_dag.py` | Airflow DAG: check_drift → decide → retrain |

### Запуск

```bash
# Полный цикл локально (drift → AutoML → Registry → A/B):
poetry run drift-retrain

# Airflow + MLflow + retrain-runner (Docker):
docker compose up -d
#   Airflow: http://localhost:8080 (admin/admin), DAG drift_retraining_ab
#   MLflow:  http://localhost:5001
```

### Результаты (артефакты)

`artifacts/drift_check.json`, `automl_result.json`, `registry_result.json`,
`promotion_result.json`, `ab_analysis.json`, `retrain_pipeline_result.json`,
лог `artifacts/ab/requests.csv`. Отчёт: `REPORT.md`. Сценарий: `DEMO_SCRIPT_RETRAIN.md`.
