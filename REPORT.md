# Отчёт: ML-процесс от мониторинга дрифта до A/B-теста

## 1. Цель

Построить полный production-процесс автоматического переобучения ML-модели при
обнаружении data drift, автоматического выбора лучшей модели (PyCaret/AutoML),
регистрации её в MLflow Model Registry и проверки качества через A/B-тест с
Flask-роутером. Проект развёрнут локально и в отдельном каталоге репозитория `https://github.com/VladimirZlatoust`.

## 2. Стек и версии

| Компонент | Версия | Роль |
|-----------|--------|------|
| pandas | 2.1.4 | обработка данных (закреплён под PyCaret <2.2) |
| numpy | 1.26.4 | вычисления |
| scikit-learn | 1.4.2 | метрики, CV (закреплён под PyCaret) |
| scipy | 1.11.4 | статистика (z/t/χ²) |
| PyCaret | 3.3.x | AutoML |
| MLflow | 2.22.x | трекинг + Registry (SQLite) |
| Evidently | 0.7.23 | дрейф-отчёты |
| CatBoost / XGBoost / LightGBM | 1.2 / 3.2 / 4.1 | алгоритмы |
| Flask | 3.x | A/B API-роутер |
| Airflow | 2.9.3 | DAG-оркестрация (Docker) |
| Prometheus + Grafana + Alertmanager | — | мониторинг и алерты |

> Ключевые закрепления версий сделаны из-за несовместимостей PyCaret 3.3:
> `pandas<2.2`, `scikit-learn<1.5`, `joblib<1.4`, `mlflow<3`, `sqlalchemy<2.1`,
> `lightgbm<4.2` (4.7 падает с access violation рядом с CatBoost), `matplotlib<3.8`.

## 3. Архитектура

```mermaid
flowchart LR
  D[Adult OpenML] --> R[Reference split]
  D --> C[Current + drift]
  R --> E[Evidently drift]
  C --> E
  E -->|drift > threshold| AF[Airflow DAG]
  AF --> AM[PyCaret AutoML 5 algos]
  AM --> RG[MLflow Registry Staging→Production]
  RG --> AB[Flask A/B router]
  AB --> AN[A/B analysis z/t/chi2/bootstrap]
```

## 4. Этап 1. Мониторинг дрифта и запуск retraining

* **Модуль:** `src/driftmonitor/retrain.py::check_drift`, DAG `dags/retraining_dag.py`.
* **Логика:** Evidently сравнивает reference/current (KS для числовых, χ² для
  категориальных). При `drift_share > 0.4` (или наличии дрейфующих признаков)
  ветка `decide` направляет DAG в `retrain`.
* **Результат** (`artifacts/drift_check.json`): дрейф 12/14 признаков,
  `drift_share = 0.857`, `trigger_retrain = true`.
* **Алерты:** `HighDataDrift`, `FairnessBiasDetected` — firing (Prometheus/Grafana).

**DAG (этап 1 задания):** `check_drift → decide (branch) → retrain → ab_test`,
при отсутствии дрифта — `no_retrain`. Запуск по требованию (`schedule=None`).

## 5. Этап 2. AutoML с PyCaret

* **Модуль:** `src/driftmonitor/automl.py::run_automl`.
* **Алгоритмы (5):** Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost.
* **Процесс:** `setup(log_experiment=True)` → `compare_models(include=ALGOS,
  cross_validation=True, sort="AUC")` → `create_model` для каждого алгоритма.
* **Интервальная оценка:** для каждого алгоритма на отложенной выборке строится
  бутстрэп-95% ДИ по ROC AUC (`_bootstrap_metric`, n_boot=2000). Лучшая модель
  выбирается по максимуму среднего интервальной оценки.
* **Результат** (`artifacts/automl_result.json`):

| Алгоритм | ROC AUC (среднее) | 95% ДИ |
|----------|-------------------|--------|
| **CatBoost** | **0.9351** | [0.9286, 0.9411] |
| Random Forest | 0.9347 | [0.9279, 0.9411] |
| LightGBM | 0.9337 | [0.9272, 0.9397] |
| XGBoost | 0.9333 | [0.9268, 0.9394] |
| Logistic Regression | 0.8871 | [0.8779, 0.8954] |

Вывод: CatBoost — лучший; интервалы noticeably выше отстающих моделей.

## 6. Этап 3. Регистрация модели в MLflow

* **Модуль:** `src/driftmonitor/registry.py`.
* **Процесс:** pyfunc-обёртка с моделью PyCaret логируется в run → `register_model`
  → стадия **Staging** → проверка ROC AUC ≥ 0.85 → перевод в **Production**.
* **Результат** (`artifacts/registry_result.json`, `promotion_result.json`):
  модель `adult_income_classifier`, версия 2, ROC AUC 0.9351 ≥ 0.85 →
  `promoted = true`, стадия **Production**.

## 7. Этап 3 (A/B). Расчёт объёма выборки

* **Модуль:** `src/driftmonitor/ab_sample.py::required_sample_size`.
* **Формула:** двухпропорционный z-тест, `p1=0.20`, `MDE=0.03`, `alpha=0.05`,
  `power=0.80`.
* **Результат:** `n_per_group = 2943`, `n_total = 5886`. Доп. объекты
  догружены из OpenML Adult + свежий дрейф (`artifacts/ab_dataset_info.json`).

## 8. Этап 4. A/B-тест через Flask

* **Модуль:** `src/driftmonitor/ab_service.py`.
* **Роутер:** `POST /predict` (маршрутизация A/B по доле трафика, лог версии/фичи/
  предсказание/факт), `POST /config` (динамическая доля), `GET /stats`, `POST /reset`.
* **Нагрузка:** `generate_load` (16 потоков) — 5886 запросов за ~113 c.
* **Результат:** A=2891, B=2995; лог `artifacts/ab/requests.csv`.

## 9. Этап 5. Сбор метрик и анализ

* **Модуль:** `src/driftmonitor/ab_analysis.py::analyze`.
* **Метрики** (`artifacts/ab_analysis.json`):

| Метрика | A (baseline) | B (retrained) |
|---------|--------------|---------------|
| Accuracy | 0.8461 | 0.8407 |
| Precision | 0.8428 | 0.7965 |
| Recall | 0.6694 | 0.7564 |
| F1 | 0.7462 | 0.7760 |
| ROC AUC | 0.9294 | 0.9238 |
| Positive rate | 0.2684 | 0.3462 |

* **Статистические тесты:**
  * Accuracy (z-тест): diff −0.0053, p=0.573 — **не значимо**.
  * Positive rate (z-тест): diff +0.0778, p≈0.0 — **значимо** (B выше).
  * χ² (accuracy): p=0.598 — не значимо.
  * t-тест (вероятности): p≈0.0 — значимо.
  * ROC AUC (бутстрэп): diff −0.0056, 95% ДИ [−0.0183, 0.0072], p=0.384 — не значимо.

## 10. Вывод

По ключевым метрикам качества (Accuracy, ROC AUC) переобученная модель **B
статистически не отличается** от базовой A (p > 0.05). При этом B **значимо**
повышает positive rate и recall (ловит больше положительных >50K). Поскольку
ROC AUC B (0.9238) и A (0.9294) оба выше порога 0.85, модель B зарегистрирована
в Production. **Итог:** модели эквивалентны по качеству; B допустимо оставить в
Production (AUC выше порога), при этом A/B не выявил статистически значимого
превосходства.

## 11. Проверки качества кода

* `ruff check src scripts dags` — All checks passed.
* `ruff format` — отформатировано.
* `mypy src/driftmonitor` — Success: no issues found (18 файлов).
* `pytest -q` — 4 passed.

## 12. Команды воспроизведения

```powershell
poetry install
docker compose up -d                 # мониторинг + Airflow + MLflow
poetry run drift-retrain             # полный цикл (drift→AutoML→Registry→A/B)
poetry run python scripts/build_retrain_presentation.py
```

Артефакты: `artifacts/drift_check.json`, `automl_result.json`,
`registry_result.json`, `promotion_result.json`, `ab_analysis.json`,
`retrain_pipeline_result.json`, лог `artifacts/ab/requests.csv`.
Презентация: `reports/presentation_retrain_hitech.pptx` (14 слайдов).