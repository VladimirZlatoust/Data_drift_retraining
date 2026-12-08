.PHONY: install train pipeline evaluate monitor down lint format typecheck test presentation presentation-hitech retrain ab-serve ab-analyze presentation-retrain mlflow-ui clean

PY := poetry run

install:
	poetry install

train:
	$(PY) drift-train

pipeline:
	$(PY) drift-pipeline

evaluate:
	$(PY) drift-evaluate

retrain:
	$(PY) drift-retrain

ab-serve:
	$(PY) drift-ab-serve

ab-analyze:
	$(PY) drift-ab-analyze

monitor:
	docker compose up --build -d

mlflow-ui:
	poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

down:
	docker compose down

lint:
	$(PY) ruff check src tests scripts dags

format:
	$(PY) ruff format src tests scripts dags

typecheck:
	$(PY) mypy src/driftmonitor

test:
	$(PY) pytest

presentation:
	$(PY) python -m driftmonitor.presentation

presentation-hitech:
	$(PY) python scripts/build_hitech_presentation.py

presentation-retrain:
	$(PY) python scripts/build_retrain_presentation.py

clean:
	rm -rf data models artifacts reports catboost_info
