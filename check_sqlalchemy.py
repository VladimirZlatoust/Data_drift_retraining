from sqlalchemy import create_engine, text
engine = create_engine('sqlite:////mlflow/mlflow.db')
with engine.connect() as conn:
    result = conn.execute(text('SELECT version, current_stage, run_id, status FROM model_versions WHERE name="adult_income_classifier" ORDER BY version'))
    for row in result:
        print(row)
