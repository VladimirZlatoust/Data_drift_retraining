import sqlite3
conn = sqlite3.connect('/mlflow/mlflow.db')
cur = conn.cursor()
cur.execute('SELECT version, current_stage, run_id, status FROM model_versions WHERE name="adult_income_classifier" ORDER BY version')
for row in cur.fetchall():
    print(row)
conn.close()
