import sqlite3
conn = sqlite3.connect('/mlflow/mlflow.db')
cur = conn.cursor()
cur.execute("SELECT name, current_stage FROM model_versions")
print('MODEL VERSIONS:', cur.fetchall())
cur.execute("SELECT name FROM registered_models")
print('REGISTERED MODELS:', cur.fetchall())
conn.close()
