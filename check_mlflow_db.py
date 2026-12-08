import sqlite3
conn = sqlite3.connect('mlflow.db')
cur = conn.cursor()
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
print('TABLES:', [r[0] for r in cur.fetchall()])
try:
    cur.execute('SELECT name, latest_versions FROM registered_models')
    print('REGISTERED MODELS:', cur.fetchall())
except Exception as e:
    print('No registered_models table:', e)
try:
    cur.execute('SELECT name, current_stage FROM model_versions')
    print('MODEL VERSIONS:', cur.fetchall())
except Exception as e:
    print('No model_versions table:', e)
conn.close()
