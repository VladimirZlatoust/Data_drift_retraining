import mlflow
from mlflow.tracking import MlflowClient
# Try direct SQLite backend
client = MlflowClient(tracking_uri="sqlite:////mlflow/mlflow.db")
models = client.search_registered_models()
print('REGISTERED MODELS:', [(m.name, m.latest_versions) for m in models])
for m in models:
    for v in m.latest_versions:
        print(f'  Version {v.version}: stage={v.current_stage}')
