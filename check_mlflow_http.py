import mlflow
from mlflow.tracking import MlflowClient
client = MlflowClient(tracking_uri="http://localhost:5001")
models = client.search_registered_models()
print('REGISTERED MODELS:', [(m.name, m.latest_versions) for m in models])
for m in models:
    for v in m.latest_versions:
        print(f'  Version {v.version}: stage={v.current_stage}')
