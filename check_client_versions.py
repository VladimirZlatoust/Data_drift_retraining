from mlflow.tracking import MlflowClient
client = MlflowClient(tracking_uri='http://localhost:5001')
versions = client.search_model_versions("name='adult_income_classifier'")
for v in versions:
    print(f'v{v.version}: stage={v.current_stage}, run_id={v.run_id}')
