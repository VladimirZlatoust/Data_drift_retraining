import mlflow
from mlflow.tracking import MlflowClient
from mlflow.pyfunc import PythonModel

mlflow.set_tracking_uri("http://localhost:5001")
client = MlflowClient()

from pycaret.classification import load_model
model_obj = load_model("models/pycaret_best_model")


class Wrapper(PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input, params=None):
        return self.model.predict(model_input)


mlflow.set_experiment("adult_registry")
with mlflow.start_run(run_name="register_best_demo") as run:
    mlflow.pyfunc.log_model(artifact_path="model", python_model=Wrapper(model_obj))
    run_id = run.info.run_id

model_uri = f"runs:/{run_id}/model"
registered = mlflow.register_model(model_uri, "adult_income_classifier")
version = registered.version

client.transition_model_version_stage(
    name="adult_income_classifier", version=version, stage="Staging", archive_existing_versions=True
)
client.transition_model_version_stage(
    name="adult_income_classifier", version=version, stage="Production", archive_existing_versions=True
)

print("REGISTERED: adult_income_classifier v" + str(version) + " -> Production")
print("RUN_ID: " + run_id)

models = client.search_registered_models()
for m in models:
    for v in m.latest_versions:
        print(m.name + " v" + str(v.version) + ": stage=" + v.current_stage)
