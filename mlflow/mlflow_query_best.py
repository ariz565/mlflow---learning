# file: mlflow_query_best.py
import mlflow
from mlflow.tracking import MlflowClient

# Connect to MLflow tracking server
mlflow.set_tracking_uri("http://localhost:5000")  # replace with your MLflow server URI if different

client = MlflowClient()

# Get the experiment by name
experiment = client.get_experiment_by_name("Breast-Cancer-Classification")

# Search all runs
runs = client.search_runs(experiment.experiment_id)

print("All runs metrics:")
for run in runs:
    print(f"Run ID: {run.info.run_id}")
    print(f"Metrics: {run.data.metrics}")
    print("-" * 40)

# Find the run with highest accuracy
best_run = max(runs, key=lambda r: r.data.metrics.get("accuracy", 0))
print(f"\nBest Run ID: {best_run.info.run_id}")
print(f"Accuracy: {best_run.data.metrics['accuracy']}")
print(f"Precision: {best_run.data.metrics['precision']}")
print(f"Recall: {best_run.data.metrics['recall']}")
print(f"F1-Score: {best_run.data.metrics['f1_score']}")
