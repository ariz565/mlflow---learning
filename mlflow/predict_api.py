import requests
import json
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load column names from dataset (to match training)
data = load_breast_cancer()
columns = data.feature_names

# Example new data (replace with real values)
new_data = pd.DataFrame([
    [1.42e+01, 2.01e+01, 9.25e+01, 6.50e+02, 1.00e-01, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1.30e+01, 1.53e+01, 8.50e+01, 5.00e+02, 9.00e-02, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
], columns=columns)

payload = {"inputs": new_data.values.tolist()}

url = "http://127.0.0.1:1234/invocations"

response = requests.post(
    url=url,
    headers={"Content-Type": "application/json"},
    data=json.dumps(payload)
)

if response.status_code == 200:
    print("Predictions:", response.json())
else:
    print(f"Error {response.status_code}: {response.json()}")
