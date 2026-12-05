import json
import os
import tarfile
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

model_dir = "/opt/ml/processing/model"
test_dir = "/opt/ml/processing/test"
out_dir = "/opt/ml/processing/evaluation"
os.makedirs(out_dir, exist_ok=True)

with tarfile.open(os.path.join(model_dir, "model.tar.gz")) as tar:
    tar.extractall(path=model_dir)

model = joblib.load(os.path.join(model_dir, "model.joblib"))

df = pd.read_csv(os.path.join(test_dir, "test.csv"))
X = df.drop(columns=["target"])
y = df["target"]

acc = float(accuracy_score(y, model.predict(X)))
print(f"accuracy={acc}")

report = {"metrics": {"accuracy": {"value": acc}}}
with open(os.path.join(out_dir, "evaluation.json"), "w") as f:
    json.dump(report, f)
