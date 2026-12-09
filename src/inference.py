import os
import joblib
import numpy as np


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type="text/csv"):
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    rows = [
        [float(x) for x in line.split(",")]
        for line in request_body.strip().splitlines() if line.strip()
    ]
    return np.array(rows)


def predict_fn(input_data, model):
    return model.predict(input_data)


def output_fn(prediction, accept="text/csv"):
    return ",".join(str(int(p)) for p in prediction)
