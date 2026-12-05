import argparse
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=5)
    args = parser.parse_args()

    train_dir = os.environ["SM_CHANNEL_TRAIN"]
    model_dir = os.environ["SM_MODEL_DIR"]

    df = pd.read_csv(os.path.join(train_dir, "train.csv"))
    X = df.drop(columns=["target"])
    y = df["target"]

    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42
    )
    model.fit(X, y)

    joblib.dump(model, os.path.join(model_dir, "model.joblib"))
    print("Model saved")
