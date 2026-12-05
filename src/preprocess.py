import os
import pandas as pd
from sklearn.model_selection import train_test_split

input_dir = "/opt/ml/processing/input"
train_dir = "/opt/ml/processing/train"
test_dir = "/opt/ml/processing/test"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

df = pd.read_csv(os.path.join(input_dir, "iris.csv"))
df = df.dropna()

train, test = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["target"]
)

train.to_csv(os.path.join(train_dir, "train.csv"), index=False)
test.to_csv(os.path.join(test_dir, "test.csv"), index=False)
print(f"train={train.shape}, test={test.shape}")
