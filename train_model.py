import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import os
from sklearn.datasets import make_classification

MODEL_OUT = "model/heart_model.joblib"

def train_on_csv(csv_path="heart.csv"):
    df = pd.read_csv(csv_path)
    if 'target' not in df.columns:
        raise ValueError("CSV must contain 'target' column")
    X = df.drop("target", axis=1)
    y = df["target"]
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    joblib.dump(model, MODEL_OUT)
    print("Saved model to", MODEL_OUT)

def train_synthetic():
    X, y = make_classification(n_samples=1000, n_features=13, n_informative=10, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    joblib.dump(model, MODEL_OUT)
    print("Saved synthetic model to", MODEL_OUT)

if __name__ == '__main__':
    os.makedirs("model", exist_ok=True)
    if os.path.exists("heart.csv"):
        print("Found heart.csv — training on CSV")
        train_on_csv("heart.csv")
    else:
        print("heart.csv not found — training synthetic model")
        train_synthetic()