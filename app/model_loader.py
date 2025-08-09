import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "heart_model.joblib"

# Load model (pre-trained synthetic model included)
model = joblib.load(MODEL_PATH)

feature_order = [
    "age","sex","cp","trestbps","chol","fbs","restecg",
    "thalach","exang","oldpeak","slope","ca","thal"
]

model_info = {
    "model_type": type(model).__name__,
    "model_path": str(MODEL_PATH),
    "features": feature_order,
    "notes": "This repo includes a fallback synthetic-trained model. Replace model/heart_model.joblib with one trained on the Kaggle dataset if you need real-data accuracy."
}