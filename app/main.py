from fastapi import FastAPI
from pydantic import ValidationError
from app.schemas import HeartData
from app.model_loader import model, model_info, feature_order
import numpy as np

app = FastAPI(title="Heart Disease Prediction API")

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/info")
def get_info():
    return model_info

@app.post("/predict")
def predict(data: HeartData):
    try:
        # Ensure the input fields are in the expected order
        features = [getattr(data, f) for f in feature_order]
        arr = np.array([features], dtype=float)
        pred = model.predict(arr)[0]
        return {"heart_disease": bool(int(pred))}
    except ValidationError as e:
        return {"error": str(e)}
    except Exception as e:
        return {"error": str(e)}