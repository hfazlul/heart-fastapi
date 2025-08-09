# Heart Disease Prediction API (FastAPI + Docker)

**Contents**
- `app/` - FastAPI app code
- `model/` - saved model (`heart_model.joblib`) — synthetic fallback included
- `train_model.py` - script to train model from `heart.csv` if you provide it, or trains synthetic model otherwise
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`

## Quick start (local, with Docker)
1. Build & run:
```bash
docker-compose build
docker-compose up
```
2. Open Swagger UI: `http://localhost:8000/docs`

## If you have the Kaggle dataset
Download the Kaggle `heart.csv` (or `heart_disease.csv`) and place it at repo root as `heart.csv`, then run:
```bash
python train_model.py
```
This will overwrite `model/heart_model.joblib` with a model trained on the CSV.

## Deploying to Render
1. Push repo to GitHub.
2. On Render, create a **New Web Service** → Environment: **Docker**
3. Connect your GitHub repo and set build context to the repo root (default).
4. Deploy. Once running, test `/health`, `/info`, `/predict`.

## Notes
- The included model is trained on synthetic data so the API works immediately.
- Replace the model with one trained on the Kaggle dataset for realistic predictions.