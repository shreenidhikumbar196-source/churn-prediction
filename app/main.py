"""
FastAPI serving layer for the churn model.

- GET  /health           -> liveness check
- POST /predict          -> single customer prediction
- GET  /predictions/log  -> recent logged predictions (for the monitoring story)

Every prediction is logged to a DB (Postgres when DATABASE_URL is set via
docker-compose, otherwise a local SQLite file) so you can talk about
prediction drift / monitoring in interviews, not just "I trained a model".
"""
import os
import sys
import datetime
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, text
from sqlalchemy.orm import declarative_base, sessionmaker

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import engineer_features  # noqa: E402
from app.schema import CustomerFeatures, ChurnPrediction  # noqa: E402

MODEL_PATH = os.environ.get("MODEL_PATH", "model/model.pkl")
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./predictions.db")

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts subscription churn risk and logs every prediction for monitoring.",
    version="1.0.0",
)

# --- DB setup ---
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
Base = declarative_base()
SessionLocal = sessionmaker(bind=engine)


class PredictionLog(Base):
    __tablename__ = "prediction_log"
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    input_json = Column(String)
    churn_probability = Column(Float)
    churn_prediction = Column(String)
    risk_tier = Column(String)
    model_name = Column(String)


Base.metadata.create_all(bind=engine)

# --- load model artifact once at startup ---
import shap  # noqa: E402

try:
    artifact = joblib.load(MODEL_PATH)
    if artifact["model_name"] == "xgboost":
        explainer = shap.TreeExplainer(artifact["model"])
    else:
        explainer = None  # LinearExplainer needs background data we don't have at load time
except FileNotFoundError:
    artifact = None
    explainer = None

def risk_tier_from_prob(p: float) -> str:
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"


@app.get("/health")
def health():
    return {
        "status": "ok" if artifact is not None else "model_not_loaded",
        "model_name": artifact["model_name"] if artifact else None,
    }


@app.post("/predict", response_model=ChurnPrediction)
def predict(customer: CustomerFeatures):
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model artifact not found. Run src/train.py first.")

    raw = pd.DataFrame([customer.model_dump()])
    engineered = engineer_features(raw)
    features = engineered[artifact["numeric_features"] + artifact["categorical_features"]]

    X = artifact["preprocessor"].transform(features)
    prob = float(artifact["model"].predict_proba(X)[:, 1][0])

    top_drivers = []
    if explainer is not None:
        feature_names = artifact["preprocessor"].get_feature_names_out()
        shap_vals = explainer.shap_values(X)[0]
        contributions = list(zip(feature_names, shap_vals))
        top5 = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)[:5]
        top_drivers = [{"feature": f, "impact": round(float(v), 4)} for f, v in top5]
    threshold = artifact.get("threshold", 0.5)
    pred = "Yes" if prob >= threshold else "No"
    tier = risk_tier_from_prob(prob)

    # log to DB (best-effort; don't fail the request if logging hiccups)
    try:
        session = SessionLocal()
        session.add(PredictionLog(
            input_json=json.dumps(customer.model_dump()),
            churn_probability=prob,
            churn_prediction=pred,
            risk_tier=tier,
            model_name=artifact["model_name"],
        ))
        session.commit()
        session.close()
    except Exception as e:
        print(f"Warning: failed to log prediction: {e}")

    return ChurnPrediction(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        risk_tier=tier,
        model_name=artifact["model_name"],
        top_drivers=top_drivers,
    )

@app.get("/predictions/log")
def get_recent_predictions(limit: int = 20):
    session = SessionLocal()
    rows = session.execute(
        text("SELECT timestamp, churn_probability, churn_prediction, risk_tier, model_name "
             "FROM prediction_log ORDER BY id DESC LIMIT :limit"),
        {"limit": limit},
    ).fetchall()
    session.close()
    return [dict(r._mapping) for r in rows]
