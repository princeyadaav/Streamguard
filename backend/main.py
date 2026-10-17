from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "streamguard_churn_model.pkl"
CHURN_THRESHOLD = 0.10

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

if not hasattr(model, "predict_proba") or not hasattr(model, "predict"):
    raise TypeError(
        f"Expected a fitted scikit-learn classifier, got {type(model).__name__}"
    )


class ChurnRequest(BaseModel):
    company_size: str
    industry: str
    acquisition_channel: str
    country: str
    plan_name: str
    billing_period: str
    price: float = Field(ge=0)
    payment_record_count: int = Field(ge=0)
    successful_payment_count: int = Field(ge=0)
    failed_payment_count: int = Field(ge=0)
    total_successful_payments: float = Field(ge=0)
    days_since_last_payment: int = Field(ge=0)


class ChurnResponse(BaseModel):
    churn_prediction: Literal[0, 1]
    churn_probability: float
    risk_level: Literal["low", "high"]
    threshold: float


app = FastAPI(
    title="StreamGuard Churn Prediction API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=ChurnResponse)
def predict_churn(request: ChurnRequest) -> ChurnResponse:
    features = pd.DataFrame([request.model_dump()])

    try:
        probabilities = model.predict_proba(features)[0]
        classes = list(model.classes_)
        positive_class_index = classes.index(1)
        churn_probability = float(probabilities[positive_class_index])
    except (AttributeError, IndexError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="The loaded model is incompatible with the prediction schema.",
        ) from exc

    prediction = int(churn_probability >= CHURN_THRESHOLD)

    return ChurnResponse(
        churn_prediction=prediction,
        churn_probability=round(churn_probability, 6),
        risk_level="high" if prediction else "low",
        threshold=CHURN_THRESHOLD,
    )
