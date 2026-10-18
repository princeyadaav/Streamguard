from pathlib import Path
from typing import Literal
import json
import warnings

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from backend.model_components import IQRClipper  # needed to unpickle


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "streamguard_churn_model.pkl"
CLV_MODEL_PATH = PROJECT_ROOT / "models" / "streamguard_clv_model.pkl"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


def load_bundle(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError(f"The model artifact must be a dictionary bundle: {path}")
    return bundle


model_bundle = load_bundle(MODEL_PATH)
required_bundle_keys = {
    "pipeline",
    "threshold",
    "feature_columns",
    "sklearn_version",
    "allowed_categories",
}
missing_bundle_keys = required_bundle_keys.difference(model_bundle)
if missing_bundle_keys:
    raise TypeError(
        f"The churn artifact is missing keys: {sorted(missing_bundle_keys)}"
    )

model = model_bundle["pipeline"]
CHURN_THRESHOLD = float(model_bundle["threshold"])
FEATURE_COLUMNS = list(model_bundle["feature_columns"])
ALLOWED_CATEGORIES = {
    column: set(values)
    for column, values in model_bundle["allowed_categories"].items()
}

if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
    raise TypeError("The churn artifact pipeline must be a fitted classifier.")
if not FEATURE_COLUMNS or not all(isinstance(column, str) for column in FEATURE_COLUMNS):
    raise TypeError("The model artifact feature_columns must be a non-empty list of strings.")
if not 0 < CHURN_THRESHOLD < 1:
    raise ValueError("The saved churn threshold must be between 0 and 1.")


class ChurnRequest(BaseModel):
    model_config = {"extra": "forbid"}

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
    days_since_last_payment: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_payment_counts(self) -> "ChurnRequest":
        if self.successful_payment_count + self.failed_payment_count > self.payment_record_count:
            raise ValueError(
                "successful_payment_count + failed_payment_count must be <= "
                "payment_record_count"
            )
        return self


class ChurnResponse(BaseModel):
    churn_prediction: Literal[0, 1]
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    threshold: float


class CLVResponse(BaseModel):
    predicted_clv: float


def validate_feature_categories(request: ChurnRequest) -> None:
    values = request.model_dump()
    invalid = {
        column: values[column]
        for column, allowed in ALLOWED_CATEGORIES.items()
        if values.get(column) not in allowed
    }
    if invalid:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "One or more categorical values were not seen during training.",
                "invalid_values": invalid,
                "allowed_categories": {
                    column: sorted(ALLOWED_CATEGORIES[column]) for column in invalid
                },
            },
        )


def request_features(request: ChurnRequest, columns: list[str]) -> pd.DataFrame:
    values = request.model_dump()
    if "days_since_last_payment" in values and values["days_since_last_payment"] is None:
        values["days_since_last_payment"] = float("nan")
    return pd.DataFrame([values], columns=columns)


# Low is below threshold, Medium is up to min(0.5, 2*threshold), and High is above.
def risk_level_for_probability(probability: float, threshold: float) -> str:
    medium_upper_bound = min(0.5, 2 * threshold)
    if probability < threshold:
        return "Low"
    if threshold < medium_upper_bound and probability < medium_upper_bound:
        return "Medium"
    return "High"


if set(FEATURE_COLUMNS) != set(ChurnRequest.model_fields):
    missing_request_fields = sorted(set(FEATURE_COLUMNS) - set(ChurnRequest.model_fields))
    extra_request_fields = sorted(set(ChurnRequest.model_fields) - set(FEATURE_COLUMNS))
    raise TypeError(
        "ChurnRequest and FEATURE_COLUMNS must match exactly. "
        f"Missing request fields: {missing_request_fields}; "
        f"Extra request fields: {extra_request_fields}"
    )

if model_bundle["sklearn_version"] != sklearn.__version__:
    warnings.warn(
        "The saved churn model was trained with scikit-learn "
        f"{model_bundle['sklearn_version']}, but runtime has {sklearn.__version__}.",
        RuntimeWarning,
        stacklevel=2,
    )

metadata = {}
if METADATA_PATH.is_file():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

clv_bundle = load_bundle(CLV_MODEL_PATH)
if clv_bundle.get("feature_columns") != FEATURE_COLUMNS:
    raise TypeError("The CLV artifact feature_columns must match the churn artifact.")
clv_model = clv_bundle["pipeline"]


app = FastAPI(title="StreamGuard Churn Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/options")
def options() -> dict[str, list[str]]:
    return {column: sorted(values) for column, values in ALLOWED_CATEGORIES.items()}


@app.get("/model-info")
def model_info() -> dict:
    return {
        "threshold": CHURN_THRESHOLD,
        "metrics": metadata.get("metrics", {}),
        "training_date": metadata.get("training_date"),
    }


@app.post("/predict", response_model=ChurnResponse)
def predict_churn(request: ChurnRequest) -> ChurnResponse:
    validate_feature_categories(request)
    features = request_features(request, FEATURE_COLUMNS)
    try:
        probabilities = model.predict_proba(features)[0]
        positive_class_index = list(model.classes_).index(1)
        churn_probability = float(probabilities[positive_class_index])
    except (AttributeError, IndexError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="The loaded churn model is incompatible with the prediction schema.",
        ) from exc

    prediction = int(churn_probability >= CHURN_THRESHOLD)
    return ChurnResponse(
        churn_prediction=prediction,
        churn_probability=round(churn_probability, 6),
        risk_level=risk_level_for_probability(churn_probability, CHURN_THRESHOLD),
        threshold=CHURN_THRESHOLD,
    )


@app.post("/predict/clv", response_model=CLVResponse)
def predict_clv(request: ChurnRequest) -> CLVResponse:
    validate_feature_categories(request)
    features = request_features(request, FEATURE_COLUMNS)
    try:
        predicted_clv = float(clv_model.predict(features)[0])
    except (AttributeError, IndexError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="The loaded CLV model is incompatible with the prediction schema.",
        ) from exc
    return CLVResponse(predicted_clv=round(max(0.0, predicted_clv), 2))
