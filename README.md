# StreamGuard

StreamGuard is a subscription-level customer churn prediction application.
It combines a pandas/scikit-learn training notebook, a FastAPI prediction
service, and a small HTML/CSS/JavaScript frontend.

The project provides two predictions:

- **Churn risk:** the probability that a subscription churns during the
  post-cutoff observation horizon.
- **Future CLV:** the successful payment value expected after the historical
  cutoff and through the prediction horizon.

## Project structure

```text
StreamGuard/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── model_components.py
├── data/
│   ├── customers.csv
│   ├── payments.csv
│   ├── subscription_plans.csv
│   └── subscriptions.csv
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── models/
│   ├── model_metadata.json
│   ├── streamguard_churn_model.pkl
│   └── streamguard_clv_model.pkl
├── notebook/
│   └── model.ipynb
├── requirements.txt
└── README.md
```

### Important files

- `data/*.csv`: source customer, subscription, plan, and payment data.
- `notebook/model.ipynb`: data preparation, feature engineering, training,
  evaluation, and model export.
- `backend/main.py`: loads the saved artifacts and exposes the API.
- `backend/model_components.py`: contains the importable `IQRClipper`
  transformer required when loading the joblib pipelines.
- `frontend/`: browser form and result display.
- `models/streamguard_churn_model.pkl`: churn pipeline, threshold, feature
  order, allowed categories, and scikit-learn version.
- `models/streamguard_clv_model.pkl`: future-CLV regression pipeline and
  feature order.
- `models/model_metadata.json`: churn threshold, evaluation metrics, training
  date, category metadata, and version information.

## Installation

Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To leave the virtual environment:

```bash
deactivate
```

The dependency versions are pinned in `requirements.txt` so that the saved
scikit-learn pipelines can be loaded with a compatible runtime.

## Train or regenerate the models

The notebook expects paths relative to the `notebook/` directory. Open
`notebook/model.ipynb` in Jupyter or VS Code and run all cells in order.

From the project root, Jupyter can be started with:

```bash
source .venv/bin/activate
jupyter notebook notebook/model.ipynb
```

The notebook writes:

```text
../models/streamguard_churn_model.pkl
../models/streamguard_clv_model.pkl
../models/model_metadata.json
```

Run the notebook again whenever the source data, feature logic, or model
configuration changes. The API loads the artifacts at startup, so restart the
API after retraining.

## Data and target design

### Churn target

The existing notebook preparation uses:

- Historical feature cutoff: **2025-08-31**
- Churn observation horizon end: **2025-11-30**

Features are built only from information available on or before the cutoff.
The churn outcome is determined from the existing subscription status/end-date
logic in the notebook.

Outcome-related columns such as `status` and `end_date` are not model
features. Identifiers and raw dates are also excluded. This prevents the
model from receiving direct outcome information or unstable identifiers.

### Churn features

The deployed churn model uses the following input fields:

```text
company_size
industry
acquisition_channel
country
plan_name
billing_period
price
payment_record_count
successful_payment_count
failed_payment_count
total_successful_payments
days_since_last_payment
```

`subscription_age_days` is intentionally excluded. It is closely related to
the observation window and can make predictions depend on cohort timing rather
than customer behavior.

### CLV target

CLV is defined as:

```text
sum of successful payment amounts where
payment_date > 2025-08-31 and payment_date <= 2025-11-30
```

Subscriptions without a successful payment in that future window receive a
CLV target of `0`.

The future payments are used only to create the regression target. They are
never used as input features or to fit preprocessing. The CLV model therefore
predicts future value using only cutoff-available customer, plan, and
pre-cutoff payment features.

## Modeling approach

### Preprocessing

All learned transformations are inside scikit-learn pipelines:

- Numeric features:
  - median imputation
  - standard scaling
- Categorical features:
  - most-frequent imputation
  - one-hot encoding with `handle_unknown="ignore"`
- Numeric outliers:
  - IQR-based clipping
  - bounds are fitted on training data only
- RFE:
  - evaluated inside the pipeline so feature selection cannot see validation
    or test data

Keeping preprocessing inside the pipeline prevents data leakage during
cross-validation and deployment.

### Churn model selection

The notebook benchmarks:

- Logistic Regression
- KNN
- SVM with probability estimates
- Random Forest
- AdaBoost

All models use the same:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

The benchmark reports mean and standard deviation for:

- ROC-AUC
- PR-AUC / average precision
- Precision at a `0.10` probability threshold
- Recall at a `0.10` probability threshold

The top two benchmark models are tuned with `RandomizedSearchCV` using both
ROC-AUC and average precision.

### Threshold and risk bands

The final churn threshold is selected from cross-validated training
predictions, not from the test set. The final pipeline is then refit on all
training data and evaluated once on the held-out test set.

The saved threshold is currently approximately `0.11`. The API uses the
threshold stored in the model bundle; it does not hardcode it.

Risk bands are:

- **Low:** probability below the saved threshold
- **Medium:** probability from the threshold up to
  `min(0.5, 2 * threshold)`
- **High:** probability above that upper boundary

If the threshold is at least `0.25`, the Medium band ends at `0.5`, and
probabilities above `0.5` are High.

### CLV model selection

The notebook compares:

- `LinearRegression`
- `RandomForestRegressor`
- A naive baseline that predicts the training-fold mean

Evaluation uses:

```python
KFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)
```

The reported metrics are RMSE, MAE, and R². The notebook also prints a sanity
check to identify suspiciously high R² values that could indicate target
leakage.

## Run the API

From the project root, activate the environment and run exactly:

```bash
uvicorn backend.main:app --reload
```

The API runs at:

```text
http://127.0.0.1:8000
```

If port `8000` is already in use, use the existing API process or stop that
process before starting another one.

## Run the frontend

In a second terminal, from the project root:

```bash
python3 -m http.server 5500 --directory frontend
```

Open:

```text
http://127.0.0.1:5500
```

The frontend sends requests to `http://127.0.0.1:8000`. Use the dropdown
values shown in the form because categorical values are validated against the
training categories.

## API endpoints

### Health check

```http
GET /health
```

```bash
curl http://127.0.0.1:8000/health
```

### Training options

```http
GET /options
```

Returns the categorical values observed during training. This allows clients
to build valid forms and avoids silently sending values such as `india` when
the trained category is `India`.

```bash
curl http://127.0.0.1:8000/options
```

### Model metadata

```http
GET /model-info
```

Returns the saved threshold, final evaluation metrics, and training date.

```bash
curl http://127.0.0.1:8000/model-info
```

### Churn prediction

```http
POST /predict
```

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "company_size": "medium",
    "industry": "finance",
    "acquisition_channel": "referral",
    "country": "Germany",
    "plan_name": "Basic",
    "billing_period": "monthly",
    "price": 19.0,
    "payment_record_count": 10,
    "successful_payment_count": 8,
    "failed_payment_count": 2,
    "total_successful_payments": 152.0,
    "days_since_last_payment": 30
  }'
```

Expected response shape:

```json
{
  "churn_prediction": 1,
  "churn_probability": 0.187454,
  "risk_level": "Medium",
  "threshold": 0.11
}
```

`days_since_last_payment` may be `null` for a subscription with no payment
history. The backend converts it to a missing numeric value so the trained
pipeline imputer handles it consistently.

### Future CLV prediction

```http
POST /predict/clv
```

The request uses the same input fields as `/predict`.

```bash
curl -X POST http://127.0.0.1:8000/predict/clv \
  -H "Content-Type: application/json" \
  -d '{
    "company_size": "medium",
    "industry": "finance",
    "acquisition_channel": "referral",
    "country": "Germany",
    "plan_name": "Basic",
    "billing_period": "monthly",
    "price": 19.0,
    "payment_record_count": 10,
    "successful_payment_count": 8,
    "failed_payment_count": 2,
    "total_successful_payments": 152.0,
    "days_since_last_payment": 30
  }'
```

Expected response shape:

```json
{
  "predicted_clv": 33.09
}
```

The exact prediction changes when the model is retrained.

## Input validation

The API rejects:

- Unknown categorical values not present in `/options`
- Missing required fields
- Extra fields such as `status` or `end_date`
- Negative prices or payment counts
- `successful_payment_count + failed_payment_count` greater than
  `payment_record_count`

For example, this is invalid:

```text
payment_record_count = 10
successful_payment_count = 8
failed_payment_count = 5
```

because `8 + 5 > 10`.

## Troubleshooting

### `Address already in use`

Port `8000` is already occupied. Do not start a second server on the same
port. Use the existing server or stop the process that owns port `8000`.

### `One or more categorical values were not seen during training`

Use `GET /options` and match capitalization exactly. For example, use
`India`, not `india`, if `/options` returns `India`.

### `successful_payment_count + failed_payment_count must be <= payment_record_count`

Increase `payment_record_count` or reduce the successful/failed counts so the
sum does not exceed the total.

### Model loading or scikit-learn version warning

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

Then restart the API. Retrain the notebook if the source data or feature
schema changed.

## Assumptions and checks for your own data

- The payment status value for a completed payment is exactly
  `successful`.
- Payment dates are parsed consistently and use the same timezone/date
  interpretation as the notebook.
- The cutoff and horizon remain `2025-08-31` and `2025-11-30` unless the
  notebook and model artifacts are retrained together.
- Production categorical values are compatible with the training categories.
- `payment_record_count` represents all payment records, including successful
  and failed records.
- The saved model artifacts are treated as trusted files and should be
  regenerated whenever the feature logic changes.
