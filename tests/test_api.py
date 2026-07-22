from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5, "TotalCharges": 447.5,
    "SupportTickets": 3,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_valid_schema():
    r = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in ("Yes", "No")
    assert body["risk_tier"] in ("Low", "Medium", "High")


def test_predict_high_risk_customer_flagged_higher_than_loyal():
    """Month-to-month, high charges, no support -> should score higher risk
    than a 2-year contract, long-tenure, well-supported customer."""
    loyal_customer = dict(SAMPLE_CUSTOMER)
    loyal_customer.update({
        "tenure": 60, "Contract": "Two year", "TechSupport": "Yes",
        "OnlineSecurity": "Yes", "SupportTickets": 0,
        "PaymentMethod": "Credit card (automatic)",
    })

    risky_resp = client.post("/predict", json=SAMPLE_CUSTOMER).json()
    loyal_resp = client.post("/predict", json=loyal_customer).json()

    assert risky_resp["churn_probability"] > loyal_resp["churn_probability"]


def test_predict_rejects_invalid_input():
    bad_payload = dict(SAMPLE_CUSTOMER)
    bad_payload["Contract"] = "Not-a-real-contract-type"
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_predictions_are_logged():
    client.post("/predict", json=SAMPLE_CUSTOMER)
    r = client.get("/predictions/log?limit=1")
    assert r.status_code == 200
    assert len(r.json()) >= 1
