"""
Generates a synthetic Telco-style churn dataset with realistic feature
correlations, so the pipeline runs end-to-end out of the box.

IMPORTANT: For your actual resume project, replace data/telco_churn.csv
with the real IBM Telco Customer Churn dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn
(same column names -> everything downstream still works unchanged)
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 7000

contract = np.random.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.25, 0.20])
tenure = np.random.randint(0, 73, N)
internet = np.random.choice(["DSL", "Fiber optic", "No"], N, p=[0.35, 0.45, 0.20])
monthly_charges = np.round(np.random.normal(65, 30, N).clip(18, 120), 2)
payment = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], N
)
support_tickets = np.random.poisson(1.2, N)
senior = np.random.choice([0, 1], N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], N)
dependents = np.random.choice(["Yes", "No"], N, p=[0.3, 0.7])
paperless = np.random.choice(["Yes", "No"], N, p=[0.6, 0.4])
tech_support = np.random.choice(["Yes", "No", "No internet service"], N)
online_security = np.random.choice(["Yes", "No", "No internet service"], N)
gender = np.random.choice(["Male", "Female"], N)
multiple_lines = np.random.choice(["Yes", "No", "No phone service"], N)
streaming_tv = np.random.choice(["Yes", "No", "No internet service"], N)
streaming_movies = np.random.choice(["Yes", "No", "No internet service"], N)
device_protection = np.random.choice(["Yes", "No", "No internet service"], N)
online_backup = np.random.choice(["Yes", "No", "No internet service"], N)
phone_service = np.random.choice(["Yes", "No"], N, p=[0.9, 0.1])

total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, N), 2).clip(0)

# --- build a real underlying churn signal (this is what the model should learn) ---
churn_score = (
    (contract == "Month-to-month") * 1.8
    + (internet == "Fiber optic") * 0.6
    + (payment == "Electronic check") * 0.5
    + (support_tickets >= 3) * 1.1
    + (tenure < 12) * 1.4
    + (tech_support == "No") * 0.4
    + (monthly_charges > 90) * 0.5
    - (contract == "Two year") * 1.6
    - (tenure > 48) * 1.2
    + np.random.normal(0, 1.0, N)
)
churn_prob = 1 / (1 + np.exp(-(churn_score - 2.6)))
churn = (np.random.rand(N) < churn_prob).astype(int)

df = pd.DataFrame({
    "customerID": [f"C{i:05d}" for i in range(N)],
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "SupportTickets": support_tickets,
    "Churn": np.where(churn == 1, "Yes", "No"),
})

df.to_csv("data/telco_churn.csv", index=False)
print(f"Generated {N} rows -> data/telco_churn.csv")
print(f"Churn rate: {(df['Churn']=='Yes').mean():.2%}")
