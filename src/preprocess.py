"""
Feature engineering + preprocessing pipeline.
Built as a sklearn Pipeline so the exact same transform logic used in
training is reused at inference time inside the FastAPI app (no train/serve skew).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "SupportTickets",
    "avg_monthly_spend", "charges_per_tenure_month", "tenure_bucket_num",
]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "high_support_load",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive signal-carrying features beyond the raw columns."""
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    # avoid div-by-zero for brand new customers
    safe_tenure = df["tenure"].replace(0, 1)

    df["avg_monthly_spend"] = df["TotalCharges"] / safe_tenure
    df["charges_per_tenure_month"] = df["MonthlyCharges"] / safe_tenure

    # tenure bucket: new / mid / loyal customers churn very differently
    df["tenure_bucket_num"] = pd.cut(
        df["tenure"], bins=[-1, 6, 12, 24, 48, 100], labels=[0, 1, 2, 3, 4]
    ).astype(int)

    # flag customers who've raised a lot of support tickets (churn risk signal)
    df["high_support_load"] = (df["SupportTickets"] >= 3).map({True: "Yes", False: "No"})

    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
