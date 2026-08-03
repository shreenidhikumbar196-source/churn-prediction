"""
Trains a churn prediction model end to end:
1. Load + engineer features
2. Train Logistic Regression (interpretable baseline) and XGBoost (main model)
3. Evaluate with precision/recall/F1/ROC-AUC (never bare accuracy on imbalanced data)
4. Generate SHAP explainability plots for the final model
5. Translate model performance into a business cost/benefit report
6. Save the winning model + preprocessing pipeline as a single artifact for serving

Run: python src/train.py
"""
import json
import sys
import os

import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from imblearn.over_sampling import SMOTE  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report, roc_auc_score,
    confusion_matrix, roc_curve,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

sys.path.append(os.path.dirname(__file__))
from preprocess import engineer_features, build_preprocessor, NUMERIC_FEATURES, CATEGORICAL_FEATURES  # noqa: E402

DATA_PATH = "data/telco_churn.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("model/plots", exist_ok=True)

# --- assumed business economics (tune these to your case study) ---
AVG_MONTHLY_REVENUE_PER_CUSTOMER = 65      # ~ MonthlyCharges average
RETENTION_OFFER_COST = 15                  # cost of a discount/retention outreach per flagged customer
MONTHS_RETAINED_IF_SUCCESSFUL = 6          # assumed extra lifetime months if retention succeeds
RETENTION_SUCCESS_RATE = 0.35              # fraction of contacted at-risk customers who actually stay


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = engineer_features(df)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def business_impact_report(y_test, y_pred, y_prob, model_name):
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # Cost WITHOUT model: every churner who leaves = lost revenue, no intervention
    revenue_lost_no_model = (
        (tp + fn) * AVG_MONTHLY_REVENUE_PER_CUSTOMER * MONTHS_RETAINED_IF_SUCCESSFUL
    )

    # Cost WITH model: contact everyone flagged as at-risk (TP + FP), pay retention cost,
    # recover revenue only for the TP fraction that actually respond
    outreach_cost = (tp + fp) * RETENTION_OFFER_COST
    revenue_saved = tp * RETENTION_SUCCESS_RATE * AVG_MONTHLY_REVENUE_PER_CUSTOMER * MONTHS_RETAINED_IF_SUCCESSFUL
    revenue_still_lost = (
        fn * AVG_MONTHLY_REVENUE_PER_CUSTOMER * MONTHS_RETAINED_IF_SUCCESSFUL
    ) + (
        tp * (1 - RETENTION_SUCCESS_RATE) * AVG_MONTHLY_REVENUE_PER_CUSTOMER * MONTHS_RETAINED_IF_SUCCESSFUL
    )

    net_position_with_model = revenue_saved - outreach_cost - revenue_still_lost
    net_position_without_model = -revenue_lost_no_model

    net_benefit = net_position_with_model - net_position_without_model

    report = f"""# Business Impact Report — {model_name}

## Confusion Matrix
|                | Predicted Stay | Predicted Churn |
|----------------|---------------:|-----------------:|
| **Actual Stay**  | {tn} (TN) | {fp} (FP) |
| **Actual Churn** | {fn} (FN) | {tp} (TP) |

## Assumptions
- Avg monthly revenue/customer: ${AVG_MONTHLY_REVENUE_PER_CUSTOMER} (~₹{AVG_MONTHLY_REVENUE_PER_CUSTOMER * 80:,.0f})
- Retention outreach cost per flagged customer: ${RETENTION_OFFER_COST}
- Retention success rate when contacted: {RETENTION_SUCCESS_RATE:.0%}
- Extra months retained if successful: {MONTHS_RETAINED_IF_SUCCESSFUL}

## Without model (do nothing)
- All {tp + fn} actual churners are lost → **${revenue_lost_no_model:,.0f} in lost revenue**

## With model deployed
- {tp + fp} customers flagged as at-risk and contacted → outreach cost **${outreach_cost:,.0f}**
- Of {tp} correctly identified churners, {RETENTION_SUCCESS_RATE:.0%} retained → **${revenue_saved:,.0f} revenue saved**
- Remaining churn (missed + unretained) still costs **${revenue_still_lost:,.0f}**

## Net financial impact of deploying this model
**${net_benefit:,.0f} improvement vs. no intervention**, on this test set of {len(y_test)} customers.

*(Swap the assumptions above for your actual product's ARPU/CAC numbers — this is the
part interviewers will ask about, so know these numbers cold.)*
"""
    with open(f"{MODEL_DIR}/business_impact_report.md", "w") as f:
        f.write(report)
    return net_benefit


def plot_roc(y_test, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODEL_DIR}/plots/roc_curve.png", dpi=120)
    plt.close()


def main():
    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # handle class imbalance via SMOTE on the training set only
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train_t, y_train)
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    print(f"After SMOTE:  {pd.Series(y_train_res).value_counts().to_dict()}")

    results = {}

    # --- Baseline: Logistic Regression ---
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_res, y_train_res)
    lr_prob = lr.predict_proba(X_test_t)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    results["logistic_regression"] = {
        "roc_auc": roc_auc_score(y_test, lr_prob),
        "report": classification_report(y_test, lr_pred, output_dict=True),
    }

    # --- Main model: XGBoost ---
    xgb = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=42,
    )
    xgb.fit(X_train_res, y_train_res)
    xgb_prob = xgb.predict_proba(X_test_t)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, xgb_prob)
    f2 = (5 * precision * recall) / (4 * precision + recall + 1e-9)
    best_threshold = thresholds[f2[:-1].argmax()]
    xgb_pred = (xgb_prob >= best_threshold).astype(int)
    print(f"Best threshold: {best_threshold:.3f}")
    results["xgboost"] = {
        "roc_auc": roc_auc_score(y_test, xgb_prob),
        "report": classification_report(y_test, xgb_pred, output_dict=True),
    }

    print("\n=== Logistic Regression ===")
    print(classification_report(y_test, lr_pred))
    print(f"ROC-AUC: {results['logistic_regression']['roc_auc']:.4f}")

    print("\n=== XGBoost ===")
    print(classification_report(y_test, xgb_pred))
    print(f"ROC-AUC: {results['xgboost']['roc_auc']:.4f}")

    # pick the better model on ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = xgb if best_name == "xgboost" else lr
    best_prob = xgb_prob if best_name == "xgboost" else lr_prob
    best_pred = xgb_pred if best_name == "xgboost" else lr_pred
    print(f"\nBest model: {best_name}")

    # --- SHAP explainability (on the winning model) ---
    try:
        feature_names = preprocessor.get_feature_names_out()
        if best_name == "xgboost":
            explainer = shap.TreeExplainer(best_model)
            shap_values = explainer.shap_values(X_test_t)
        else:
            explainer = shap.LinearExplainer(best_model, X_train_res)
            shap_values = explainer.shap_values(X_test_t)

        plt.figure()
        shap.summary_plot(shap_values, X_test_t, feature_names=feature_names, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(f"{MODEL_DIR}/plots/shap_summary.png", dpi=120, bbox_inches="tight")
        plt.close()
        print(f"SHAP summary plot saved -> {MODEL_DIR}/plots/shap_summary.png")
    except Exception as e:
        print(f"SHAP plot generation skipped: {e}")

    plot_roc(y_test, best_prob, best_name)
    net_benefit = business_impact_report(y_test, best_pred, best_prob, best_name)
    print(f"Net business benefit vs no model: ${net_benefit:,.0f}")

    # --- Save everything needed for serving as ONE artifact ---
    artifact = {
        "preprocessor": preprocessor,
        "model": best_model,
        "model_name": best_name,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "threshold": float(best_threshold) if best_name == "xgboost" else 0.5,
    }
    joblib.dump(artifact, f"{MODEL_DIR}/model.pkl")
    print(f"Saved serving artifact -> {MODEL_DIR}/model.pkl")

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "logistic_regression_auc": results["logistic_regression"]["roc_auc"],
            "xgboost_auc": results["xgboost"]["roc_auc"],
            "net_business_benefit_usd": net_benefit,
        }, f, indent=2)


if __name__ == "__main__":
    main()
