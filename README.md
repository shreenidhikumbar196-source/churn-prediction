# Customer Churn Prediction — MLOps Project

Predicts which subscription/telecom customers are likely to churn, quantifies the
**business cost/benefit** of acting on those predictions, and serves the model as a
Dockerized API with prediction logging and a CI/CD pipeline.

Built to demonstrate the full lifecycle: EDA → feature engineering → imbalanced
classification → explainability → business framing → containerized serving →
automated testing/CI — not just a notebook with an accuracy score.

## Why this isn't "just another churn notebook"

| Typical tutorial project | This project |
|---|---|
| Raw columns only | Engineered features (tenure buckets, spend ratios, support-load flag) |
| Reports accuracy | Reports precision/recall/F1/ROC-AUC (accuracy is meaningless on ~30% imbalanced churn data) |
| Ignores class imbalance | SMOTE oversampling on the training fold only |
| "Model says X" | SHAP explainability — shows *why* a customer is flagged |
| Stops at training | ₹/$ business impact report: cost of outreach vs. revenue saved vs. doing nothing |
| `model.pkl` in a notebook | FastAPI service, Dockerized, with Postgres prediction logging |
| No tests | Pytest suite incl. a sanity test that a risky-profile customer scores higher than a loyal one |
| Manual everything | GitHub Actions CI: lint → train → test → build Docker image on every push |

## Architecture

```
churn-prediction/
├── data/
│   ├── generate_sample_data.py   # synthetic data generator (swap for real Kaggle CSV)
│   └── telco_churn.csv
├── src/
│   ├── preprocess.py             # feature engineering + sklearn ColumnTransformer
│   └── train.py                  # trains LR baseline + XGBoost, SHAP, business report
├── app/
│   ├── main.py                   # FastAPI: /health, /predict, /predictions/log
│   └── schema.py                 # pydantic request/response models
├── tests/
│   └── test_api.py               # pytest suite
├── model/                        # generated: model.pkl, metrics.json, plots/, report
├── Dockerfile                    # multi-stage, non-root, healthcheck
├── docker-compose.yml            # api + postgres (prediction logging)
├── requirements.txt
└── .github/workflows/ci.yml      # lint -> train -> test -> docker build
```

## ⚠️ About the dataset

`data/generate_sample_data.py` creates a **synthetic** dataset with realistic
correlations (month-to-month contracts, fiber optic, electronic check payment,
low tenure, high support tickets → higher churn) so the entire pipeline runs
out of the box.

**For your actual resume/portfolio version**, download the real
[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
from Kaggle and drop it in as `data/telco_churn.csv` — it has the exact same
column names, so nothing else needs to change. Then you can honestly say
"trained on the industry-standard Telco churn dataset," which recruiters recognize.

## Run it locally (no Docker)

```bash
pip install -r requirements.txt
python data/generate_sample_data.py    # or drop in the real Kaggle CSV
python src/train.py                    # trains model, saves model/model.pkl, plots, report
uvicorn app.main:app --reload          # serves API on http://localhost:8000
```

Open http://localhost:8000/docs for interactive Swagger UI to test `/predict` directly.

## Run it with Docker (the actual point of this project)

```bash
docker compose up --build
```

This starts:
- **`db`** — Postgres container that stores every prediction made (input, probability, risk tier, timestamp)
- **`api`** — the FastAPI service on `http://localhost:8000`

Check it's alive:
```bash
curl http://localhost:8000/health
```

Make a prediction:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_customer.json
```

See recent predictions logged to the DB:
```bash
curl http://localhost:8000/predictions/log
```

> Note: `model/model.pkl` must exist before building the image (run `python src/train.py`
> locally first) — the Dockerfile copies the trained artifact in rather than training
> inside the container, which keeps the image small and the build fast.

## What to say about this in an interview

1. **"Why SMOTE and not just class_weight?"** — Both are valid; I used SMOTE to
   synthetically balance the *training* fold only (never touch the test set,
   or you leak information), and can compare against class-weighting as an ablation.
2. **"Why XGBoost over Logistic Regression if LR is more interpretable?"** — I kept
   LR as an interpretable baseline and picked the final model on ROC-AUC, but used
   SHAP specifically so the "black box" XGBoost model is *just as explainable*
   per-prediction as LR's coefficients — best of both.
3. **"How do you know the model is actually useful, not just accurate?"** — the
   business impact report (`model/business_impact_report.md`) — walks through
   confusion-matrix-driven $ cost/benefit of deploying vs. doing nothing.
4. **"How would this scale / stay reliable in production?"** — Postgres logging
   of every prediction is the seed of a monitoring/drift-detection system; CI
   pipeline catches regressions before merge; Docker ensures the exact same
   environment in dev and prod.

## Tests

```bash
pytest tests/ -v
```

Covers: health check, prediction schema validity, input validation (422 on bad
enum values), prediction logging, and a business-logic sanity check that a
risky-profile customer scores a higher churn probability than a loyal one.

## CI/CD

`.github/workflows/ci.yml` runs on every push/PR to `main`:
1. Lint (`flake8`)
2. Regenerate sample data + train the model (so tests have a `model.pkl` to load)
3. Run the pytest suite
4. Build the Docker image (build-only, not pushed — wire up a registry push step
   if you want to deploy from CI)

## Next steps if you want to push this further

- Swap SQLite/Postgres logging for a proper feature store + drift-detection job
  (e.g., compare incoming feature distributions vs. training distribution weekly)
- Add a `/retrain` endpoint or scheduled retraining job
- Push the Docker image to Docker Hub / AWS ECR from CI and deploy to a small
  cloud instance (Render, Railway, or an EC2 free-tier box) for a live demo link
- A/B test the retention-offer economics assumptions in `src/train.py` against
  real campaign data if you get access to any
