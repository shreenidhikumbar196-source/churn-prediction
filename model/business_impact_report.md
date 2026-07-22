# Business Impact Report — xgboost

## Confusion Matrix
|                | Predicted Stay | Predicted Churn |
|----------------|---------------:|-----------------:|
| **Actual Stay**  | 833 (TN) | 143 (FP) |
| **Actual Churn** | 233 (FN) | 191 (TP) |

## Assumptions
- Avg monthly revenue/customer: $65 (~₹5,200)
- Retention outreach cost per flagged customer: $15
- Retention success rate when contacted: 35%
- Extra months retained if successful: 6

## Without model (do nothing)
- All 424 actual churners are lost → **$165,360 in lost revenue**

## With model deployed
- 334 customers flagged as at-risk and contacted → outreach cost **$5,010**
- Of 191 correctly identified churners, 35% retained → **$26,072 revenue saved**
- Remaining churn (missed + unretained) still costs **$139,288**

## Net financial impact of deploying this model
**$47,133 improvement vs. no intervention**, on this test set of 1400 customers.

*(Swap the assumptions above for your actual product's ARPU/CAC numbers — this is the
part interviewers will ask about, so know these numbers cold.)*
