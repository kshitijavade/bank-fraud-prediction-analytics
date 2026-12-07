# BANK FRAUD PREDICTION ANALYTICS

Detecting fraudulent transactions in a dataset of **6,362,620** transactions, and turning the results into an interactive Power BI dashboard.

## Key findings
- **8,213 frauds (0.129%)** of all transactions, a highly imbalanced problem.
- Fraud occurs **only in TRANSFER and CASH_OUT** transactions.
- About **98% of frauds empty the sender's account**.
- The existing rule-based flag (`isFlaggedFraud`) caught only **16** of the 8,213 frauds.
- Fraud rate is highest at **night** (about 22% of transactions at 4 AM), because normal volume drops while fraud stays steady.
- Fraud rate rises sharply with transaction amount.

## Data cleaning
- No missing values, no duplicate rows.
- Zero balances on merchant destinations (`nameDest` starts with `M`) are valid behaviour, so no imputation was done.
- Skewed `amount`: log transform (`log_amount`) and a flag for the top 1% (`is_high_amount`). No rows were removed.
- Multicollinearity: the balance columns are almost identical (before and after), so balance-difference features were engineered (`balance_diff_orig`, `balance_diff_dest`).

## Models
Logistic Regression, Random Forest and XGBoost, trained on an 80/20 stratified split with class weighting.

| Tuned model | ROC-AUC | PR-AUC |
|---|---|---|
| **XGBoost (selected)** | **0.9982** | **0.8617** |
| Random Forest | 0.9978 | 0.8329 |
| Logistic Regression | 0.9775 | 0.5504 |

PR-AUC is the deciding metric because fraud is so rare: a model that always predicts "not fraud" would be 99.87% accurate.

**Decision threshold:** 0.9084, chosen to keep recall near 90% while improving precision.

**Final results on the 20% hold-out set (1,272,524 transactions):**

| | Count |
|---|---|
| Frauds caught (TP) | 1,474 |
| Frauds missed (FN) | 169 |
| False alarms (FP) | 3,612 |
| Correct non-fraud (TN) | 1,267,269 |

Fraud recall **0.897**, fraud precision **0.290**.

## Dashboard
Interactive Power BI report: KPI cards, daily fraud trend, fraud rate by hour, heatmap by time of day and week, fraud rate by amount band, and key insights, filtered by transaction type, day and time of day.

![Dashboard](screenshot.png)

- Power BI template: [Fraud_Analytics_Dashboard.pbit](Fraud_Analytics_Dashboard.pbit)
- PDF export: [dashboard/dashboard.pdf](dashboard.pdf)
- Power BI file (too large for GitHub): [https://drive.google.com/file/d/1nC5o7HJ7jQNTr9VCWdhchLwxSF25wLRI/view?usp=sharing]

## Recommendations
- Score every TRANSFER and CASH_OUT in real time, before approval.
- Use step-up authentication (OTP, biometrics) above the risk threshold.
- Apply limits on new accounts and on transactions that empty the account.
- Send high-risk transactions to a review queue and retrain the model regularly.
- Measure success with an A/B test: fraud loss, detection rate, false positives and customer friction before and after.

## How to run
1. Download the dataset from [https://drive.google.com/file/d/1wMZFAgJkOwDUiQMscZh4fD0BZxEK6k6d/view?usp=sharing] and save it as `data.csv` next to `Analysis.ipynb`.
2. Install the packages: `pip install pandas numpy scikit-learn xgboost joblib matplotlib seaborn`
3. Run `Analysis.ipynb` from top to bottom.

## Using the saved model
`best_fraud_model_tuned.pkl` stores the final XGBoost model together with its decision threshold and feature list.
```python
import joblib
artifact = joblib.load("best_fraud_model_tuned.pkl")
model, threshold, features = artifact["model"], artifact["threshold"], artifact["features"]

scores = model.predict_proba(X_new[features])[:, 1]
is_fraud = (scores >= threshold).astype(int)
```
Use the same preprocessing as the notebook, and the same scikit-learn and XGBoost versions, or the file may not load.

## Files
- `Analysis.ipynb`: analysis, modelling and evaluation
- `best_fraud_model_tuned.pkl`: saved model
- `dashboard/`: dashboard PDF and screenshots
