# Customer Churn Prediction Engine

A Streamlit app that estimates whether a telecom customer is likely to leave, with suggested retention actions.

## How it works
1. Clean the customer data and add an average monthly spend feature
2. Scale numeric columns and one-hot encode categorical columns
3. Train a class-balanced Random Forest on an 80/20 stratified split

## Results (test set, 1,409 customers)
| Metric | Score |
|---|---|
| ROC-AUC | 0.818 |
| Accuracy | 77% |
| Churn recall | 63% |
| Churn precision | 55% |

The model finds about 6 in 10 customers who churn. Just over half of those it flags actually churn.

## Run locally
Use Python 3.12.

```bash
pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

## Next steps
- Tune the decision threshold to catch more churners
- Compare with Logistic Regression and XGBoost
