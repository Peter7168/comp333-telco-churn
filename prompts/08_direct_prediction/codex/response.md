I’ll check the files and churn rates, compare prediction methods on held-out training rows, then verify the CSV against all 1,409 test IDs.

About 26.5% of training customers churned. I’m using F1 to balance catching churners against false alarms. Gradient boosting led the first comparison, and I’ll check whether giving churners more weight improves it.

[Download predictions.csv](sandbox:/mnt/data/predictions.csv)

The CSV contains exactly **1,409 rows** and two columns, `row_id` and `churn`, with no duplicate IDs.

| Prediction | Customers | Percentage |
|---|---:|---:|
| Stayed (0) | 1,033 | 73.3% |
| Churned (1) | 376 | 26.7% |
| **Total** | **1,409** | **100%** |

### How I made the predictions

1. Analyzed 5,634 labeled training customers, of whom 26.5% churned.
2. Compared four machine learning models using five-fold stratified cross-validation in Python and scikit-learn.
3. Selected a **histogram gradient boosting classifier** using 31 features, including tenure, contract type, monthly charges, payment method and referrals.
4. Chose a probability threshold of 0.43 to maximize F1, balancing precision and recall.
5. Retrained the selected model on all 5,634 training rows and generated predictions for every test customer.

### Validation results

| Metric | Score |
|---|---:|
| Precision | 69.74% |
| Recall | 70.43% |
| F1 score | 70.08% |

These are cross-validation results used for model selection. Actual test performance remains unknown because the test file contains no churn labels.