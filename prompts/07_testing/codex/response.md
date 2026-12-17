To trust the final model's F1 score, we need to verify that it generalizes to unseen customers, contains no target leakage, and was evaluated independently of model selection and threshold tuning.

For this IBM churn dataset, I recommend **nested stratified cross-validation, an untouched final test set, and bootstrap confidence intervals**, combined with several leakage and robustness checks.

# 1. Establish a reliable evaluation strategy

We have 7,043 customers, including 1,869 churners.

Use a stratified 80/20 train-test split.

| Dataset | Customers | Non-churn | Churn | Purpose |
|---|---:|---:|---:|---|
| Development set | 5,634 | 4,139 | 1,495 | Training, tuning and model selection |
| Final test set | 1,409 | 1,035 | 374 | Independent final evaluation |
| **Total** | **7,043** | **5,174** | **1,869** | |

```python
from sklearn.model_selection import train_test_split

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)
```

Once created, lock the test set.

Do not use it for:

- Feature selection.
- Hyperparameter tuning.
- Missing-value imputation decisions.
- Classification threshold optimization.
- Choosing between models.
- Ensemble weight optimization.

Because we have already explored some relationships between features and labels across the available dataset, a newly collected external or future-quarter test set would provide even stronger independent verification.

# 2. Use nested stratified cross-validation

Ordinary cross-validation can produce optimistic results when the same folds are repeatedly used to choose features, tune hyperparameters and report performance.

Nested cross-validation separates these activities.

| Validation level | Method | Purpose |
|---|---|---|
| Outer loop | 5-fold Stratified CV | Estimate generalization performance |
| Inner loop | 5-fold Stratified CV | Optimize models, features and thresholds |
| Final test | Locked 20% holdout | Verify the selected pipeline |

```text
                Full dataset — 7,043
                         │
             ┌───────────┴───────────┐
             ▼                       ▼
      Development set           Final test set
          5,634                     1,409
             │                         │
       5 outer folds                   │
             │                         │
       ┌─────┴─────┐                   │
       ▼           ▼                   │
 Outer training   Outer validation    │
       │           │                   │
  5 inner folds    │                   │
       │           │                   │
 Tune features     │                   │
 Tune parameters   │                   │
 Tune threshold    │                   │
       │           │                   │
       └──────────►F1                  │
                   │                   │
          Compare pipelines            │
                   │                   │
          Select and refit             │
                   └──────────────────►│
                                       ▼
                                 Final test F1
```

Each outer validation fold contains customers that were never used to optimize the corresponding model.

### What to report

| Fold | Precision | Recall | Binary F1 | Selected threshold |
|---|---:|---:|---:|---:|
| Fold 1 | — | — | — | — |
| Fold 2 | — | — | — | — |
| Fold 3 | — | — | — | — |
| Fold 4 | — | — | — | — |
| Fold 5 | — | — | — | — |
| **Mean** | — | — | — | — |
| **Standard deviation** | — | — | — | — |

A high mean F1 accompanied by substantial variation between folds deserves further investigation.

# 3. Verify that there is no data leakage

This is particularly important for the eight IBM files.

## 3.1 Customer leakage

The two sources describe the same 7,043 customers. Each customer must appear only once in the integrated dataset and belong to only one partition.

```python
assert df["customer_id"].is_unique

assert set(train_ids).isdisjoint(set(test_ids))
```

| Check | Expected result |
|---|---|
| Integrated rows | 7,043 |
| Unique customer IDs | 7,043 |
| Duplicate customer IDs | 0 |
| Customers shared between train and test | 0 |
| Missing targets | 0 |

The integration analysis has already verified uniqueness and join coverage. Partition independence must also be verified after splitting.

## 3.2 Target leakage

Confirm that the following fields are absent from the predictor matrix.

| Column | Reason |
|---|---|
| `Churn` | Duplicate target |
| `Churn Label` | Duplicate target |
| `Churn Value` | Target itself |
| `Customer Status` | Directly reveals the outcome |
| `Churn Category` | Post-churn information |
| `Churn Reason` | Post-churn information |
| `Churn Score` | Existing predictive score |
| `Satisfaction Score` | Unverified collection timing |
| `CLTV` | Unverified calculation methodology |
| `Customer ID` | Customer identifier |

Also check that no engineered feature was derived from these columns.

```python
forbidden = {
    "churn",
    "churn_label",
    "churn_value",
    "customer_status",
    "churn_category",
    "churn_reason",
    "churn_score",
    "satisfaction_score",
    "cltv",
    "customer_id"
}

assert forbidden.isdisjoint(X.columns)
```

Prefer maintaining an explicit approved feature list so that newly introduced columns cannot accidentally enter the model.

## 3.3 Preprocessing leakage

| Operation | Correct procedure |
|---|---|
| Imputation | Learn replacement values from training folds |
| Scaling | Fit scaler on training folds |
| One-hot encoding | Fit encoder on training folds |
| Target encoding | Use out-of-fold encoding |
| Feature selection | Perform inside cross-validation |
| SMOTE | Apply only to training folds |
| Class weighting | Calculate from training labels |
| Early stopping | Use an internal training validation subset |
| Threshold optimization | Use inner out-of-fold predictions |

Use a scikit-learn or imbalanced-learn pipeline wherever appropriate to enforce these boundaries.

# 4. Verify the classification threshold

Since our objective is binary F1, threshold tuning is an essential part of the model.

The correct procedure is:

1. Generate out-of-fold probabilities using the development data.
2. Find the probability threshold that maximizes positive-class F1.
3. Freeze the selected threshold.
4. Refit the model on the complete development set.
5. Apply the frozen threshold to the test probabilities.
6. Calculate the final test F1 once.

```python
from sklearn.metrics import precision_recall_curve
import numpy as np

precision, recall, thresholds = precision_recall_curve(
    y_dev,
    oof_probabilities,
    pos_label=1
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-12)
)

best_threshold = thresholds[np.argmax(f1_scores)]

test_probabilities = final_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)
```

The same principle applies within each outer fold of nested cross-validation.

### Threshold stability

I would also examine how sensitive validation F1 is to small changes in the threshold.

For example, if the selected threshold is 0.35, evaluate nearby values such as 0.30, 0.325, 0.375 and 0.40 on development predictions.

A broad region of similar F1 scores indicates a more stable decision rule than a narrow isolated maximum.

# 5. Calculate the final evaluation metrics

Although binary F1 is our primary metric, we should report supporting metrics to understand how the model achieves its score.

| Metric | Purpose | Priority |
|---|---|---|
| **Binary F1 (churn = 1)** | Primary evaluation objective | Highest |
| Precision | Reliability of predicted churners | High |
| Recall | Percentage of actual churners identified | High |
| Confusion matrix | Actual counts of errors | High |
| PR-AUC / Average Precision | Ranking quality for the positive class | High |
| ROC-AUC | Overall discrimination | Secondary |
| Accuracy | General reference | Low |
| Brier score | Probability quality | Secondary |

```python
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

print("Binary F1:", f1_score(
    y_test,
    test_predictions,
    average="binary",
    pos_label=1,
    zero_division=0
))

print("Precision:", precision_score(
    y_test, test_predictions, zero_division=0
))

print("Recall:", recall_score(
    y_test, test_predictions, zero_division=0
))

print("Accuracy:", accuracy_score(y_test, test_predictions))
print("ROC-AUC:", roc_auc_score(y_test, test_probabilities))
print("PR-AP:", average_precision_score(y_test, test_probabilities))

print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))
print(classification_report(
    y_test, test_predictions, zero_division=0
))
```

## Confusion matrix

| | Predicted stay (0) | Predicted churn (1) |
|---|---:|---:|
| **Actual stay (0)** | True Negative | False Positive |
| **Actual churn (1)** | False Negative | True Positive |

Independently verify the F1 calculation using:

\[
F1=\frac{2TP}{2TP+FP+FN}
\]

This also helps catch mistakes involving reversed labels or incorrect averaging.

# 6. Calculate a 95% confidence interval for F1

A single F1 score does not tell us how uncertain the estimate is.

With approximately 374 churners in the proposed test set, sampling variability matters.

I recommend using **10,000 bootstrap resamples** of the final test predictions.

```python
import numpy as np
from sklearn.metrics import f1_score

def bootstrap_f1(y_true, y_pred, n_bootstrap=10000):
    rng = np.random.default_rng(42)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    scores = []

    for _ in range(n_bootstrap):
        indices = rng.choice(
            len(y_true),
            size=len(y_true),
            replace=True
        )

        score = f1_score(
            y_true[indices],
            y_pred[indices],
            average="binary",
            pos_label=1,
            zero_division=0
        )

        scores.append(score)

    return {
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "lower_95": np.percentile(scores, 2.5),
        "upper_95": np.percentile(scores, 97.5)
    }
```

### Example of how to report the result

> Final test F1 = 0.724, with a 95% bootstrap confidence interval of [0.687, 0.759].

These numbers are illustrative.

The interval quantifies test-sample uncertainty for the fitted model. It does not capture all uncertainty arising from retraining, feature selection or future changes in customer behavior.

# 7. Compare against simple baselines

The model should demonstrate meaningful improvement over simple prediction strategies.

The dataset's churn prevalence is approximately 26.54%.

| Baseline | Expected or calculated F1 |
|---|---:|
| Predict everyone stays | 0.000 |
| Random predictions at the churn prevalence | Approximately 0.265 |
| Predict everyone churns | Approximately 0.419 |
| Logistic Regression | To be measured |
| Random Forest | To be measured |
| XGBoost | To be measured |
| CatBoost | To be measured |

The always-churn baseline is especially important because it achieves perfect recall.

\[
F1_{\text{always churn}}
=\frac{2(0.2654)}{1+0.2654}
\approx 0.419
\]

A useful model should substantially outperform this baseline and justify any additional complexity over logistic regression.

# 8. Perform robustness and sanity checks

## 8.1 Label permutation test

Randomly shuffle the churn labels and rerun the validation pipeline.

Repeat the experiment, for example, 100 times initially.

| Experiment | Expected behavior |
|---|---|
| Original churn labels | Meaningful predictive performance |
| Shuffled churn labels | Performance falls toward a no-information baseline |

If the model still achieves unusually strong F1 with shuffled labels, investigate leakage, incorrect data splitting or implementation errors.

Threshold-optimized models can achieve approximately the always-positive baseline even with shuffled labels, so F1 is not expected to fall to zero.

## 8.2 Random seed stability

Repeat development-set cross-validation with several random seeds.

| Seed | Mean CV F1 | Standard deviation |
|---|---:|---:|
| 42 | — | — |
| 123 | — | — |
| 2024 | — | — |
| 2025 | — | — |
| 999 | — | — |

Keep the final test set unchanged.

Large differences between seeds suggest that performance depends heavily on which customers appear in particular training folds.

## 8.3 Feature ablation tests

Remove feature groups individually and retrain the model.

| Experiment | Purpose |
|---|---|
| All approved features | Reference model |
| Remove demographic features | Assess demographic dependence |
| Remove geography | Detect geographic memorization |
| Remove cumulative financial features | Check potential temporal leakage |
| Remove referral features | Measure reliance on referrals |
| Remove engineered features | Verify feature engineering benefits |
| CSV features only | Assess source dependence |
| XLSX features only | Assess source dependence |
| Remove conflicting source variables | Detect integration artifacts |

A dramatic performance collapse after removing one suspicious feature should trigger investigation.

## 8.4 Source consistency tests

This is especially important for our IBM integration because the two sources disagree on some features.

I would specifically compare:

- CSV versus XLSX `Dependents`.
- CSV versus XLSX `Contract`.
- CSV versus XLSX payment methods.
- CSV versus XLSX internet types.
- Models with and without source disagreement indicators.

We need to verify that the classifier learns customer behavior rather than differences introduced by the two data preparation processes.

# 9. Evaluate performance across customer segments

A good overall F1 may conceal poor performance for particular customer groups.

I would generate the following subgroup report.

| Segment | Customers | Actual churners | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| New customers | — | — | — | — | — |
| Long-term customers | — | — | — | — | — |
| Month-to-month contract | — | — | — | — | — |
| One-year contract | — | — | — | — | — |
| Two-year contract | — | — | — | — | — |
| Fiber optic customers | — | — | — | — | — |
| DSL customers | — | — | — | — | — |
| Senior citizens | — | — | — | — | — |
| Non-senior citizens | — | — | — | — | — |
| Female customers | — | — | — | — | — |
| Male customers | — | — | — | — | — |

Use the same frozen classification threshold for every segment.

Include sample sizes and confidence intervals where possible. Small subgroups can have unstable F1 estimates, especially when they contain few churners.

# 10. Check for overfitting

Compare training, validation and final test performance.

| Scenario | Training F1 | CV F1 | Test F1 | Interpretation |
|---|---:|---:|---:|---|
| A | 0.98 | 0.68 | 0.65 | Likely overfitting |
| B | 0.76 | 0.73 | 0.72 | Good generalization |
| C | 0.99 | 0.98 | 0.99 | Investigate leakage |
| D | 0.52 | 0.50 | 0.49 | Possible underfitting |
| E | 0.80 | 0.76 | 0.61 | Investigate instability or distribution shift |

These are hypothetical examples.

I would investigate a validation-to-test F1 decrease exceeding approximately 0.03–0.05, while considering confidence intervals and sample variability. This is a diagnostic guideline, not a universal acceptance threshold.

# 11. Verify real-world predictive validity

**This is the most important limitation of the current IBM dataset.**

We know that the available records are Q3 observations. We do not have a separate historical feature snapshot and subsequent churn period.

Even excellent cross-validation results cannot establish that the model can accurately forecast future churn.

The strongest verification would use an out-of-time test.

| Period | Purpose |
|---|---|
| Historical quarters | Train the model |
| Subsequent quarter | Validate and select the model |
| Future unseen quarter | Final independent test |

For example:

```text
Through June 30          July 1             July–September
───────────────────────────│─────────────────────────────
 Historical customer       │         Observe actual
 features                  │         future churn
                           │
                    Generate predictions
```

All input features must be available at the prediction date.

Until such data is available, describe the result as **held-out classification performance on the IBM dataset**, with prospective forecasting performance remaining unverified.

# 12. Final model verification checklist

Before accepting the final model, I would require the following checks.

| Verification | Acceptance criterion |
|---|---|
| Customer uniqueness | One row per customer |
| Train/test independence | Zero overlapping customer IDs |
| Target leakage | No outcome-derived predictors |
| Temporal leakage | Feature availability verified |
| Preprocessing leakage | All transformations fitted inside training folds |
| Model selection | Nested stratified validation |
| Metric correctness | Binary F1, positive label = 1 |
| Threshold selection | Optimized without final test labels |
| Baseline comparison | Meaningful improvement over simple baselines |
| Stability | Consistent validation results across folds and seeds |
| Statistical uncertainty | 95% bootstrap confidence interval reported |
| Sanity check | Shuffled-label performance near no-information baseline |
| Subgroup evaluation | Performance differences investigated |
| Reproducibility | Saved pipeline, feature list, seed, versions and threshold |
| External validity | Future-quarter evaluation when available |

# 13. Final reporting template

The final model report should contain:

| Metric | Result |
|---|---|
| Selected model | To be determined |
| Number of predictors | — |
| Training customers | 5,634 |
| Test customers | 1,409 |
| Selected probability threshold | — |
| Mean nested CV F1 | — |
| CV F1 standard deviation | — |
| **Final test binary F1** | **—** |
| 95% confidence interval | — |
| Test precision | — |
| Test recall | — |
| Average precision | — |
| ROC-AUC | — |
| True positives | — |
| False positives | — |
| True negatives | — |
| False negatives | — |

## My recommendation

For this specific project, I would trust the reported F1 as an estimate of performance on similar IBM customers after completing five essential steps:

1. **Remove target leakage and verify feature availability.**
2. **Use nested stratified cross-validation for model and threshold selection.**
3. **Evaluate the frozen pipeline exactly once on an untouched 20% test set.**
4. **Report binary F1 with a 95% bootstrap confidence interval.**
5. **Run shuffled-label, source consistency, subgroup and stability checks.**

No model has yet been trained or evaluated, so the actual F1 remains unknown. A future-quarter test would provide the strongest evidence that the classifier can identify customers before they churn.