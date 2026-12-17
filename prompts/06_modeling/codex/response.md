## 1. Recommended model

I would train **CatBoostClassifier as the primary model**, alongside logistic regression, Random Forest, XGBoost and LightGBM as benchmarks.

CatBoost is a particularly good candidate for this dataset because we have:

- 7,043 customers, a relatively small tabular dataset.
- A mixture of categorical, binary and numerical features.
- Potential nonlinear relationships and interactions.
- Moderate class imbalance.
- Several categorical features that can benefit from native categorical encoding.

However, I would select the final model using cross-validated **binary F1 for churn = 1**, rather than assuming CatBoost will win.

## 2. Models to compare

| Model | Advantages | Disadvantages | Priority |
|---|---|---|---|
| Logistic Regression | Fast, interpretable, strong baseline | Limited nonlinear relationships | High |
| Random Forest | Robust, captures interactions | Can underperform boosting on tabular data | Medium |
| XGBoost | Strong performance, extensive regularization | Requires more preprocessing and tuning | High |
| LightGBM | Efficient, flexible, native categorical support | Can overfit smaller datasets | High |
| **CatBoost** | Native categorical handling, nonlinear interactions, useful regularization | More complex interpretation | **Highest** |
| SVM | Can perform well on smaller datasets | Requires scaling and more involved probability estimation | Optional |
| Neural Network | Flexible nonlinear modeling | Limited training data and higher tuning complexity | Low |

I would prioritize the first five models.

# 3. Evaluation metric

The optimization metric must be **binary F1 with churn as the positive class**.

\[
F_1=\frac{2TP}{2TP+FP+FN}
\]

Where:

| Outcome | Meaning |
|---|---|
| True Positive (TP) | Correctly predicted churner |
| False Positive (FP) | Predicted churn for a customer who stayed |
| False Negative (FN) | Missed a customer who churned |
| True Negative (TN) | Correctly predicted non-churner |

In Python:

```python
from sklearn.metrics import f1_score

f1 = f1_score(
    y_true,
    y_pred,
    average="binary",
    pos_label=1
)
```

Do not use accuracy, macro F1 or weighted F1 as the model selection metric.

### Why accuracy is misleading here

Our target distribution is:

| Class | Customers | Percentage |
|---|---:|---:|
| Stayed / Joined (0) | 5,174 | 73.46% |
| Churned (1) | 1,869 | 26.54% |

A classifier predicting that every customer will stay would achieve:

- Accuracy = 73.46%
- Recall for churn = 0%
- F1 for churn = 0%

It would be completely ineffective for identifying churners.

# 4. Train, validation and test strategy

I recommend a **stratified 80/20 train-test split with five-fold cross-validation**.

| Dataset | Approximate customers | Purpose |
|---|---:|---|
| Training and validation | 5,634 | Model selection, feature selection and tuning |
| Test | 1,409 | Final unbiased evaluation |

Inside the training dataset, use stratified five-fold cross-validation.

```text
                7,043 customers
                       │
            Stratified 80/20 split
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
    Training: 5,634             Test: 1,409
          │                         │
    5-fold stratified           Keep untouched
    cross-validation                │
          │                         │
    Model comparison                │
    Feature selection               │
    Hyperparameter tuning           │
    Threshold optimization          │
          │                         │
    Select final model              │
          │                         │
    Refit on training data          │
          └────────────┬────────────┘
                       ▼
              Final test F1
```

Use identical folds for every model to ensure fair comparisons.

All learned preprocessing, feature selection and resampling must occur within the training folds.

Because the available files contain one quarter of data, stratified validation is appropriate for the current classification experiment. For future churn forecasting, a chronological holdout would be preferable once historical snapshots become available.

# 5. Handle class imbalance

The imbalance ratio is:

\[
\frac{5174}{1869}=2.77
\]

This is moderate imbalance. I would compare three approaches.

| Approach | Configuration | Recommendation |
|---|---|---|
| Original distribution | No class weighting | Baseline |
| Class weighting | Give churners approximately 2.77 times the weight | Test |
| SMOTE/SMOTENC | Synthetic minority observations | Optional experiment |

### Recommended class weighting

| Model | Parameter |
|---|---|
| Logistic Regression | `class_weight="balanced"` |
| Random Forest | `class_weight="balanced"` |
| XGBoost | `scale_pos_weight=2.77` |
| LightGBM | `scale_pos_weight=2.77` |
| CatBoost | `class_weights=[1, 2.77]` |

In practice, calculate the imbalance ratio from each training fold.

I would also test intermediate weights such as 1.5 and 2.0. The fully balanced weight does not necessarily maximize F1.

I would start without SMOTE. With 1,869 positive examples, there is sufficient data to evaluate weighting and threshold optimization first.

# 6. Hyperparameter tuning

I would use randomized search or Optuna with approximately 30–60 trials per boosting model, depending on computational resources.

## CatBoost

| Hyperparameter | Values to test |
|---|---|
| `iterations` | 300–1,500 |
| `depth` | 4, 5, 6, 7, 8 |
| `learning_rate` | 0.01–0.15 |
| `l2_leaf_reg` | 1–20 |
| `random_strength` | 0–5 |
| `class_weights` | [1,1], [1,1.5], [1,2], [1,2.77] |
| `loss_function` | Logloss |

My initial configuration would be:

```python
from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=800,
    depth=6,
    learning_rate=0.05,
    l2_leaf_reg=5,
    loss_function="Logloss",
    eval_metric="Logloss",
    random_seed=42,
    verbose=False
)
```

I would train with Logloss, use early stopping on an internal validation subset, and select configurations according to validation F1 after threshold optimization.

## XGBoost and LightGBM

| Hyperparameter | Values to test |
|---|---|
| `n_estimators` | 200–1,200 |
| `learning_rate` | 0.01–0.15 |
| `max_depth` | 3–8 |
| `subsample` | 0.6–1.0 |
| `colsample_bytree` | 0.6–1.0 |
| `reg_alpha` | 0–10 |
| `reg_lambda` | 0.1–20 |
| `scale_pos_weight` | 1–3 |

For LightGBM, also tune `num_leaves` and `min_child_samples` to control overfitting.

## Random Forest

| Hyperparameter | Values to test |
|---|---|
| `n_estimators` | 300, 500, 800 |
| `max_depth` | 5, 10, 15, None |
| `min_samples_leaf` | 1, 3, 5, 10, 20 |
| `max_features` | sqrt, log2, 0.5 |
| `class_weight` | None, balanced |

## Logistic Regression

| Hyperparameter | Values to test |
|---|---|
| `C` | 0.001, 0.01, 0.1, 1, 10, 100 |
| `penalty` | L1, L2 |
| `class_weight` | None, balanced |
| `solver` | saga |

# 7. Optimize the classification threshold

**This is one of the most important steps for maximizing binary F1.**

Most classifiers use a default threshold of 0.5.

\[
\hat y =
\begin{cases}
1 & P(\text{churn}) \geq 0.5\\
0 & P(\text{churn}) < 0.5
\end{cases}
\]

The threshold that maximizes F1 may be different.

For example, the following hypothetical results illustrate the trade-off.

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.20 | 0.50 | 0.90 | 0.643 |
| 0.30 | 0.60 | 0.83 | 0.697 |
| **0.35** | **0.66** | **0.80** | **0.723** |
| 0.40 | 0.68 | 0.75 | 0.713 |
| 0.50 | 0.73 | 0.63 | 0.676 |
| 0.60 | 0.78 | 0.50 | 0.609 |

These are illustrative values, not measured results from the IBM data.

### Python implementation

```python
import numpy as np
from sklearn.metrics import precision_recall_curve

def find_best_threshold(y_true, y_probability):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        y_probability,
        pos_label=1
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = np.argmax(f1_scores)

    return {
        "threshold": thresholds[best_index],
        "f1": f1_scores[best_index],
        "precision": precision[best_index],
        "recall": recall[best_index]
    }
```

Use out-of-fold training predictions to determine the threshold. For an unbiased cross-validation comparison, tune thresholds within inner folds and evaluate them on separate outer validation folds.

Never optimize the threshold on the final test set.

# 8. How I would choose between models

I would maintain a model comparison table like this.

| Model | Mean CV F1 ↑ | F1 Std ↓ | Precision | Recall | Optimal threshold | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| XGBoost | — | — | — | — | — | — |
| LightGBM | — | — | — | — | — | — |
| CatBoost | — | — | — | — | — | — |
| Ensemble | — | — | — | — | — | — |

Only the selected final model would receive a final test F1 score.

### Selection criteria

| Priority | Criterion |
|---|---|
| 1 | Highest mean validation binary F1 for churn = 1 |
| 2 | Consistency across validation folds |
| 3 | Absence of target leakage |
| 4 | Generalization and resistance to overfitting |
| 5 | Simplicity and maintainability |
| 6 | Interpretability and inference cost |

Leakage-free evaluation is a prerequisite for every candidate.

If two models have very similar F1 scores, I would examine their paired fold results and prefer the simpler, more stable model when the difference is within validation uncertainty.

# 9. Should we use an ensemble?

Yes, I would test a soft-voting ensemble after tuning the individual models.

For example:

\[
P_{\text{ensemble}} =
0.5P_{\text{CatBoost}}+
0.3P_{\text{XGBoost}}+
0.2P_{\text{LightGBM}}
\]

These weights would be starting candidates, with the final weights selected using training-fold predictions.

I would also test an ensemble combining CatBoost and logistic regression because the two algorithms may make different errors.

An ensemble should be retained only if it consistently improves validation F1 enough to justify its additional complexity.

# 10. Final recommended experiment plan

| Experiment | Model | Features | Class weighting | Threshold |
|---|---|---|---|---|
| 1 | Logistic Regression | Baseline | None | 0.5 |
| 2 | Logistic Regression | Engineered | Tuned | Optimized |
| 3 | Random Forest | Engineered | Tuned | Optimized |
| 4 | XGBoost | Engineered | Tuned | Optimized |
| 5 | LightGBM | Engineered | Tuned | Optimized |
| 6 | CatBoost | Original cleaned | Tuned | Optimized |
| 7 | CatBoost | Engineered | Tuned | Optimized |
| 8 | CatBoost | Selected features | Tuned | Optimized |
| 9 | Soft-voting ensemble | Best validated feature sets | Model-specific | Optimized |

## My final recommendation

| Component | Recommended choice |
|---|---|
| Primary model | **CatBoostClassifier** |
| Main competitors | XGBoost and LightGBM |
| Baseline | Logistic Regression |
| Training objective | Binary Logloss |
| Model selection metric | **Binary F1, positive class = 1** |
| Validation | Stratified five-fold CV with inner tuning |
| Test set | 20% untouched holdout |
| Imbalance strategy | Compare unweighted and class-weighted models |
| Hyperparameter search | Optuna or randomized search |
| Classification threshold | Optimized using out-of-fold predictions |
| Feature importance | Permutation importance and SHAP |
| Final selection | Highest reliable validation F1 |

**My starting choice is CatBoost with native categorical features, leakage-free engineered predictors, tuned class weights and an optimized classification threshold.**

No models have been trained in this analysis yet, so the actual winning model, optimal threshold and achievable F1 remain to be determined experimentally.