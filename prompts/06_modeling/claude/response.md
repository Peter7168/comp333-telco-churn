# Question 5: Modeling and model selection

**My choice:** a **gradient-boosted tree model** (scikit-learn `HistGradientBoostingClassifier`) with `class_weight='balanced'` and a decision threshold tuned for F1. Train **logistic regression** alongside it as the interpretable baseline.

I compared the models in `_scratch/model.py`:
- an 80/20 stratified split, with the **test set locked away**;
- every choice made with 5-fold stratified CV on the 80% training part only;
- preprocessing from Q3 and features from Q4 (no leakage columns, plus the 5 engineered features), all inside a `Pipeline`.

---

## 1. Model comparison (5-fold CV on train, F1 for churn = 1)

| Model | F1 (± sd) | Precision | Recall | ROC-AUC | Fit time |
|---|---|---|---|---|---|
| **HistGradientBoosting** | **0.719 ± 0.008** | 0.655 | 0.798 | **0.910** | 9 s |
| Random Forest (500 trees) | 0.703 ± 0.004 | 0.644 | 0.775 | 0.900 | 12 s |
| SVM (RBF) | 0.701 ± 0.006 | 0.603 | 0.837 | 0.898 | 4 s |
| Logistic Regression | 0.690 ± 0.004 | 0.584 | 0.844 | 0.901 | 0.5 s |
| Decision Tree (depth 6) | 0.673 ± 0.011 | 0.565 | 0.832 | 0.873 | 0.4 s |
| KNN (k = 25) | 0.650 ± 0.013 | 0.682 | 0.621 | 0.871 | 0.5 s |
| *Baseline: always predict churn* | *0.419* | 0.265 | 1.000 | 0.500 | n/a |

**After tuning:**
- A small grid search on HistGB (learning rate, leaf count, iterations, L2) gave **CV F1 0.723** with `learning_rate=0.1, max_leaf_nodes=15, max_iter=200`.
- Tuning the decision threshold for F1 (inner 5-fold CV, `TunedThresholdClassifierCV`) gave:
  - LogReg 0.690 → 0.700
  - RF 0.703 → 0.703
  - HistGB 0.719 → 0.720

**Final check on the untouched 20% test set (run once at the end):**

| Model | Test F1 | Precision | Recall | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|
| **HistGB (tuned + threshold)** | **0.721** | 0.707 | 0.735 | **0.914** | **0.798** | 0.57 |
| LogReg + threshold | 0.719 | 0.657 | 0.794 | 0.909 | 0.780 | 0.61 |
| RF + threshold | 0.706 | 0.632 | 0.799 | 0.901 | 0.760 | 0.48 |

---

## 2. Which model and why

**Main model: HistGradientBoosting.**
- It has the best CV F1 (about 0.72) and the best ROC-AUC and PR-AUC. It also scored best on the test set.
- It learns interactions like Month-to-Month × Fiber by itself, and non-linear effects like the tenure curve.
- It needs no scaling, handles skewed features natively, and is fast.

**Baseline / explainable model: Logistic Regression.**
- It is only about 0.02 behind in CV, and essentially tied on the test set (0.719 vs 0.721).
- Its coefficients are easy to explain in the report (e.g. contract type, referrals, fiber).
- Keep it as the reference that the more complex model must beat.

**Honest conclusion:** HistGB is consistently but only **slightly** better. The F1 differences between the top four models are about 0.02. That is close to their fold-to-fold variation (about 0.005–0.015 standard deviation). If your course values interpretability, choosing LogReg is defensible. Say this explicitly in the report.

**Not recommended:**
- **KNN** is weakest: distance doesn't work well with 45 mixed one-hot features.
- **A single decision tree** is unstable (highest variance).
- **SVM** is fine but slower to scale and has no easy probabilities or explanations.

---

## 3. How to choose between models (the process)

1. **Split once:** stratified 80/20 on `Churn Value`, fixed `random_state`. Don't touch the test set until the end.
2. **Put all preprocessing inside a `Pipeline`** (encoding, log, scaling, any feature selection). Every CV fold then refits it, and there is no leakage.
3. **Compare candidates with stratified 5-fold CV on the training set**, scored with `scoring='f1'` (positive class = 1). Report mean ± standard deviation, and compare against the always-churn baseline (0.419).
4. **Handle the imbalance (26.5% churn)** with `class_weight='balanced'`. This is simpler than SMOTE and gave strong recall. If you try SMOTE, it must run inside the CV folds (imblearn pipeline), never before the split.
5. **Tune the hyperparameters** of the 2–3 best models with `GridSearchCV` or `RandomizedSearchCV` on the same folds, optimising F1.
6. **Tune the decision threshold.** F1 depends on the cut-off, and 0.5 is rarely optimal. Choose it with inner CV on the training data only (my tuned thresholds were 0.48–0.61), never on the test set.
7. **Choose the winner by:** (a) highest mean CV F1; (b) if the gap is within about 1 standard deviation, prefer the simpler or more interpretable model; (c) use ROC-AUC and PR-AUC as tie-breakers, since they measure ranking quality regardless of threshold.
8. **Evaluate once on the test set** and report F1, precision, recall, the confusion matrix and PR-AUC. Don't go back and re-tune after seeing the test score. If you do, the test score no longer counts as an honest estimate.
9. **Sanity checks:**
   - Is the CV F1 close to the test F1? Here 0.72 vs 0.72, so there's no overfitting to the folds.
   - Permutation importance should show sensible drivers (Contract, Referrals, Tenure). If any single feature gives near-perfect F1, look for leakage again (Q4).

---

## 4. Final setup

```python
final = TunedThresholdClassifierCV(
    Pipeline([('pre', pre_trees),   # one-hot/ordinal, no scaling needed
              ('clf', HistGradientBoostingClassifier(
                   learning_rate=0.1, max_leaf_nodes=15, max_iter=200,
                   class_weight='balanced', random_state=0))]),
    scoring='f1', cv=5)
final.fit(X_train, y_train)          # threshold ends up about 0.57
```

**Expected performance:** F1 (churn = 1) ≈ 0.72, precision ≈ 0.70, recall ≈ 0.74, ROC-AUC ≈ 0.91. Report LogReg at about 0.70–0.72 as the interpretable baseline.

All results here are without the leakage columns. With them, F1 would be 0.87–1.00, which is not a valid result.
