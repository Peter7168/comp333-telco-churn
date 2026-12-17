# Question 6: Testing and verifying the final model

I ran a few quick checks on the final model (HistGB with the tuned settings, threshold 0.57). The script is `_scratch/verify.py` and took about a minute.

**Short answer:** trust the F1 only if it holds up across a set of checks: a test set used only once, a confidence interval, repeated splits, a shuffled-label test, subgroup scores and leakage checks. Our model passes all of them, so **F1 ≈ 0.72 (95% CI about 0.69–0.76)** is a trustworthy number.

---

## 1. Checks and results

| # | Check | Why | Our result |
|---|---|---|---|
| 1 | **Hold-out test set, used once** (stratified 20%, never used for tuning) | An unbiased final estimate | **F1 = 0.724**; precision 0.71, recall 0.74 |
| 2 | **Confusion matrix** | Shows what F1 hides: how many churners are missed and how many false alarms there are | TN 919, FP 116, **FN 96**, TP 278 (catches 278 of 374 churners) |
| 3 | **Bootstrap 95% CI** on the test predictions (1,000 resamples) | One F1 number on 1,409 rows has sampling noise | **[0.689, 0.756]** |
| 4 | **CV vs test agreement** | If the test score is far from the CV score, something was overfitted or leaked | CV 0.72 vs test 0.72, consistent |
| 5 | **Repeated random splits** (5 seeds) | Checks that the result isn't a lucky split | 0.698–0.741, **mean 0.719 ± 0.019** |
| 6 | **Baselines** | The model must clearly beat trivial models | Always-churn 0.419; **shuffled-label model 0.335**, so the model is learning real signal |
| 7 | **Train vs test gap** | Measures overfitting | Train 0.90 vs test 0.72. Typical for boosting. Since CV matches test, the test number is the one to report. Could be reduced with stronger regularisation. |
| 8 | **Subgroup F1** | Finds where the model is weak, and checks fairness | Month-to-Month 0.76 vs One Year 0.43; Fiber 0.77, DSL 0.61, no-internet 0.36; Female 0.75 vs Male 0.69 |
| 9 | **Leakage checks** | A suspiciously high F1 often means leakage | 0 customer IDs shared between train and test; leakage columns removed (Q4); no single feature gives near-perfect F1 |

---

## 2. Rules so the F1 stays trustworthy

1. **Split before anything that learns from data.** Every fitted step (scaler, encoder, log, feature selection, SMOTE, threshold) is either inside the `Pipeline` or chosen on the training data only.
2. **Use the test set once.** If you change the model after seeing the test score, that score becomes a validation score. You would then need a new hold-out, or to report CV only.
3. **Report a range, not a single number.** Say "F1 = 0.72 (95% CI 0.69–0.76; CV 0.72 ± 0.01)." It's also fair to say that differences under about 0.02 between models are within noise.
4. **Report precision, recall, PR-AUC and the confusion matrix alongside F1.** The positive class is only 26.5%, so accuracy alone would be misleading. An "always no churn" model has 73.5% accuracy and F1 = 0.
5. **Fix and record random seeds** (split, CV, model), and save the pipeline (`joblib`) so the result can be reproduced exactly.
6. **Run unit-style sanity tests on the pipeline:**
   - the input has no leakage columns (`assert` on column names);
   - there are no NaN after preprocessing;
   - the prediction count equals the row count;
   - unseen categories don't crash the pipeline (`handle_unknown='ignore'`).

---

## 3. Limits to state in the report

- **There is only one snapshot** (Q3, California). A true out-of-time test isn't possible, so the F1 measures performance on similar customers, not on future quarters.
- **The model is weak for some groups:** One-Year-contract and no-internet customers (F1 0.36–0.43). Few of them churn, so predictions there are less reliable.
- **The Cognos data has synthetic, label-related edits** (Q1), so real-world F1 may be lower than 0.72.

**Bottom line:** test F1 = 0.72 with a 95% CI of about 0.69–0.76. It agrees with CV, is stable across splits, and is far above the always-churn (0.42) and shuffled-label (0.34) baselines. Report it in that form.
