I read `other_llm_modeling.md` and `other_llm_integration.md`, and the headers of the three GitHub CSVs. I did not open the five XLSX files, because that needs code, and I ran nothing. Anything below about XLSX columns comes from the integration doc. Every number is either recomputed from figures in the files or labelled as an estimate.

---

# Critique of the other LLM's modeling recommendation

## Overall verdict

The plan is mostly sound. It uses binary F1 for churn = 1, keeps an untouched 20% test set, does preprocessing inside the folds, tunes the threshold on out-of-fold predictions and doesn't assume CatBoost will win. The arithmetic checks out: 1,869 / 7,043 = 26.54%, 5,174 / 1,869 = 2.77, 5,634 / 1,409 split, and the F1 values in the example threshold table.

Its problems:
1. It ignores the leakage and integration decisions that matter most for this particular dataset.
2. It describes a validation design it doesn't follow consistently.
3. It has a few concrete technical errors.
4. It tunes so many things at once on about 5,600 rows that the differences it would "find" between models are likely to be noise.

## 1. What's wrong

**1.1 The CatBoost starter code leaves out `cat_features`.** The plan's main reason for choosing CatBoost is "native categorical handling", but the example `CatBoostClassifier(...)` call never passes `cat_features`. With raw string columns it will fail. With label-encoded columns it will treat categories as ordered numbers. Either way the main advantage is lost. Fix: pass `cat_features=[...]` (Contract, Payment Method, Internet Type, Offer, City and so on), or use `Pool` objects.

**1.2 The validation design contradicts itself.**
- Section 4 uses one 5-fold CV for model comparison, feature selection, tuning, threshold optimization and final selection.
- Section 7 then says thresholds should be tuned "within inner folds" and evaluated on "separate outer validation folds". That is nested CV, which section 4 never sets up.
- The summary table says "Stratified five-fold CV with inner tuning".

If the team follows section 4 as written, the "Mean CV F1" they report is the maximum over many configurations scored on the same folds used to choose them, so it's biased upward. They should pick one approach and state it:
- **Simple (enough for a course project):** a single 5-fold CV for all choices. Treat CV F1 as optimistic and use the test set as the only unbiased number.
- **Strict:** nested CV, 5 outer folds × 3–5 inner folds, with tuning, threshold and weights chosen inside the inner loop.

**1.3 Too many knobs for the signal available.** The plan tunes all of these at once:
- 5 model families
- 30–60 Optuna trials each
- 4 class-weight settings
- threshold
- feature selection
- ensemble weights
- (from the integration doc) 4 integration strategies A–D

Rough estimate: each validation fold has about 1,127 rows and about 300 churners, so F1 on one fold has a standard error of roughly ±0.02–0.03. Tuned CatBoost, XGBoost and LightGBM will probably land within about 0.01 of each other. Choosing the "best" of hundreds of configurations will mostly pick up fold noise.

Fixes:
- Use repeated stratified CV (for example 5 folds × 3 repeats) with the same splits for every model.
- Compare models with paired per-fold differences.
- Cut the search space down (see 3.3).

**1.4 Class weighting and threshold tuning are largely redundant.** For a ranking model, moving the decision threshold does most of what class weights do to F1. Searching over weights {1, 1.5, 2, 2.77} *and* the threshold mostly adds selection noise.
- Recommendation: start with unweighted models and a tuned threshold. Add weights only if they improve paired CV F1 by more than the fold noise.
- SMOTE/SMOTENC should be dropped, not left as "optional". With threshold tuning it rarely helps, and SMOTENC on mixed data with high-cardinality fields like City and Zip Code is fragile.

**1.5 The early-stopping split is unspecified.** "Early stopping on an internal validation subset" has to be carved out of the *training* part of each fold. If the team uses the CV validation fold for early stopping (a common shortcut), the fold score leaks.

The plan also tunes `iterations` and uses early stopping at the same time, which is redundant. When the final model is refit on all 5,634 training rows there's no early-stopping set left. They should fix the number of iterations, for example at the mean best iteration across folds, scaled up a little.

**1.6 The threshold may not carry over to the refit model.** The threshold is learned from out-of-fold predictions of the fold models, then applied to a different model refit on more data, possibly with a different iteration count. Its probability scale can shift.

Two safer options:
- (a) Predict on the test set by averaging the 5 fold models. The threshold then matches the models it came from.
- (b) Pick the threshold from a smoothed F1 curve rather than a single `argmax` point. The F1-vs-threshold curve is flat and jagged near its peak, and `find_best_threshold` takes the exact maximum, which overfits noise.

**1.7 The ensemble wording is ambiguous.** It says ensemble weights would be "selected using training-fold predictions". If that means in-sample predictions on the training folds, it's wrong: the weights must come from out-of-fold predictions. Also:
- Blending CatBoost, XGBoost and LightGBM (0.5/0.3/0.2) gives little, because three gradient-boosted tree models trained on the same features make very similar errors.
- The CatBoost + logistic regression blend is the more sensible test.
- The ensemble's threshold has to be re-tuned on the blended out-of-fold probabilities.

**1.8 Smaller errors.**
- The comparison table has a "Test F1" column for every model, but the text says only the final model gets a test score. Remove the column or fill it only for the chosen model.
- "XGBoost requires more preprocessing" is outdated: it supports `enable_categorical=True`.
- Logistic regression with `saga` and L1 needs standardized features and a high `max_iter`. The plan doesn't say how to encode or scale. It needs an explicit `Pipeline(OneHotEncoder + StandardScaler + LR)`.

## 2. What's missing

**2.1 Leakage handling for this specific dataset.** The plan lists "absence of target leakage" as a selection criterion but never says which columns go. The IBM status file contains strong post-outcome or derived fields: Customer Status, Churn Label, Churn Category, Churn Reason, Churn Score, CLTV and Satisfaction Score. The modeling stage should drop them explicitly with a fixed `drop_cols` list, applied before any experiment.

Satisfaction Score in particular is suspected (not verified here) to separate churners almost perfectly at the low and high scores. Two checks:
- Run a crosstab of Satisfaction Score × Churn Value once. If any score level is close to 100% one class, exclude the column for good rather than "until timing is established".
- Use a sanity alarm: if CV F1 goes well above roughly 0.75–0.80, look for leakage before celebrating. For reference, the CSV-only version of this dataset is commonly reported at an F1 around 0.6. The extra XLSX features (referrals, offer, dependents count and others) may add a few points, not 20.

**2.2 A link to the integration experiments.** The integration doc proposes experiments A–D (CSV only / XLSX only / merged with XLSX winning conflicts / both versions of conflicting fields). The modeling plan's experiments 1–9 ignore them.

Suggested order:
1. Choose the integration strategy using two fixed, lightly tuned models (logistic regression and one GBM), all with the same folds.
2. Then do model selection on the chosen feature set.

Also, if strategy D wins, every conflicting field appears twice (`payment_method_csv` and `payment_method_xlsx`, `contract_csv` and `contract_xlsx`, and so on). That causes collinearity in logistic regression and splits SHAP and permutation importance between the two copies. Group the pairs when interpreting importance.

**2.3 High-cardinality and geographic features.** City (about 1,100 values), Zip Code (1,626) and latitude/longitude need a plan:
- Zip Code must be categorical or dropped, never a plain number.
- For XGBoost, LightGBM and logistic regression, high-cardinality categories need target encoding fitted inside each fold, or should be dropped. CatBoost's ordered target statistics handle them, but can still overfit with about 6 customers per city.
- Run a with/without-geography ablation. It's likely to add noise rather than signal.

**2.4 Known redundant features.** Total Charges ≈ tenure × Monthly Charge, and Total Revenue is built from Total Charges, long-distance charges, extra data charges and refunds. That's harmless for trees but hurts logistic regression and muddles interpretation. Decide which to keep for the logistic-regression pipeline.

**2.5 A trivial F1 baseline.** The plan only gives the all-"stay" classifier (F1 = 0). The meaningful floor for F1 is **predict everyone churns**: precision 0.2654, recall 1, F1 = 2(0.2654)/(1.2654) ≈ **0.42**. Every model has to clear 0.42, and logistic regression has to clear it comfortably. This belongs in the results table.

**2.6 Uncertainty on the test score.** The test set has about 374 churners, so a single test F1 has a 95% confidence interval of roughly ±0.04 (estimate). Report a bootstrap CI on the test F1, and don't claim one model is better because of a test difference of 0.01–0.02.

**2.7 Threshold-free secondary metrics.** Report PR-AUC (and log loss) alongside tuned F1. They compare models without threshold noise and help separate "this model ranks better" from "this threshold happened to land well". F1 stays the selection metric.

**2.8 Seed variance.** Boosted-tree results move with the random seed. Average 3–5 seeds, or at least check that the ranking of models stays the same across seeds.

**2.9 Error analysis.** Add a short step that breaks the final model's precision and recall down by contract type, tenure band, internet type, and Stayed versus Joined customers. "Joined" customers are new this quarter and are all labelled 0. Check whether the model confuses short-tenure churners with recent joiners. This is cheap and makes a good report section.

**2.10 Final refit.** After the test evaluation, say whether the model is refit on all 7,043 rows for "deployment" (usual practice) and that the test number stays the reported figure.

## 3. What I would change

**3.1 Primary model.** I'd keep CatBoost as a reasonable first pick, but call it a **hypothesis, not a recommendation**. Logistic regression with good encoding is likely to land within a couple of F1 points on this data. If the gap is within fold noise, the simpler, interpretable model should win (the plan's own rule 5).

**3.2 Validation.** 80/20 stratified holdout, then repeated stratified 5-fold CV (×3) on the 80%, with the same splits for every experiment. Everything is fitted inside the folds: encoders, target encoding, scaling, early-stopping split and threshold. Be honest in the write-up that CV F1 after selection is slightly optimistic.

**3.3 Lean experiment plan.**

| # | Step | Purpose |
|---|---|---|
| 0 | Fix `drop_cols` (status and leakage fields); check Satisfaction Score once | Remove leakage |
| 1 | Baselines: all-churn (F1 ≈ 0.42), logistic regression on CSV features with tuned threshold | Floor |
| 2 | Integration A–D with logistic regression and a default CatBoost | Choose feature set |
| 3 | On the chosen set: logistic regression, Random Forest, XGBoost, LightGBM, CatBoost; 30 Optuna trials each, unweighted, tuned threshold | Model comparison |
| 4 | Best 1–2 models: class weights vs none, geography in vs out | Ablations |
| 5 | Logistic regression + best GBM blend on OOF probabilities, re-tuned threshold | Ensemble check |
| 6 | Single evaluation on the test set with bootstrap CI, SHAP on grouped features, error analysis by segment | Final report |

**3.4 Selection rule.** Highest mean paired CV F1. If the gap to a simpler model is smaller than about one fold standard deviation, take the simpler model.

**3.5 Report.** For every row of the comparison table: mean ± SD of CV F1, PR-AUC, precision, recall and threshold. Test F1 with its CI only for the final model.

---

**In short:** the other LLM's plan is a solid generic template, but it isn't fitted to this dataset. It doesn't name the leakage columns, doesn't connect to the integration experiments, and doesn't deal with City and Zip Code. It also has a CatBoost code bug (`cat_features` missing), an inconsistent CV/nested-CV description, and early stopping and threshold transfer left unspecified. And it tunes far more than 5,600 rows can reliably separate. Fix those, add the 0.42 all-churn baseline and confidence intervals, and cut the experiment grid down.
