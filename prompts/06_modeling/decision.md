# Stage 3a: Modeling

## What Claude recommended
HistGradientBoosting with `class_weight="balanced"`, small hyperparameter tuning
(`learning_rate=0.1, max_leaf_nodes=15, max_iter=200`) and an F1-tuned decision threshold, with
logistic regression as the interpretable baseline. It reported CV F1 0.72 and test F1 0.72.

## Where we agreed
Same model family and the same class weighting. Our earlier comparison of 4 models
(`results/tables/exp_models.csv`) also picked HistGradientBoosting.

## How we validated its tuning on our features
Same development set, same locked test set, our feature set (source 1 wins, city dropped):

| Setup | CV F1 (dev) | Test F1 |
|---|---|---|
| Default HistGB (ours) | 0.693 ± 0.014 | 0.699 |
| LLM's tuned parameters | 0.692 ± 0.018 | 0.699 |
| LLM's tuned parameters + F1 threshold | 0.689 ± 0.013 | 0.695 |

## Why its 0.72 does not carry over
Claude's numbers come from its own table, which takes the contract from the Cognos source
(see `02_data_integration/decision.md`). That one choice is worth about +0.03 F1 on our data,
which matches the gap. With our leak-free features, its tuning adds nothing.

## What we changed
Nothing: we kept the default HistGradientBoosting. Threshold tuning is a good idea in general,
but here it did not help and adds a second thing to tune.

## Codex (gpt-6.3-astra)
Recommended CatBoost as the main model, with logistic regression, random forest, XGBoost and
LightGBM as benchmarks, class weights of about 2.77, an F1-tuned threshold chosen on
out-of-fold predictions, and selection by cross-validated F1.

## Comparison
Both LLMs said: gradient-boosted trees, class weighting, tune the threshold on training folds
only, pick by CV F1. CatBoost is not in our environment, so we did not test it; HistGradientBoosting
is the same family. Threshold tuning did not help on our features (table above).
