# Stage 2b: Transformation

## What Claude recommended
One-hot for categories (0/1 for yes/no), ordinal for contract, `log1p` + StandardScaler on
skewed columns, scaling only for linear and distance-based models: "trees need no scaling".
No MinMax by default, no row-wise normalization.

## How we validated it
- Our earlier experiments (`results/tables/exp_scalers.csv`, `exp_normalizers.csv`,
  `exp_encoders.csv`) compared 6 scalers, 3 normalizers and 5 encoders.
- **Linear model:** transformation raises logistic regression from CV F1 0.632 to 0.682, and
  KNN from 0.51 to 0.61. Claude was right that scaling matters for these.
- **Tree model (our final model):** CV F1 0.699 → 0.694, test 0.680 → 0.694. No real change,
  as Claude predicted.

## What we changed
We kept Yeo-Johnson instead of `log1p` (same purpose, also works on negative values; log scored 0.680 and Yeo-Johnson
0.679 in `exp_normalizers.csv`). We kept one-hot for contract instead of the
ordinal code (tree model, no difference). One-hot on `city` created 1,090 columns, which led
to the feature-selection step.

## Codex (gpt-6.3-astra)
Same core plan as Claude: 0/1 for yes/no columns, one-hot for nominal columns, `log1p` +
StandardScaler for skewed columns in linear models, no scaling for tree models, no row-wise
normalization. Differences: it proposed RobustScaler as an option for skewed columns, one-hot
(not ordinal) for contract, and CatBoost with native categories as the main model.

## Comparison
Two LLMs agreeing does not make it right, so we checked: our scaler and encoder experiments
(`results/tables/exp_scalers.csv`, `exp_encoders.csv`) show the same thing both said. Scaling
matters for logistic regression and KNN, not for the tree model.
