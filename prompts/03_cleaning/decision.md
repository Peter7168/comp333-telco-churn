# Stage 2a: Cleaning

## What Claude recommended
- Blank `offer` and `internet_type` mean "none": fill with the category "None".
- Keep structural zeros (GB download, long distance) as 0.
- **Do not delete or cap outliers**: they are real customers, and trees are not affected.
- The IQR rule flags every non-zero value in zero-inflated columns (refunds, extra data
  charges), so it should not be used there.

## Where we agreed
Same fill for the structural blanks. Our code already skips IQR on columns where Q1 = Q3
(`usable_iqr_columns` in `src/clean.py`), so the zero-inflated warning was already handled.

## Where we differ: outliers
We cap outliers at the IQR fences learned on the training rows; Claude says keep them.

| Outliers | CV F1 (dev) | Test F1 |
|---|---|---|
| Capped (ours) | 0.699 ± 0.020 | 0.680 |
| Kept (LLM) | 0.692 ± 0.015 | 0.688 |

The two point in opposite directions and both gaps are smaller than the fold-to-fold spread,
so the choice does not matter for this model. We kept capping, decided on the development set
(CV), never on the test set. Claude was right that the tree model barely reacts to outliers.

## Effect in the improvement table
Cleaning: CV F1 0.691 → 0.699 (+0.008), test F1 0.699 → 0.680 (−0.019). Within noise.

## Codex (gpt-6.3-astra)
Same advice as Claude: fill `offer` with an explicit "no offer" category, set `internet_type`
from `internet_service`, take the complete numeric total charges, **keep outliers** (no capping,
no deletion), and don't run IQR on zero-inflated columns. It also flagged the satisfaction
score as a leakage risk rather than an outlier problem.

## Comparison
Both LLMs said to keep outliers. Our measurement (table above) shows the choice makes no
real difference for the tree model, so we kept capping, chosen on CV as for every other step.
