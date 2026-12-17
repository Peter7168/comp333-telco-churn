# Stage 2c: Feature selection

## What Claude recommended
- Drop 7 leaky columns (churn label, customer status, churn category and reason, satisfaction
  score, churn score, CLTV) and redundant ones (total revenue, under 30, ...).
- **Drop the high-cardinality `city` and `zip_code`**: location is covered by latitude,
  longitude and population.
- Some engineered features help linear models, but all differences are within ±0.005.

## How we validated it
- Leakage list: same 6 columns we already exclude (`LEAKY_COLUMNS` in `src/config.py`), plus
  the label copy. The notebook asserts none of them reaches the model.
- Dropping `city`, same model and split:

| Features | Model columns | CV F1 (dev) | Test F1 |
|---|---|---|---|
| With city | 1,155 | 0.694 ± 0.017 | 0.694 |
| Without city (LLM) | 65 | 0.694 ± 0.013 | 0.699 |

Same score with 94% fewer columns and a smaller spread between folds.
- Engineered features: adding our 10 engineered features did not help the tree model
  (CV F1 0.693), which matches Claude's "within noise".

## What we changed
We adopted the LLM's advice and dropped `city` (zip code was already left out). We did not add
the engineered features to the final pipeline.

## Effect in the improvement table
Feature selection: CV F1 0.691 → 0.694 (+0.003), test F1 0.699 → 0.699 (+0.000).
