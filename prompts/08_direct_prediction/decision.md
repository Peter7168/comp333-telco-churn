# Pipeline vs. direct LLM prediction

## What we asked
The LLM got `train_with_churn.csv` (5,634 customers with churn) and `test_without_churn.csv`
(our locked 1,409 test customers, churn removed, IDs replaced by `row_id`) and was asked to
predict churn for every test row.

## Claude Opus 5.5
It did not guess row by row: it wrote and ran Python (`claude/code_used.py`), an average of
logistic regression, random forest and gradient boosting, with a 0.5 cutoff.

| Predictor (same 1,409 test rows, binary F1) | Test F1 |
|---|---|
| Baseline model | 0.699 |
| **Our final pipeline** | **0.699** |
| Direct LLM: Claude | 0.666 |

## Why ours is higher
- Claude used a 0.5 cutoff tuned for accuracy and no class weighting, so it only flagged
  323 customers and missed 142 of the 374 churners (recall 62%). Our model uses
  `class_weight="balanced"`, which trades a few false alarms for many more churners caught,
  and F1 rewards that. Claude itself noted a lower cutoff would give about 0.70.
- Otherwise its choices were close to ours (fill "None", drop city), which is why the gap is
  small: given the data, the LLM built a small pipeline rather than predicting by reading.

Scores: `results/tables/llm_vs_pipeline.csv` (`python -m src.score_llm ...`).
