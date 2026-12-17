# Pipeline vs. direct LLM prediction

## What we asked
The LLM got `train_with_churn.csv` (5,634 customers with churn) and `test_without_churn.csv`
(our locked 1,409 test customers, churn removed, IDs replaced by `row_id`) and was asked to
predict churn for every test row.

## What the LLMs did
Both wrote and ran code instead of guessing row by row.

**Claude Opus 5.5:** it wrote and ran Python (`claude/code_used.py`), an average of
logistic regression, random forest and gradient boosting, with a 0.5 cutoff.

| Predictor (same 1,409 test rows, binary F1) | Test F1 |
|---|---|
| Baseline model | 0.699 |
| **Our final pipeline** | **0.699** |
| Direct LLM: Claude Opus 5.5 | 0.666 |
| Direct LLM: Codex gpt-6.3-astra | 0.685 |

**Codex (gpt-6.3-astra):** compared 4 models with 5-fold CV and picked HistGradientBoosting
on 31 features, with a 0.43 threshold tuned for F1. It caught 257 of 374 churners.

## Why ours is higher
- Claude used a 0.5 cutoff tuned for accuracy and no class weighting, so it only flagged
  323 customers and missed 142 of the 374 churners (recall 62%). Our model uses
  `class_weight="balanced"`, which trades a few false alarms for many more churners caught,
  and F1 rewards that. Claude itself noted a lower cutoff would give about 0.70.
- Otherwise its choices were close to ours (fill "None", drop city), which is why the gap is
  small: given the data, the LLM built a small pipeline rather than predicting by reading.

Scores: `results/tables/llm_vs_pipeline.csv` (`python -m src.score_llm ...`).

- Codex scored higher than Claude because it tuned the threshold for F1 (0.43) instead of
  using 0.5. It still trails our pipeline by 0.014, inside the bootstrap interval
  (0.66–0.73): with code, an LLM gets close to a basic trained model, but not past it.
