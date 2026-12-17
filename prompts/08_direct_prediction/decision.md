# Pipeline vs. direct LLM prediction

We ran the direct prediction two ways, because an LLM given a dataset can either build a
model or predict by itself:

1. **With code** (`claude/`): the training rows with churn (5,634) and the test rows without
   it. The LLM was free to write and run code.
2. **No code** (`claude_no_code/`): the LLM was told not to write or run code. It read a
   400-row training sample and predicted each test row by hand. The 1,409 test rows were split
   into 3 chats of about 470 rows so each chat could read all of its rows.

Test rows: our locked 1,409 customers, churn removed, IDs replaced by `row_id`.

| Predictor (same 1,409 test rows) | Test F1 | Churners caught | False alarms |
|---|---|---|---|
| **Our final pipeline** | **0.699** | 290 / 374 | 166 |
| Claude Opus 5.5, with code | 0.666 | 232 / 374 | 91 |
| Claude Opus 5.5, no code | 0.616 | 235 / 374 | 154 |
| Baseline model | 0.699 | | |

## What we observe
- **With code, the LLM builds a small pipeline of its own** (average of logistic regression,
  random forest and gradient boosting, `claude/code_used.py`). Its choices were close to ours
  (fill "None", drop city), so the gap is small. It loses mainly because it used a 0.5 cutoff
  with no class weighting: it optimised accuracy and missed 142 of 374 churners. Its own answer
  says a lower cutoff would give about 0.70.
- **Without code, the LLM writes hand rules**: contract, internet type, tenure, electronic
  check, referrals, dependents. These are the right drivers (they match our permutation
  importance), but hand rules can't weigh 40 columns at once, and it learned from only 400 rows.
  The three chats also wrote three different rules for the same task.
- **Neither beats the trained pipeline.** The LLM finds the right signals, but a model fitted
  on all training rows with a weighted loss turns them into better predictions.

Scores: `results/tables/llm_vs_pipeline.csv` (`python -m src.score_llm ...`).
