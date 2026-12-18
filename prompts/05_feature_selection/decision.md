# Feature selection: what we decided

Both LLMs found the same leaky columns we already exclude (churn reason, churn score,
satisfaction score and so on). Codex wasn't sure about satisfaction score and CLTV. Claude tested
satisfaction score alone and it gives F1 0.87, so it's clearly a leak and we drop it.

Both said to drop the city column. We tested it before taking the advice: same F1 (0.694 in
cross-validation, 0.699 on test) with 65 columns instead of 1,155, and the score varies less
between folds. So we dropped it.

Claude also suggested some new features. We already had similar ones and they didn't improve
F1, so we left them out to keep the model simple.
