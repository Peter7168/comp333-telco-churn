# Stage 3b: Testing and verification

## What Claude recommended
Use the test set once, report a bootstrap confidence interval, compare CV with test, compare
against trivial and shuffled-label models, check the train/test gap, check for shared IDs and
leaky columns, and report the limits (one snapshot, synthetic edits in Cognos).

## What we ran on our final model (same locked test set)

| Check | Result |
|---|---|
| Test F1, used once | 0.699 |
| Bootstrap 95% CI (1,000 resamples) | [0.663, 0.734] |
| CV F1 on the development set | 0.694 ± 0.013, agrees with test |
| Model trained on shuffled labels | 0.323, so the model learns real signal |
| Always predict "churn" | 0.419 |
| Train F1 vs test F1 | 0.888 vs 0.699 (boosting fits the training rows closely; CV matches test, so we report test) |
| Customers in both dev and test | 0 |
| Leaky columns reaching the model | none (asserted in the notebook) |
| LLM test rows = our test rows | yes (asserted in the notebook) |

## What we changed
We added the bootstrap interval and the shuffled-label check to our verification and report
F1 as 0.699 (95% CI 0.66–0.73). The interval is about ±0.035, which is why we read the
improvement-table deltas (all below 0.02) as noise.

## Where we disagree
Claude's "F1 0.72 is trustworthy" is about its own pipeline, which includes the Cognos contract
(see `02_data_integration/decision.md`). Its last limit, "Cognos has label-related edits, so
real-world F1 may be lower", is exactly why we did not use that column.

## Codex (gpt-6.3-astra)
Same checklist as Claude (single use of the test set, bootstrap intervals, comparison with
baselines, leakage checks), plus an ablation without the conflicting source columns "to detect
integration artifacts". That ablation is exactly the check behind our integration decision.
