# Direct prediction: what we found

We gave each LLM the training rows with churn and our 1,409 test rows without it, and asked it
to predict.

| Predictor (same 1,409 test customers) | Test F1 |
|---|---|
| Our pipeline | 0.699 |
| Codex | 0.685 |
| Claude | 0.666 |

Neither one guessed row by row. Both wrote code and trained their own small model.

Claude lost mostly because it used a 0.5 cutoff, which is good for accuracy but bad for F1 here.
It missed 142 of the 374 churners. Codex tuned its cutoff to 0.43 and did better. Our model
weights the churners more and catches 290 of them, which is why it comes out on top.

The gap between us and Codex is small and inside our confidence interval. Given the data, an
LLM can get close to a basic trained model, but it didn't beat ours.
