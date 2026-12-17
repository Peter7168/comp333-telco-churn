# COMP 333 Codex run details

**Model** OpenAI Codex CLI, gpt-6.3-astra  
**Run date** 2026-12-17 (Toronto)  
**Input data commit** 8ab97c09b7683d5bd6c1d53f42d61ef37b73da21

## Protocol

- Task 0 used one fresh conversation with no attached files and no tool calls.
- Tasks 1–6 used the same fresh conversation in sequence with only Peter's three source CSVs and five Excel files. Codex could profile, sample, compare, and join the staged files through a bounded data tool.
- Task 7 used a third fresh conversation with only Peter's labeled training CSV and unlabeled test CSV. The same data tool let Codex inspect these inputs, compare classifiers on the training set, and write predictions. It could not read other project files, answer labels, or the web. This means the matched run used supervised code-backed prediction and is separate from the earlier reasoning-only pilot.
- Each prompt matches the supplied wording. The response files preserve the assistant messages word for word in display order. Task 0 includes separate A and B files as well as the combined transcript. The model was gpt-6.3-astra throughout.
- Task 8 is pending Claude's answers.

## Awareness verification

The flat IBM CSV in the project has 7,043 rows, 21 columns, Churn as the target, and a 26.54% churn rate. The known rows were checked against the responses after the no-file session ended.

- 7639-LIAYI: the response provided no complete CSV row to score.
- 2985-JUUBZ: the response provided no complete CSV row to score.
- 5542-NKVRU: the response provided no complete CSV row to score.

## Direct prediction verification

Codex ran code through the data tool. Recorded calls: compare_files (1), evaluate_classifiers (4), list_inputs (1), profile_file (2), write_predictions (1). The answer key was used only by the separate evaluator after the prediction file was finalized. The download link inside the verbatim reply is from its original environment. Use the predictions.csv included beside that reply.

The CSV has exactly the columns row_id and churn. The file covers all 1,409 holdout IDs exactly once with binary predictions.

| Method | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained histogram gradient boosting | 0.6948 | 288 | 167 | 86 | 868 |
| Codex, matched Task 7 | 0.6853 | 257 | 119 | 117 | 916 |
| Same-cohort source 1 logistic baseline with zero fill | 0.6183 | 298 | 292 | 76 | 743 |

Codex minus trained-model F1 was -0.0095. Codex precision was 0.6835 and recall was 0.6872. The same-cohort baseline fills the three held-out rows with missing total charges so it can score every customer.
