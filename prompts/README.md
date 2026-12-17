# Prompt log

Every prompt we gave an LLM and its full response, organized by stage and by LLM.
Responses are copied word for word. What we checked and decided is in each stage's
`decision.md`, written by the team.

| LLM | Version | Folder |
|---|---|---|
| Claude | Claude Opus 5.5 | `<stage>/claude/` |
| OpenAI Codex | Codex CLI, gpt-6.3-astra | `<stage>/codex/` |

## How the prompts were run

- **Same prompts for both LLMs**, so the answers can be compared one to one.
- **No access to our code.** Each LLM only saw the raw data files, never our repository, so
  its advice is its own and not a copy of our pipeline.
- **Three separate chats per LLM:**
  1. Dataset-awareness check (`00_dataset_awareness`): no files, answer from memory only.
  2. Pipeline stages (`01` to `07`): one chat with the 8 raw files, questions asked in order.
  3. Direct prediction (`08_direct_prediction`): only the two files in `llm_inputs/`.
- **Direct-prediction files** (`08_direct_prediction/llm_inputs/`): the training rows with
  `churn`, and our locked test rows without it. Customer IDs are replaced by `row_id` so the LLM
  cannot look customers up from memory. The answers are kept in
  `results/tables/llm_test_answers.csv` and were never given to an LLM.
- Scripts Claude wrote while answering are in `claude_chat_scripts/` and `08_direct_prediction/claude/code_used.py`.
- How the Codex side was run: `codex_run_info.md`. The data-discovery question was asked to Claude only.

## Stages

| Folder | Stage |
|---|---|
| `00_dataset_awareness/` | Does the LLM already know the dataset? |
| `01_data_discovery/` | Profile the files, data-quality problems |
| `02_data_integration/` | Join keys, column mapping, conflicts between sources |
| `03_cleaning/` | Missing values and outliers |
| `04_transformation/` | Encoding, scaling, normalization |
| `05_feature_selection/` | Keep, drop, create features; leakage |
| `06_modeling/` | Which model and how to choose |
| `07_testing/` | How to test and verify the final model |
| `08_direct_prediction/` | The LLM predicts churn directly on our test set |
| `09_cross_critique/` | One LLM critiques the other's answer |

Score an LLM's direct predictions: `python -m src.score_llm prompts/08_direct_prediction/<llm>/predictions.csv <llm>`
