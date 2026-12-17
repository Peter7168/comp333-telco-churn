# Dataset-awareness check

## What we asked
1. Describe the IBM Telco Customer Churn dataset from memory (no files).
2. Complete three real rows of the dataset, given only the first six columns.

## Claude Opus 5.5
- **It knows the dataset well at the summary level.** Everything it said matches our files:
  7,043 rows, 21 columns, target `Churn`, 1,869 churners (26.5%), `TotalCharges` stored as text
  with 11 blanks for tenure-0 customers, the Kaggle uploader, and that IBM released a longer
  Cognos version with location, churn score, CLTV and churn reason.
- **It did not know individual rows.** It refused to complete them and said any values would be
  made up. Its general hint (long-tenure customers usually stay) matches the true labels
  (all three are `Churn = No`), but its other hint (long tenure usually means a 1- or 2-year
  contract) is wrong for 2985-JUUBZ, who is month-to-month.

## What this means for us
- Some of the LLM's advice may come from having seen this dataset before, not from analyzing
  our files. Example: in the discovery stage it listed the 11 blank `TotalCharges` exactly.
  We therefore checked every number it gave us against our own tables.
- To stop the direct prediction from being a memory test, we replaced customer IDs with
  `row_id` in the files we gave it (`08_direct_prediction/llm_inputs/`).

## Codex (gpt-6.3-astra)
- **Same result as Claude.** From memory it gave 7,043 rows, 21 columns, 26.54% churn
  (1,869 / 5,174), the 11 blank `TotalCharges`, the original file name and the Kaggle and IBM
  GitHub links. All correct.
- It also refused to complete the three rows and offered code to look them up instead.

## Comparison
Both LLMs know this dataset at the summary level and neither can recite its rows. The
anonymized `row_id` in the prediction files applies to both.
