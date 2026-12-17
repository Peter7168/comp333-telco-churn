Files given: ../llm_inputs/no_code/train_sample_400_with_churn.csv and one test part
(test_part1/2/3_without_churn.csv). The 1,409 test rows were split into 3 chats of about 470
rows each, so each chat could read all of its rows; every chat got the same 400-row training
sample (stratified, 26.5% churn) and the same prompt. The LLM was told not to write or run code
and could only read the files and save its answer.

Prompt (part N):

train_sample_400_with_churn.csv has 400 customers with a churn column (1 = left, 0 = stayed). test_partN_without_churn.csv has 470 other customers without that column. Without writing or running any code, read the data, work out what drives churn, and predict churn for every row in the test file yourself. Save a CSV with exactly two columns, row_id,churn (0 or 1), one row for each of the 470 test rows. Then explain how you made the predictions.
