Files given: train_with_churn.csv and test_without_churn.csv (in ../llm_inputs/)

train_with_churn.csv has customers with a churn column (1 = left, 0 = stayed). test_without_churn.csv has other customers without that column. Analyze the data and predict churn for every row in the test file. Give me a CSV with exactly two columns: row_id, churn (0 or 1), with one row for each of the 1,409 test rows. Then explain how you made the predictions.
