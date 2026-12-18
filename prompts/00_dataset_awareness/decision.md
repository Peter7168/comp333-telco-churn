# Dataset awareness: what we decided

Both Claude and Codex knew the dataset from memory. They got the row count, the 26.5% churn rate
and even the 11 blank TotalCharges right without seeing any file. Neither could fill in the 3
real rows, they both refused instead of making something up.

So they know the dataset in general but didn't memorize it. Still, it means some of their advice
might come from having seen this dataset before and not from looking at our files. Because of
that we checked every number they gave us against our own tables, and we replaced the customer
IDs with row numbers before asking them to predict churn.
