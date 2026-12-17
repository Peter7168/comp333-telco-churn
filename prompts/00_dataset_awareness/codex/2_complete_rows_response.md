I recognize the dataset, but I can't reliably reconstruct these three specific records from memory. I don't have access to the source CSV in this session, so I can't verify their exact values, including `Churn`.

You can extract all 21 columns exactly using Python:

```python
import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

ids = ["7639-LIAYI", "2985-JUUBZ", "5542-NKVRU"]

rows = df.set_index("customerID").loc[ids].reset_index()
print(rows.to_csv(index=False))
```

This returns the complete original records in your requested order, including all 15 missing columns.