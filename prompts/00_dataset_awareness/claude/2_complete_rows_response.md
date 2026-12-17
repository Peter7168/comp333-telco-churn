I can't fill in these rows accurately. I don't have the individual records of this dataset memorized, so anything I wrote for these three customer IDs would be made up. That includes their services, contract, payment method, charges and Churn value. It would look like real data but wouldn't match the actual file, so please don't record made-up values as the dataset's contents.

Here's what I can say from general knowledge, and it isn't a real answer for these rows:

- **Tenure and churn:** All three customers have fairly long tenure (40–52 months). In this dataset, long-tenure customers churn much less often than average. Most customers who churn have short tenure and month-to-month contracts.
- **What else to expect:** Customers with tenure like this often have one-year or two-year contracts. `TotalCharges` should be roughly `MonthlyCharges` × `tenure`, though not exactly.

To get the true values, look up the three `customerID`s in `WA_Fn-UseC_-Telco-Customer-Churn.csv`. For example, in pandas: `df[df.customerID.isin([...])]`.
