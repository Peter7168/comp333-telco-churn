Yes, I know it. All of this is from memory, with no tools used, so check it against your own copy of the file.

**IBM Telco Customer Churn dataset**

- **Rows:** 7,043. Each row is one customer.
- **Columns:** 21 in the common Kaggle version, `WA_Fn-UseC_-Telco-Customer-Churn.csv`. That's 19 features, a customer ID and the target.
  - **ID:** `customerID`
  - **Demographics:** `gender`, `SeniorCitizen` (stored as 0/1), `Partner`, `Dependents`
  - **Account info:** `tenure` (months), `Contract` (month-to-month, one year or two year), `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
  - **Services:** `PhoneService`, `MultipleLines`, `InternetService` (DSL, fiber optic or none), `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Target column:** `Churn`, with values Yes or No. It says whether the customer left in the last month.
- **Churn rate:** about 26.5%. That's 1,869 "Yes" and 5,174 "No". The classes are imbalanced, about 73/27.
- **Data quirks:**
  - `TotalCharges` is read in as text. It has 11 blank values, all for customers with `tenure` = 0, so you need to convert the column to a number and deal with those blanks.
  - Many service columns use "No internet service" or "No phone service" as an extra category.
- **Where it comes from:**
  - IBM made it as a sample dataset for its analytics tools, first IBM Watson Analytics and later IBM Cognos Analytics.
  - It is fictional. It describes a made-up telecom company serving customers in California in one quarter (Q3).
  - It became well known after being posted on Kaggle as "Telco Customer Churn" (uploader "blastchar").
  - IBM later released a longer version with extra fields, such as location, churn score, CLTV (customer lifetime value) and churn reason. The 21-column Kaggle version is the one most people use.
