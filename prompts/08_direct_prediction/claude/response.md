I've saved predictions for all 1,409 test rows. Three models, checked with 5-fold cross-validation, put about **84% of training customers in the right class (AUC about 0.90)**, so expect roughly that on the test file. The predictions flag 323 customers as churners, which is 22.9%.

- `predictions.csv`: two columns, `row_id` and `churn` (0/1), in the same order as the test file.
- `code_used.py`: all the code. It re-creates the CSV and prints every number below when run from that folder.

## How the predictions were made

### 1. Looking at the data
- **Training file:** 5,634 customers. 1,495 of them churned (26.5%), so the two classes are somewhat unbalanced. If a model just guessed "stayed" for everyone, it would be right 73.5% of the time. That is the baseline to beat.
- **Columns:** 40 customer columns in both files: demographics, services, contract and billing, charges, location, referrals and offers.
- **Leakage check:** no column reveals the answer (for example, no churn reason or customer status column), so every column can be used safely.
- **Biggest single drivers of churn:**
  - **Contract:** 43% of month-to-month customers churned, against 11% on one-year contracts and 3% on two-year contracts.
  - **Payment method:** 46% of customers paying by electronic check churned. Other methods were 15–19%.
  - **Internet type:** Fiber Optic customers churned at 41%. Customers with no internet churned at 7%.
  - **Offer:** 52% churn with Offer E, compared with 7% with Offer A.
  - **Numbers:** customers with longer tenure, more referrals or more dependents churn less. Higher monthly charges, paperless billing and being a senior citizen go with more churn.

### 2. Cleaning
- **Missing `offer`:** this means the customer got no offer, so I filled it with "None".
- **Missing `internet_type`:** this means the customer has no internet, so I filled it with "None".
- **Missing `total_charges`:** 8 training rows and 3 test rows. These are brand-new customers, so I filled in 0.
- **Dropped columns:**
  - `row_id`, because it is just an ID.
  - `city` and `zip_code`, because they have over a thousand different values and would mostly lead the model to memorise noise. Location is still covered by latitude, longitude and population.

### 3. New features
- How many of the six add-on services the customer has (security, backup, device protection, tech support, streaming TV, streaming movies).
- Average historical charge per month (total charges divided by tenure).
- An "is new customer" flag, set when tenure is 6 months or less.

### 4. Models
Text columns were turned into 0/1 columns (one-hot encoding). For logistic regression, the number columns were also put on the same scale. I compared three models with 5-fold stratified cross-validation, which means every training row was scored by a model that never saw it:

| Model | AUC | Accuracy (cutoff 0.5) | F1 for churn |
|---|---|---|---|
| Logistic regression | 0.888 | 0.833 | 0.668 |
| Random forest | 0.879 | 0.827 | 0.632 |
| Gradient boosting (HistGB) | 0.902 | 0.840 | 0.680 |
| **Average of all 3 (used)** | **0.899** | **0.840** | **0.673** |

For the final predictions I averaged the three models' churn probabilities. Averaging models is usually more stable on new data than trusting any one of them. Gradient boosting alone scores about the same, so either choice is fine.

### 5. From probability to 0/1
- **Cutoff used:** I retrained the three models on all the training data, scored the test file, and labelled a customer 1 (churn) when the average probability was 0.5 or higher.
- **Why 0.5:** that cutoff gives the best accuracy.
- **Trade-off:** a lower cutoff such as 0.35–0.4 catches more real churners. It raises F1 to about 0.70 but lowers accuracy slightly, to 0.83–0.84. If your grade or the business goal cares more about finding churners than about overall accuracy, change `THRESH` in the code.
- **Sanity check:** 22.9% of test customers are predicted to churn, close to the 26.5% rate in training.

### 6. What the model learned
The strongest drivers are the same ones the first look found:
- **More likely to stay:** many referrals, two-year contracts, many dependents and long tenure.
- **More likely to leave:** month-to-month contracts, fiber internet, electronic-check payment, Offer E and being a new customer.

One caution: some columns say almost the same thing, such as `internet_service` and `internet_type`. Because of that, a single logistic-regression coefficient can have a surprising sign, so judge the effect of a factor from the churn rates in section 1, not from one coefficient.

### Limits
- The ~84% accuracy and 0.90 AUC are cross-validation estimates. The real score on the test file will vary a little around them.
- I lightly tuned the model settings by hand and did not run a full hyperparameter search.
