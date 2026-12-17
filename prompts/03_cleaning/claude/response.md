# Question 2: Missing values and outliers

I checked the integrated Cognos table: 7,043 rows × 35 columns after removing the constant, redundant and leakage columns from Q1. The script is `_scratch/clean.py`.

**In short, the data is very clean.** Nothing needs to be imputed, no row needs to be deleted, and every "outlier" is a real, believable value. The work is recoding a few columns and transforming skewed numbers, not removing data.

---

## 1. Missing values

There are only 2 columns with NaN. Both are **structural**: the value is empty because it doesn't apply to that customer, not because it was lost.

| Column | NaN | What it means | Recommendation | Why |
|---|---|---|---|---|
| `Offer` | 3,877 (55%) | Customer took no promotional offer | Fill with the category **"None"** | Imputing the most common offer would invent offers people never took. "None" is useful information: churn is 27.1% for "None" vs 6.7% (Offer A) to 52.9% (Offer E). |
| `Internet Type` | 1,526 (22%) | Customer has no internet. Matches `Internet Service = No` exactly (checked: 100%). | Fill with **"None"** (or "No Internet") | It's an exact logical consequence of another column, so there is no uncertainty to impute. |

**Hidden "missing" values to know about (no action needed):**
- **GitHub `TotalCharges` had 11 blank strings.** These don't exist in the integrated table because we use Cognos `Total Charges`, which has no gaps. If anyone falls back to the GitHub file, convert it to a number and fill with 0 for tenure 0.
- **Structural zeros look like data but mean "not applicable":**
  - `Avg Monthly GB Download = 0` for exactly the 1,526 no-internet customers;
  - `Avg Monthly Long Distance Charges = 0` and `Total Long Distance Charges = 0` for exactly the 682 no-phone customers.

  **Keep them as 0.** They are consistent, and the model already sees `Internet Service` and `Phone Service`. Don't treat them as missing.

**No other blank strings, placeholder codes (−1, 999) or duplicate customers were found.**

---

## 2. Outliers

I flagged values with the IQR rule (1.5 × IQR) and with |z| > 3:

| Column | Range (median) | Skew | IQR outliers | Churn rate among outliers (overall 26.5%) | Verdict |
|---|---|---|---|---|---|
| Age | 19–80 (46) | 0.16 | 0 | n/a | fine |
| Tenure in Months | 1–72 (29) | 0.24 | 0 | n/a | fine |
| Monthly Charge | 18.25–118.75 (70.35) | −0.22 | 0 | n/a | fine |
| Total Charges | 18.8–8,684.8 (1,394.6) | 0.96 | 0 | n/a | right-skewed, no outliers |
| Avg Monthly LD Charges | 0–49.99 (22.89) | 0.05 | 0 | n/a | fine |
| Latitude / Longitude | 32.6–42.0 / −124.3 to −114.2 | ~0 | 0 | n/a | all inside California |
| **Number of Dependents** | 0–9 (0) | 2.11 | 1,627* | 6.5% | 26 customers have 4–9 |
| **Number of Referrals** | 0–11 (0) | 1.45 | 676 (values 8–11) | 0.9% | real, very low churn |
| **Avg Monthly GB Download** | 0–85 (17) | 1.22 | 362 (>63 GB) | 23.2% | real heavy users |
| **Total Long Distance Charges** | 0–3,564.7 (401) | 1.24 | 196 | 9.7% | = tenure × avg LD (checked exactly) |
| **Total Refunds** | 0–49.79 (0) | **4.33** | 525* (all non-zero) | 20.4% | zero-inflated |
| **Total Extra Data Charges** | 0–150 (0) | **4.09** | 728* (all non-zero) | 32.8% | zero-inflated, steps of $10 |
| **Population** | 11–105,285 (17,554) | 0.91 | 57 (>86.8k) | 14.0% | real large-city zips; 171 customers in zips with < 100 people |

\* For these columns the median and both quartiles are 0, so the IQR rule marks **every non-zero value** as an outlier. That is an artefact of the method, not a sign of errors.

**Plausibility checks all passed:**
- no refund is larger than total charges;
- no customer has GB usage without internet;
- no customer has long-distance charges without phone service;
- no customer has extra-data charges while on unlimited data;
- Total LD = Avg LD × tenure exactly.

**One expected mismatch:** Total Charges ÷ (tenure × monthly) ranges from 0.69 to 1.57 (median 1.00). That is expected, because the monthly charge is the *current* price and it changed over the customer's lifetime. It is not an error.

### Recommendations for the outliers

1. **Don't delete any outliers.**
   - They are real customers, not entry errors. Every logical check passes.
   - They carry signal for the target: churn is 32.8% among customers with extra-data charges and 0.9% among heavy referrers, vs 26.5% overall. Removing them would throw away exactly the patterns the model needs.
   - Rows removed from training can't be removed at prediction time, so the model would meet these customers anyway.
2. **Zero-inflated money columns (`Total Refunds`, `Total Extra Data Charges`):** add binary flags `has_refund` and `has_extra_data` (> 0), and keep the amount as a `log1p` value. The main signal is whether they are zero or not, and the log reduces skew of 4+.
3. **Skewed numbers (`Total Charges`, `Total Long Distance Charges`, `Avg Monthly GB Download`, `Population`):**
   - For **logistic regression, SVM, KNN or neural networks**, apply `log1p`, then `StandardScaler`. These models are sensitive to scale and long tails.
   - For **tree models** (Random Forest, gradient boosting), leave the raw values. Trees split on thresholds, so monotonic transforms and outliers don't affect them.
4. **`Number of Dependents`:** cap at **3** (0, 1, 2, 3+). Only 26 customers (0.4%) have 4–9, which is too few to learn separate effects from. Capping stops them from pulling a linear model.
5. **`Number of Referrals`:** keep as is (0–11). The two customers with 11 are only slightly beyond the main 0–10 range.
6. **`Population`:** use `log1p`. The tiny-population zips (11 people) are real rural places, not errors.
7. **Fit every transform on the training data only.** That includes scaler parameters, any caps you derive from percentiles, and so on. Split first (stratified on `Churn Value`), then fit on train and apply to test. Otherwise test-set information leaks into training.

---

## 3. Summary checklist

| Step | Action |
|---|---|
| `Offer` NaN | fill with "None" |
| `Internet Type` NaN | fill with "None" |
| Structural zeros (GB, LD) | keep as 0 |
| Delete rows? | **No**: 0 duplicates, 0 impossible values |
| Refunds, Extra Data | add `has_*` flag + `log1p` amount |
| Total Charges, Total LD, GB, Population | `log1p` + scaling for linear/distance models; raw for trees |
| Number of Dependents | cap at 3 |
| All fitted transforms | fit on train only, after a stratified split |

After this the table has **0 missing values** and the same 7,043 rows. It is ready for encoding (one-hot for the 19 categorical columns: mostly Yes/No, plus Offer, Internet Type, Contract and Payment Method) and for modelling with F1 on churn = 1.
