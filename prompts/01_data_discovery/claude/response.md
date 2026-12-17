# Question 0: Data discovery

I loaded all 8 files with pandas and profiled them. The scratch scripts are in `_scratch/`.

**Overview:** the files come as two separate versions of the IBM Telco churn dataset.
- **`ibm_github/`** has 3 CSVs. This is the classic Kaggle "WA_Fn-UseC_-Telco-Customer-Churn" data, split into three tables.
- **`ibm_cognos/`** has 5 XLSX files. This is the extended IBM Cognos version (Q3, California customers).

Both versions cover the **same 7,043 customers**. All 8 customer-level ID sets match exactly, so the files join 1:1. The population file is the only exception: it joins on zip code.

---

## 1. File-by-file profile

### ibm_github (CSV), key = `customerID`

| File | Rows × Cols | Columns and types | Missing |
|---|---|---|---|
| `customer_profiles.csv` | 7043 × 6 | customerID (str), gender (str: Male/Female), SeniorCitizen (int 0/1), Partner (Yes/No), Dependents (Yes/No), tenure (int 0–72) | 0 NaN |
| `account_billing.csv` | 7043 × 7 | customerID, Contract (3 levels), PaperlessBilling, PaymentMethod (4 levels), MonthlyCharges (float 18.25–118.75), **TotalCharges (stored as text)**, **Churn (Yes/No, the target)** | 0 NaN, but 11 hidden blanks (see below) |
| `service_subscriptions.csv` | 7043 × 10 | customerID, PhoneService, MultipleLines, InternetService (DSL/Fiber optic/No), OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies (all str, 2–3 levels) | 0 |

### ibm_cognos (XLSX, one sheet each), key = `Customer ID`

| File | Rows × Cols | Columns and types | Missing |
|---|---|---|---|
| `..._demographics.xlsx` | 7043 × 9 | Customer ID, Count (always 1), Gender, Age (int 19–80), Under 30, Senior Citizen, Married, Dependents (Yes/No), Number of Dependents (int 0–9) | 0 |
| `..._location.xlsx` | 7043 × 9 | Customer ID, Count, Country (1 value), State (1 value), City (1,106), Zip Code (int, 1,626), Lat Long (str), Latitude, Longitude (float) | 0 |
| `..._population.xlsx` | 1671 × 3 | ID (int), **Zip Code (key)**, Population (int 11–105,285) | 0 |
| `..._services.xlsx` | 7043 × 30 | Customer ID, Count, Quarter (always Q3), Referred a Friend, Number of Referrals, Tenure in Months (1–72), **Offer**, Phone Service, Avg Monthly Long Distance Charges, Multiple Lines, Internet Service, **Internet Type**, Avg Monthly GB Download, 8 add-on Yes/No flags (security, backup, device protection, tech support, streaming TV/movies/music, unlimited data), Contract, Paperless Billing, Payment Method (3 levels), Monthly Charge, Total Charges, Total Refunds, Total Extra Data Charges, Total Long Distance Charges, Total Revenue | Offer: 3,877 NaN (55%); Internet Type: 1,526 NaN (22%) |
| `..._status.xlsx` | 7043 × 11 | Customer ID, Count, Quarter, Satisfaction Score (1–5), Customer Status (Stayed/Churned/Joined), Churn Label (Yes/No), Churn Value (0/1), Churn Score (5–96), CLTV (int), Churn Category, Churn Reason | Churn Category and Churn Reason: 5,174 NaN each (73%) |

**Target balance:** churn is 26.5% Yes and 73.5% No (1,869 vs 5,174). The two versions agree on the churn label for 100% of customers.

---

## 2. Data-quality problems

**Formatting and type problems**
1. **`TotalCharges` in `account_billing.csv` is text, not a number.** 11 rows hold a single space `" "`, so a normal NaN check misses them. All 11 have `tenure = 0` and Churn = No. They are brand-new customers with no bill yet. You need to convert the column to a number and then fill those rows (e.g. with 0) or drop them.
2. **Category labels are spelled differently across sources.** For example, "Month-to-month" vs "Month-to-Month", "Fiber optic" vs "Fiber Optic", Yes/No vs 1/0 for senior citizen, and `customerID` vs `Customer ID`. Column names also use different styles (camelCase vs words with spaces).
3. **The GitHub service columns mix 3 levels.** Columns like "No internet service" / "No phone service" repeat what InternetService and PhoneService already say. Collapse them to "No" or you get redundant dummy variables.
4. **Lat Long strings have tiny glitches.** For 2 zip codes the text field has slightly different numbers in the last decimal places. The separate Latitude and Longitude columns are clean, so use those and drop `Lat Long`.

**Missing values that actually mean "none"**
5. **`Offer` NaN means "no offer"** and **`Internet Type` NaN means "no internet"** (all 1,526 are exactly the customers without internet). Recode these as categories rather than imputing them.
6. **`Churn Category` and `Churn Reason` are NaN for exactly the 5,174 non-churners.** That is by design, not a data error.

**Columns that add nothing**
7. **These columns have only one value:** `Count`, `Quarter`, `Country`, `State`. Drop them.
8. **These columns duplicate other columns:** `Under 30` and `Senior Citizen` (both come from Age), `Dependents` (= Number of Dependents > 0), `Referred a Friend` (= Number of Referrals > 0), `Churn Label` (= Churn Value), and `Total Revenue`. Total Revenue is exactly Total Charges − Refunds + Extra Data + Long Distance (error 0.00).

**The two versions disagree for some customers**
9. These columns match 100%: gender, senior, partner/married, phone and add-on services, paperless, monthly charge and churn. These do not:
   - **Tenure:** the 11 GitHub `tenure = 0` customers have tenure 10 in Cognos, with Total Charges = 10 × monthly.
   - **Dependents:** 551 customers disagree (7.8%).
   - **Contract:** 265 GitHub "Month-to-month" customers are One/Two Year in Cognos.
   - **Payment method:** the categories don't line up. GitHub has 4 levels and Cognos has 3; Electronic check maps to Bank Withdrawal, and Mailed check is split between Credit Card and Mailed Check.
   - **Internet type:** Cognos adds "Cable", taken from both DSL and Fiber customers.

   You have to pick one source of truth per column. Don't merge both versions of the same column into one model.

**Leakage risk (the most important point for modelling)**
10. Several status-file columns are known only after the outcome, or are derived from it. They must not be used as features:
   - **`Customer Status`**: "Churned" is the target itself.
   - **`Churn Category` / `Churn Reason`**: only filled when the customer churned.
   - **`Churn Score`**: IBM's own model prediction. Every churner has a score of 65 or more.
   - **`Satisfaction Score`**: perfectly separates the classes. Scores 1–2 are always churn, scores 4–5 are never churn, and 3 is mixed.
   - **`CLTV`**: a model output, so it is risky.

   Using any of these would give an unrealistically high accuracy.

**Smaller notes**
11. All customers are in California, so the location data can't generalise to other states.
12. The population file has 45 more zip codes than are used (1,671 vs 1,626). Every customer zip is found in it.
13. In Cognos, `Joined` customers (454) all have tenure ≤ 3 months and are labelled No churn. Because they are so new, they could make the "No" class look different from long-term stayers.
14. Some numeric columns are skewed and on very different scales: Total Charges, Population, Total Long Distance Charges. Scale them, or log-transform them for distance-based models.

---

## 3. Is this data enough to predict churn?

**Yes. It is enough for a solid classifier, with some caveats.**

**Why it is enough:**
- There is a clean binary target (`Churn` / `Churn Value`).
- There are 7,043 rows with one row per customer and almost no true missing data.
- The classes are imbalanced but workable (about 1:2.8).
- There are useful features: contract type, tenure, payment method, internet type and add-ons, charges, offers, referrals, age, dependents and location. These are known churn drivers.

**Caveats:**
- **Choose a base version.** The GitHub 3 files alone (about 19 features) are already enough for a standard churn model. The Cognos files add Age, Offer, Referrals, GB downloaded, Internet Type, extra charges and location/population. Most teams pick one version as the base, usually Cognos for its richer features, and use the other only for cross-checking.
- **Remove the leakage columns** (Satisfaction Score, Churn Score, CLTV, Customer Status, Churn Category and Churn Reason) before training. Otherwise the model looks near-perfect and is meaningless.
- **It is a single snapshot** (Q3 only) with no time history: no usage trends, support tickets or complaints over time. You can predict who has churned given their current profile, but not when they will churn. Any results are also specific to this one (synthetic, California) company.
- **Handle the class imbalance.** Use stratified splits, and report precision, recall, F1 and ROC-AUC rather than accuracy alone.

Ready for the next stage.
