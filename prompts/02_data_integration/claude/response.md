# Question 1: Integration plan

**Short answer:** join everything 1:1 on the customer ID and use the **Cognos files as the base table**. Keep the GitHub files for cross-checking, not as extra copies of the same columns. Settle every disagreement with a fixed rule per column. Never fill gaps row by row, and never add "the sources disagree" as a feature.

I built a trial merged table and ran a quick test to support these choices (`_scratch/integrate.py`).

---

## 1. Join keys

| Join | Key | Type | Result |
|---|---|---|---|
| Cognos demographics, location, services, status | `Customer ID` | 1:1 inner | 7,043 rows |
| Cognos table and population | `Zip Code` | many-to-1, left join | all 1,626 customer zips found, no NaN |
| GitHub profiles, billing, subscriptions | `customerID` | 1:1 inner | 7,043 rows |
| Cognos and GitHub | `Customer ID` = `customerID` | 1:1 | **7,043 match on both sides, 0 orphans** |

The IDs use the same `dddd-XXXXX` format in both sources, with no extra spaces and no duplicates. Rename `customerID` to `Customer ID` before joining.

Use `validate='1:1'` (and `'m:1'` for population) in `pd.merge` so a bad key fails loudly instead of silently duplicating rows.

**One rule:** join on ID only. Don't join on name-like columns such as gender, tenure or charges, because some of them disagree.

---

## 2. Which source is the base, and why Cognos

1. **It is a superset of the GitHub data.** It adds Age, Number of Dependents, Offer, Referrals, Internet Type, GB download, long-distance and extra-data charges, refunds, streaming music, unlimited data, location and population.
2. **Its numbers agree with each other.** Total Charges = tenure × monthly charge, Total Revenue adds up exactly, Dependents = (Number of Dependents > 0), and no-internet customers have 0 GB and no streaming.
3. **It is the newer IBM release.** The GitHub files are the older Kaggle cut of the same customers.
4. **A quick 5-fold logistic regression check gives** F1 (churn = 1) of **0.688 with Cognos features** vs **0.627 with GitHub features**.

---

## 3. Column mapping (what to keep, rename, drop)

| Concept | Cognos column (keep) | GitHub column | Match | Action |
|---|---|---|---|---|
| ID | Customer ID | customerID | 100% | key |
| **Target** | **Churn Value** (0/1) | Churn (Yes/No) | 100% | target = `Churn Value`; drop `Churn Label` and GitHub `Churn` after checking they match |
| Gender | Gender | gender | 100% | keep Cognos |
| Senior | Senior Citizen | SeniorCitizen (0/1) | 100% | keep, or use Age instead (Senior = Age ≥ 65) |
| Partner | Married | Partner | 100% | keep `Married` |
| Dependents | Number of Dependents | Dependents | **92.2%** | keep `Number of Dependents`; drop both Yes/No columns |
| Tenure | Tenure in Months | tenure | **99.8%** | keep Cognos (see 4c) |
| Phone, multiple lines | Phone Service, Multiple Lines | PhoneService, MultipleLines | 100% after mapping "No phone service" to "No" | keep Cognos |
| Internet | Internet Service + Internet Type | InternetService | Yes/No 100%; **type 97.5%** | keep Cognos; set Internet Type NaN to "None" |
| Add-ons | Online Security, Online Backup, Device Protection Plan, Premium Tech Support, Streaming TV/Movies | OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV/Movies | 100% after mapping "No internet service" to "No" | keep Cognos |
| Contract | Contract | Contract | **96.2%** | keep Cognos |
| Paperless | Paperless Billing | PaperlessBilling | 100% | keep Cognos |
| Payment | Payment Method (3 levels) | PaymentMethod (4 levels) | **different categories** | keep Cognos; see 4e for the GitHub column |
| Monthly charge | Monthly Charge | MonthlyCharges | 100% | keep Cognos |
| Total charges | Total Charges (float) | TotalCharges (text, 11 blanks) | 99.8% | keep Cognos (no blanks) |
| Cognos only | Age, Offer (NaN to "None"), Number of Referrals, Avg Monthly LD Charges, Avg Monthly GB Download, Streaming Music, Unlimited Data, Total Refunds, Total Extra Data Charges, Total LD Charges, Latitude, Longitude, Population | none | n/a | keep |

**Drop these columns:**
- **Only one value:** Count, Quarter, Country, State.
- **Duplicates of other columns:** Under 30, Referred a Friend, Dependents (Yes/No), Lat Long string, Total Revenue (an exact sum of other columns), Churn Label.
- **Too many levels:** City, Zip Code (use Lat/Long and Population instead). Zip could be kept for target encoding later.
- **Leakage, never a feature:** Customer Status, Churn Category, Churn Reason, Churn Score, Satisfaction Score, CLTV.

---

## 4. When the two sources disagree

**General rule: decide per column, not per row.** Pick one trusted source for each concept and use it for all customers. Mixing values row by row makes the column inconsistent. Leave the losing column out of the final table, and record every conflict in an audit table for your report.

Below is what the conflicts look like. This is important.

| Conflict | Rows | Churn rate among those rows |
|---|---|---|
| a) Contract: GitHub "Month-to-month", Cognos One/Two Year | 265 | **0%** |
| b) Dependents: GitHub "No", Cognos "Yes" | 34 | **100%** |
| b) Dependents: GitHub "Yes", Cognos "No" | 517 | 49% |
| c) Tenure 0 (GitHub) vs 10 (Cognos) | 11 | 0% |
| d) Internet: GitHub "Fiber optic", Cognos "Cable" | 61 | **100%** |
| e) Payment: GitHub categories split across Cognos categories | whole column | n/a |

**a), b), d): use Cognos and add no "conflict" flags.** In the Cognos release, IBM changed values in a way that is clearly tied to the churn label. Notice the 0% and 100% churn rates in the disagreeing rows. That makes the disagreement itself a leak.

In my test, adding two "sources disagree" flags raised F1 from 0.688 to **0.710**. That gain is fake: a real new customer would never have a "the two IBM files disagree" property. So:
- use Cognos values consistently;
- don't add disagreement flags;
- don't let the model see both versions of the same column (e.g. Cognos Contract plus GitHub Contract), because that brings the same leak back in.

Also mention in your report that the Cognos changes look synthetic, so very high scores should be treated with suspicion.

**c) Tenure: use Cognos (10).** GitHub's `tenure = 0` rows are exactly the 11 rows whose `TotalCharges` is blank. Cognos gives tenure 10 and Total Charges = 10 × Monthly Charge, which agrees with its own numbers. This also fixes the text-type problem in GitHub `TotalCharges`, since that column is dropped.

**e) Payment method: use Cognos' 3 levels by default.** The categories don't map 1:1. For example, GitHub "Electronic check" (45% churn) is entirely inside Cognos "Bank Withdrawal" (34% churn), so the GitHub column carries a little extra detail. Adding GitHub `PaymentMethod` as an extra feature only moved F1 from 0.688 to 0.690, which is noise. Leave it out unless your proper cross-validation shows a clear gain, and if you do use it, say in the report that it comes from the second source.

**Agreeing columns:** 100% match after mapping the labels, so it makes no difference which you take. Take Cognos, and drop the GitHub copy after an `assert` confirms they match.

---

## 5. Recipe

```python
cg = (dem.merge(loc, on='Customer ID', validate='1:1')
         .merge(srv.drop(columns=['Count','Quarter']), on='Customer ID', validate='1:1')
         .merge(st.drop(columns=['Count','Quarter']),  on='Customer ID', validate='1:1')
         .merge(pop[['Zip Code','Population']], on='Zip Code', how='left', validate='m:1'))
gh = (pro.merge(bil, on='customerID', validate='1:1')
         .merge(sub, on='customerID', validate='1:1')
         .rename(columns={'customerID':'Customer ID'}))
# check only: label, gender, monthly charge must agree 100%
chk = cg.merge(gh, on='Customer ID', validate='1:1')
assert ((chk['Churn']=='Yes') == (chk['Churn Value']==1)).all()
# final table = cg  minus constants, redundant, leakage columns
# Offer NaN -> 'None', Internet Type NaN -> 'None'
```

**Result:** one table of **7,043 rows**, one row per customer. It has the target `Churn Value` (26.5% positive) and about 35 clean, leak-free features. Encoding, scaling and the train/test split come next. Do the split stratified on `Churn Value`, before any target-based encoding.
