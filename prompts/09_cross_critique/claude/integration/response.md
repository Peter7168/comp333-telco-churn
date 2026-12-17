# Critique of the other LLM's data-integration recommendation

## Verdict

The join plan is right. I re-ran the checks and its row counts, key matching and discrepancy counts are correct. But it gets the most important decision wrong. **Where the two sources disagree, the disagreement itself is tied to the churn label.** Its recommended Experiment D keeps both versions of the conflicting columns. That gives the model a leaked signal. Its plan to "choose the conflict policy using F1" would then pick the leaky option, because the leak raises F1.

## What I checked

I ran short Python checks on all 8 files. The scripts are in `_scratch/` (`p2.py` to `p5.py`).

**Confirmed:**
- 7,043 unique customer IDs, the same set in both sources, all 1:1.
- Population has unique ZIP codes, and all 1,626 customer ZIP codes match.
- Gender, senior citizen, partner/married, phone service, paperless billing, monthly charges and the churn label agree for every customer.
- Total charges agree for all 7,032 customers where the CSV value is numeric.
- The disagreement counts are right: tenure 11, contract 265, dependents 551.

## 1. The main problem: the conflicts predict churn

Churn rate for the customers in each conflict group (overall rate is 26.5%):

| Conflict (CSV → XLSX) | Customers | Churn rate |
|---|---:|---:|
| Contract: Month-to-month → One/Two year | 265 | **0.0%** (the CSV month-to-month customers with no conflict churn at 45.8%) |
| Internet: Fiber optic → Cable | 61 | **100%** |
| Dependents: No → Yes | 34 | **100%** |
| Dependents: Yes → No | 517 | 49% (CSV "Yes" customers overall churn at 15.5%) |
| Tenure: 0 → 10 | 11 | 0% |

Real errors between two record systems would not line up with the outcome like this. The pattern suggests the Cognos (XLSX) version was changed in a way that depends on churn. That is my inference from the data, not documented fact. Either way, these differences carry label information that a real deployed model would not have.

To show the size of the effect, I ran 5-fold stratified cross-validation with HistGradientBoosting:

| Feature set | F1 at threshold 0.5 |
|---|---:|
| CSV features only | 0.578 |
| CSV + 3 conflict flags (contract, dependents, cable) | 0.687 |
| CSV + XLSX versions of the conflicting columns (≈ Experiment D) | 0.699 |
| CSV + Satisfaction Score | **0.905** |

Three yes/no flags add about 0.11 F1. That jump is a sign of leakage, not of useful information.

**What to change:**
- Drop Experiment D.
- Never use disagreement indicators as features, not even "if stable".
- For overlapping fields, use the CSV values as the primary source: contract, dependents, internet type, payment method and tenure. This is the reverse of the other LLM's choice.
- Record the conflicts in an integration audit table, but keep them out of the model.

## 2. Leakage rules that are too weak

- **Satisfaction Score must be excluded outright**, not "until timing is established". Scores 1–2 are 100% churn, scores 4–5 are 0% churn, and only score 3 is mixed. Adding it alone takes F1 to about 0.90.
- **Churn Score** is also a near-perfect leak. Churners range from 65 to 96, non-churners from 5 to 80. The other LLM excluded it correctly but never showed how strong it is.
- **Customer Status** is worse than "reveals outcome". It has 3 values: Churned is exactly churn = 1, while Joined and Stayed are both churn = 0. Excluding it was correct.
- **Churn Category and Churn Reason** are blank for all 5,174 non-churners, so even "is missing" leaks the label. They must be dropped before any imputation step.
- **CLTV** separates the classes only weakly, but it is a vendor-computed score. Excluding it is reasonable.

## 3. Factual and interpretation errors

**Tenure.** "Prefer XLSX because it has complete positive tenure" is wrong. The 11 conflicts are all CSV tenure = 0 (brand-new customers with blank TotalCharges). The XLSX version sets tenure to 10 and total charges to exactly 10 × monthly charge, which looks like a fill-in value. Better: keep tenure = 0 and set TotalCharges to 0 (or the monthly charge), plus an optional `is_new_customer` flag.

**Payment method.** The "94.53% disagreement" is mostly renaming:

| CSV value | XLSX value |
|---|---|
| Bank transfer (automatic) | Bank Withdrawal (1,544) |
| Electronic check | Bank Withdrawal (2,365) |
| Credit card (automatic) | Credit Card (1,522) |
| Mailed check | Credit Card (1,227) or Mailed Check (385) |

Only the 1,227 mailed check → credit card rows really conflict. The XLSX scheme also merges Electronic check, which has the highest churn rate (45%), into Bank Withdrawal. So the CSV version is clearly the better feature, not just "worth keeping during experiments".

**Internet type.** The "2,356 disagreements (33%)" are 1,526 missing-value encodings (NaN vs "No") plus 830 cases relabelled as Cable. Only the 830 Cable cases are real, and the 61 Fiber→Cable rows are 100% churn (see section 1).

**Service add-ons and multiple lines.** The 1,526 and 682 "disagreements" are all just the "No internet/phone service" encoding. After mapping there are zero real conflicts. The table puts these next to real conflicts, which makes the sources look much less consistent than they are.

**Dependents.** "Can be checked against Number of Dependents" is a circular check. Both columns come from the XLSX file and agree perfectly with each other, so this says nothing about which source is right. Number of Dependents also looks affected by the same churn-related changes (mean 0.12 for churners vs 0.60 for non-churners).

**Senior citizen.** The doc says to "verify" it but never does. I checked: 0 conflicts, and it equals Age ≥ 65 exactly.

## 4. Redundant or constant fields it missed

- **Constant columns to drop:** `Country` ("United States") and `State` ("California"), along with the `Count` and `Quarter` columns it already listed.
- **Population file:** its `ID` column must be dropped after the join.
- **Columns that follow exactly from others:**
  - `Under 30` (Age < 30) and `Senior Citizen` (Age ≥ 65)
  - `Referred a Friend` (Number of Referrals > 0)
  - `Total Revenue` = Total Charges − Total Refunds + Extra Data + Long Distance (exact)
  - `Total Long Distance Charges` = average monthly long distance × tenure (correlation 1.0)
  - XLSX `Internet Service` (fully implied by internet type)
- **`Zip Code`** must not be used as a number. **`City`** has 1,106 levels and needs target encoding inside the CV folds, or should be dropped in favour of lat/long and population.
- **Missing values that mean "none":** `Offer` (3,877 NaN = "no offer") and `Internet Type` (1,526 NaN = "no internet") should become an explicit "None" category, not be imputed.

## 5. XLSX-only features: keep, but report them separately

Adding the Cognos-only features (age, referrals, offer, usage, refunds and so on) to the CSV features also raises F1 by about 0.08 (0.578 → 0.677). Some of this may be real signal; for example, Offer E churns at 53% and Offer A at 7%. But the same source was shown above to contain label-dependent edits, so these features cannot be trusted blindly.

Report the model with and without them, and state this caveat in the write-up.

## 6. Methodology changes

- **Decide conflicts by provenance and plausibility first, then use F1.** Picking the integration rule by validation F1 rewards leakage.
- **Split off the held-out test set before any integration decision that looks at the label.**
- **Don't report "best-threshold F1" from the same out-of-fold predictions used to choose the threshold.** It is optimistic. Tune the threshold inside the training folds.
- **Add assertions in the join code**, such as `merge(..., validate="one_to_one")` and a row-count check of 7,043, so a silent fan-out can't happen.
- **Fix minor presentation issues:**
  - The doc opens with process narration ("I'll inspect the eight files…").
  - "Partner" and "Married" are not the same concept even though the values match. Name the column `partner` and note it.

## Revised recommendation

1. Build one 7,043-row table on `customer_id`, then join population through `zip_code`.
2. For every overlapping field, use the CSV value. Normalize the service encodings to binary, and keep phone/internet availability as separate columns.
3. Fix the 11 tenure = 0 rows (TotalCharges = 0).
4. Target: `Churn Value`. Drop:
   - leakage columns: Satisfaction Score, Churn Score, Customer Status, Churn Category, Churn Reason, Churn Label, CLTV
   - all XLSX versions of conflicting columns and all disagreement flags
   - constant and derived columns
5. Experiments to run:
   - **A:** CSV features only (main, trustworthy baseline)
   - **B:** A plus the cleaned XLSX-only features, reported with the provenance caveat

   Drop the old C and D. The jumps of about 0.1 F1 they produce come mainly from label-dependent source differences, not from better data integration.
