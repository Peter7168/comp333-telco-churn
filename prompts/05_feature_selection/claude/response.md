# Question 4: Feature selection and leakage

I tested this in `_scratch/select.py` with:
- a single-feature leakage test;
- correlation and redundancy checks;
- three importance measures: mutual information, Random Forest permutation importance on F1, and L1 logistic regression;
- 5-fold CV ablations scored on F1 for churn = 1, using logistic regression (LR) and Random Forest (RF).

---

## 1. Leakage: yes, 7 columns leak the target

Test: each column on its own, a depth-3 tree, 5-fold CV. For comparison, the best honest feature, Contract, gets F1 0.60 / AUC 0.76.

| Column | F1 alone | AUC alone | Why it leaks | Action |
|---|---|---|---|---|
| **Churn Label** | 1.000 | 1.000 | It is the target, as Yes/No text | **Drop** |
| **Customer Status** | 1.000 | 1.000 | "Churned" = target | **Drop** |
| **Churn Category** | 1.000 | 1.000 | Only filled when the customer churned | **Drop** |
| **Churn Reason** | 1.000 | 1.000 | Same: written after the customer left | **Drop** |
| **Satisfaction Score** | **0.870** | 0.949 | Scores 1–2 are always churn and 4–5 never are. It was assigned to match the label. | **Drop** |
| **Churn Score** | 0.730 | 0.940 | IBM's own churn model prediction. Every churner scores 65 or more. Using it means copying another model's answer. | **Drop** |
| **CLTV** | 0.380 | 0.569 | Weak on its own, but it is a model output computed with the churn outcome in mind. Not a raw customer fact. | **Drop** (to be safe) |
| Total Revenue | 0.467 | 0.668 | Not leakage, but an exact sum of 4 other columns (Q1) | Drop as redundant |

With any of the first six columns in the data, F1 jumps to 0.87–1.00. Real-world performance would collapse, because none of them exist for a customer who hasn't left yet.

**Indirect leaks to watch for:**
- **Don't add "GitHub vs Cognos disagree" flags.** As shown in Q1, the conflicting rows are 0% or 100% churn, and the flags gave a fake F1 gain from 0.688 to 0.710.
- **Some honest-looking Cognos columns may contain label-tied synthetic edits** (Number of Dependents, Internet Type = Cable). We can't remove that, but mention it in the report as a reason the scores may be optimistic.
- **Tenure and the "Total" columns** are measured at the end of the quarter, i.e. when a churner leaves. That is the standard setup for this dataset and acceptable, but note it. A real deployment would score customers before they churn.

---

## 2. What the honest features are worth

The three importance methods agree on the strong features:

| Rank | RF permutation importance (F1 drop) | Mutual information | L1-LR keeps? |
|---|---|---|---|
| 1 | **Contract** 0.214 | **Contract** 0.121 | yes |
| 2 | **Number of Referrals** 0.065 | Tenure 0.078 | yes |
| 3 | **Number of Dependents** 0.031 | Referrals 0.075 | yes |
| 4 | Monthly Charge 0.017 | Total LD Charges 0.051 | yes |
| 5 | Tenure 0.017 | Monthly Charge 0.046 | (dropped, overlaps Total Charges) |
| 6–10 | Age, Total Charges, Payment Method, Internet Type, Offer | Dependents, Total Charges, Internet Type, GB Download, Lat/Long | mostly yes |

**Weak or near-zero in all three:** Gender, Phone Service, Multiple Lines, Device Protection Plan, Streaming TV/Movies/Music, Avg Monthly LD Charges, has_refund, has_extra_data. L1 also set Offer and Internet Type to zero, but only because their information overlaps other columns. Trees still use them.

**Redundant pairs (|r| > 0.7):**
- Total Charges ≈ Tenure × Monthly Charge (r = 1.00);
- Tenure ↔ Total Charges (0.83);
- Latitude ↔ Longitude (0.89, the shape of California);
- Total Refunds ↔ has_refund (0.88), Total Extra Data ↔ has_extra_data (0.81).

---

## 3. Ablations (5-fold CV F1, churn = 1; [LR, RF])

| Feature set | LR | RF |
|---|---|---|
| All 34 cleaned features (baseline) | 0.691 | 0.712 |
| Drop 9 weak features (Gender, Phone, Multiple Lines, Device Protection, 3× Streaming, Online Backup, Avg LD) | 0.687 | 0.712 |
| Drop Latitude, Longitude, Population | 0.692 | 0.710 |
| Drop Total Charges | 0.691 | 0.708 |
| **+ 6 engineered features** | **0.694** | 0.710 |
| + engineered − weak | 0.692 | 0.710 |

**What this shows:** all the differences are **within ±0.005, which is noise.** Feature selection here is about simplicity and honesty, not about large F1 gains. The large effect comes only from removing the leakage columns.

---

## 4. Recommendation

### Drop
- **Leakage:** Churn Label, Customer Status, Churn Category, Churn Reason, Satisfaction Score, Churn Score, CLTV.
- **ID, constant or redundant:** Customer ID, Count, Quarter, Country, State, Total Revenue, Under 30, Referred a Friend, Dependents (Yes/No), Lat Long string, all duplicated GitHub columns.
- **High-cardinality location:** City and Zip Code. Location is already covered by Lat/Long and Population.

### Keep: about 25 core features
- **Contract**
- **Tenure in Months**
- **Number of Referrals**
- **Number of Dependents**
- **Monthly Charge**
- Total Charges
- Total Long Distance Charges
- Avg Monthly GB Download
- Age
- Senior Citizen
- Married
- Payment Method
- Paperless Billing
- Internet Service
- Internet Type
- Offer
- Online Security
- Premium Tech Support
- Online Backup
- Unlimited Data
- Total Refunds
- Total Extra Data Charges
- Population
- Latitude
- Longitude

### Optional, can drop
Gender, Phone Service, Multiple Lines, Device Protection Plan, Streaming TV, Streaming Movies, Streaming Music, Avg Monthly LD Charges.

Dropping these costs nothing for RF and at most 0.004 F1 for LR, and makes the model simpler to explain. Keep them if you prefer to let the model decide.

For **linear models**, also choose **either** Total Charges **or** Tenure + Monthly Charge, not all three. Total Charges is almost exactly their product, which inflates multicollinearity and makes the coefficients hard to read. Trees don't care.

### Create: useful engineered features (all from non-leaking columns)

| New feature | Definition | Churn rate (overall 26.5%) | Why |
|---|---|---|---|
| `m2m_fiber` | Month-to-Month **and** Fiber Optic | **58.8%** vs 14.8% | Strongest interaction. Linear models can't find it alone. |
| `new_customer` | Tenure ≤ 6 months | **53.3%** vs 19.5% | Early-life churn spike |
| `n_protect` | Count of Security + Backup + Device Protection + Tech Support | 0 → 29.8%, 4 → **5.3%** | Summarises 4 weak flags into one strong signal |
| `n_addons` | Count of the 8 add-on services | 0 → 9.4% (mostly no-internet), 1 → 50.2%, 8 → 4.9% | Engagement level |
| `has_referral` | Referrals > 0 | 19.4% vs 32.6% | Easy-to-read version of Referrals |
| `has_refund`, `has_extra_data` | Amount > 0 (from Q2) | 20.4% / 32.8% | Weak alone. Keep only for LR, optional. |
| ~~`charge_ratio`~~ | Total ÷ (tenure × monthly) | flat 21–33%, no pattern | **Don't add**, it's noise |

Together the engineered features give LR its best score (0.694). They mainly help **linear models** and **explainability**. Tree models can already learn these interactions.

### Process tips
- Do any data-driven selection (RFE, SelectKBest, L1) **inside the CV pipeline**, so the test fold doesn't influence which features are picked.
- Report the leakage test table above in your write-up. It is a clear way to show that the leaking columns were found and removed deliberately.

**Final feature set:** about 25 core features + 5 engineered (`m2m_fiber`, `new_customer`, `n_protect`, `n_addons`, `has_referral`). After encoding (Q3) that is roughly 40 model columns, with no leakage and an honest CV F1 of about 0.69–0.71.
