I’ll profile the joined table, including both versions of disputed fields, and separate missing values and unusual observations from likely data errors.

I profiled the integrated dataset across all eight files, covering **7,043 customers and 78 columns** before removing duplicate fields.

The data is relatively clean. There are five columns with missing values and six numeric columns with statistical outliers. Most of these have plausible business explanations.

**My recommendation is to retain all 7,043 customers, handle missing values according to their meaning, and avoid automatically removing or capping outliers.**

# 1. Missing values

## 1.1 Missing-value summary

| Column | Missing | Missing % | Recommended treatment |
|---|---:|---:|---|
| `Churn Category` | 5,174 | 73.46% | Exclude from predictors |
| `Churn Reason` | 5,174 | 73.46% | Exclude from predictors |
| `Offer` | 3,877 | 55.05% | Create an explicit missing category |
| `Internet Type` | 1,526 | 21.67% | Encode as `No Internet` when applicable |
| `TotalCharges` (CSV) | 11 | 0.16% | Use XLSX `Total Charges` |
| All other columns | 0 | 0% | No imputation required |

There are no missing customer IDs, target values or population matches.

## 1.2 Recommended treatment for each column

### A. Churn Category and Churn Reason

**Action — Remove both from the model.**

Both columns have exactly 5,174 missing values, matching the number of non-churning customers.

These fields describe why customers have already churned. Their availability alone could reveal the target.

- Do not impute them.
- Do not create missing-value indicators for them.
- Retain them separately for business analysis of churn reasons.

Including them could produce an artificially high F1 score through target leakage.

### B. Offer

**Action — Replace missing values with an explicit category such as `No Offer Recorded`.**

The observed distribution is:

| Offer | Customers |
|---|---:|
| Missing | 3,877 |
| Offer A | 520 |
| Offer B | 824 |
| Offer C | 415 |
| Offer D | 602 |
| Offer E | 805 |

The missing values may represent customers who received no offer. The files alone do not establish that interpretation conclusively.

An explicit category preserves potentially useful information about promotional activity.

Avoid:

- Dropping the column simply because more than 50% is missing.
- Replacing missing values with the most frequent offer.
- Deleting the affected customers.

If the business definition confirms that missing means no offer, rename the category to `No Offer`.

### C. Internet Type

**Action — Use the `Internet Service` column to determine the appropriate replacement.**

There are 1,526 missing internet types and exactly 1,526 customers recorded as having no internet service.

| Internet type | Customers |
|---|---:|
| Fiber Optic | 3,035 |
| DSL | 1,652 |
| Cable | 830 |
| Missing | 1,526 |

Apply the following rule after checking the relationship customer by customer.

| Internet Service | Internet Type | Cleaned value |
|---|---|---|
| No | Missing | `No Internet` |
| Yes | Missing | `Unknown` |
| Yes | DSL | `DSL` |
| Yes | Cable | `Cable` |
| Yes | Fiber Optic | `Fiber Optic` |

This preserves the distinction between customers without internet service and customers whose internet technology is unknown.

### D. TotalCharges (CSV)

**Action — Use the complete numeric `Total Charges` column from XLSX as the primary field.**

| Property | CSV | XLSX |
|---|---|---|
| Data type | Text | Numeric |
| Missing values | 11 | 0 |
| Unique nonmissing values | 6,531 | 6,540 |

The XLSX source already provides complete numeric billing information, so statistical imputation is unnecessary for the consolidated field.

If retaining the CSV version for comparison:

1. Convert it to numeric.
2. Preserve a missing-value indicator for auditing.
3. Fill missing values from the corresponding XLSX record if the billing definitions are compatible.

Avoid replacing missing charges with the overall mean or median because total charges depend heavily on tenure and monthly charges.

---

# 2. Outlier detection

I used the **1.5 × interquartile range (IQR) rule** to identify unusual numeric observations.

\[
IQR = Q_3-Q_1
\]

\[
\text{Lower bound}=Q_1-1.5(IQR)
\]

\[
\text{Upper bound}=Q_3+1.5(IQR)
\]

An observation outside these bounds is statistically unusual. It may still represent a legitimate customer.

## 2.1 Detected outliers

| Column | Observed range | IQR lower bound | IQR upper bound | Outliers | % |
|---|---:|---:|---:|---:|---:|
| Satisfaction Score | 1–5 | 1.50 | 5.50 | 922 | 13.09% |
| Number of Referrals | 0–11 | −4.50 | 7.50 | 676 | 9.60% |
| Avg Monthly GB Download | 0–85 | −33.00 | 63.00 | 362 | 5.14% |
| Total Long Distance Charges | 0–3,564.72 | −1,610.29 | 2,871.93 | 196 | 2.78% |
| Population | 11–105,285 | −48,327.50 | 86,796.50 | 57 | 0.81% |
| Total Revenue | 21.36–11,979.34 | −5,687.69 | 11,094.45 | 21 | 0.30% |

These counts are per column. A customer may appear in multiple outlier groups.

## 2.2 Recommended treatment for each outlier

### A. Satisfaction Score

**922 observations — Exclude from the baseline model pending a leakage check.**

All 922 flagged observations have a satisfaction score of 1, which is a valid response on the observed 1–5 scale.

The IQR method is unsuitable for deciding whether valid ordinal ratings are errors.

**Recommendation**

- Never cap a score of 1 to a higher value.
- If satisfaction was measured before the churn prediction cutoff, retain the original ordinal values.
- If it was collected during cancellation or afterward, exclude the entire feature.

This is primarily a feature availability and leakage issue.

### B. Number of Referrals

**676 observations — Keep unchanged.**

The flagged customers have between 8 and 11 referrals.

| Number of referrals | Customers |
|---|---:|
| 8 | 213 |
| 9 | 238 |
| 10 | 223 |
| 11 | 2 |
| **Total** | **676** |

High referral activity could indicate customer engagement and loyalty. Removing these customers could discard valuable predictive information.

**Recommendation**

- Retain the original count.
- Check consistency with `Referred a Friend`.
- Optionally test a binary feature such as `has_referrals`.

There is no compelling reason to cap these values at 7.5.

### C. Avg Monthly GB Download

**362 observations — Keep unchanged, with an optional log transformation.**

Customers consuming more than 63 GB per month are flagged. The maximum is 85 GB.

These values are plausible for customers who stream video, download large files or have unlimited data.

**Recommendation**

- Retain the observations.
- Check whether customers without internet service have positive download usage.
- Consider `log1p` for models sensitive to skewed distributions.
- Keep the original values for tree-based models.

Heavy internet usage may help distinguish customer segments with different churn behavior.

### D. Total Long Distance Charges

**196 observations — Keep and validate against tenure.**

The flagged observations exceed $2,871.93, with a maximum of $3,564.72.

These are cumulative charges. Customers with long tenure and regular long-distance usage can legitimately accumulate large totals.

Check whether the following relationship approximately holds, allowing for rounding:

\[
\text{Total Long Distance Charges}
\approx
\text{Avg Monthly Long Distance Charges}
\times
\text{Tenure in Months}
\]

**Recommendation**

- Keep valid high-value customers.
- Investigate records that violate billing consistency.
- Consider a log transformation for linear models.
- Evaluate whether the cumulative and monthly features are redundant.

### E. Population

**57 observations — Keep, optionally log-transform.**

The largest ZIP-code population is 105,285.

Population naturally varies across geographic areas, and densely populated ZIP codes can legitimately exceed the IQR threshold.

**Recommendation**

- Retain the original population.
- Consider `log1p(population)` to reduce skew.
- Treat ZIP code as a categorical geographic identifier.

Capping population would reduce genuine differences between geographic markets.

### F. Total Revenue

**21 observations — Keep after checking financial consistency.**

The flagged customers have total revenue above $11,094.45, with a maximum of $11,979.34.

These may be long-standing, high-value customers.

Validate the expected accounting relationship:

\[
\begin{aligned}
\text{Total Revenue} \approx {}&
\text{Total Charges}\\
&+\text{Total Extra Data Charges}\\
&+\text{Total Long Distance Charges}\\
&-\text{Total Refunds}
\end{aligned}
\]

**Recommendation**

- Retain financially consistent observations.
- Investigate material discrepancies.
- Consider a log transformation.
- Confirm that revenue is measured before the prediction cutoff.

Removing these customers could bias the model against a commercially important customer segment.

---

# 3. Special cases where IQR is inappropriate

Three additional numeric features deserve attention because their first and third quartiles are both zero.

| Column | Minimum | Median | Maximum | IQR |
|---|---:|---:|---:|---:|
| Number of Dependents | 0 | 0 | 9 | 0 |
| Total Refunds | 0 | 0 | 49.79 | 0 |
| Total Extra Data Charges | 0 | 0 | 150 | 0 |

With an IQR of zero, a mechanical application of the IQR rule could classify every positive observation as an outlier.

### Number of Dependents

There are 5,416 customers with zero dependents and 1,627 with at least one.

**Recommendation — Keep the counts.**

- Validate against the `Dependents` indicator.
- Investigate unusually large household counts if necessary.
- Optionally test grouped categories such as `0`, `1`, `2`, and `3+`.

### Total Refunds

**Recommendation — Keep zeros and positive amounts.**

Zero refunds are meaningful observations. Consider deriving:

```text
has_refund = 1 if total_refunds > 0 else 0
```

Refund activity may indicate billing issues or customer dissatisfaction. Confirm that refunds were recorded before the prediction cutoff.

### Total Extra Data Charges

There are 6,315 customers with zero extra charges and 728 with positive charges ranging from $10 to $150.

**Recommendation — Keep all valid charges.**

Consider deriving:

```text
has_extra_data_charges = 1 if total_extra_data_charges > 0 else 0
```

Unexpected charges may be relevant to churn prediction.

---

# 4. Numeric features with no detected IQR outliers

The following important numeric variables have no observations outside their respective IQR bounds.

| Feature | Minimum | Maximum | Recommendation |
|---|---:|---:|---|
| Age | 19 | 80 | Keep |
| Tenure in Months | 1 | 72 | Keep |
| Monthly Charge | 18.25 | 118.75 | Keep |
| Total Charges | 18.80 | 8,684.80 | Keep |
| Avg Monthly Long Distance Charges | 0 | 49.99 | Keep |
| Latitude | 32.56 | 41.96 | Keep if useful |
| Longitude | −124.30 | −114.19 | Keep if useful |

The CSV tenure column also contains zero-month customers. Those should be handled through the source reconciliation policy discussed previously.

# 5. Recommended preprocessing strategy for F1

The appropriate treatment also depends on the classifier.

| Treatment | Logistic regression / SVM | Random Forest / XGBoost / CatBoost |
|---|---|---|
| Remove legitimate outliers | No | No |
| Log-transform skewed monetary features | Consider | Usually unnecessary |
| Scale numeric features | Yes, consider RobustScaler | Usually unnecessary |
| Encode structural missing categories | Yes | Yes |
| Cap extreme values automatically | No | No |
| Remove confirmed erroneous values | Correct or impute | Correct or impute |

Because the objective is positive-class F1, compare preprocessing alternatives using identical stratified validation folds. Fit any learned imputation, scaling or clipping parameters exclusively on training folds.

In particular, check whether flagged observations contain a disproportionate number of churners before considering their removal. The available profiles establish the outlier counts, but do not establish their class-specific churn rates or verify the proposed financial consistency equations.

# 6. Final cleaning decisions

| Issue | Final recommended action |
|---|---|
| Missing Churn Category | Drop feature |
| Missing Churn Reason | Drop feature |
| Missing Offer | Explicit `No Offer Recorded` category |
| Missing Internet Type | Conditional `No Internet` category |
| Missing CSV TotalCharges | Use XLSX numeric field |
| Low Satisfaction Score | Preserve valid ratings, exclude pending leakage check |
| High referral counts | Keep |
| High download usage | Keep |
| High long-distance charges | Keep and validate |
| High population | Keep, optionally log-transform |
| High total revenue | Keep and validate |
| Positive refunds | Keep |
| Positive extra data charges | Keep |
| Large dependent counts | Keep and validate |

**Expected outcome after applying these recommendations**

- **7,043 customers retained**
- **1,869 positive churn examples retained**
- **Zero unresolved missing values in the consolidated baseline predictors**
- **Zero customers removed solely because of statistical outliers**
- **Original churn prevalence preserved at 26.54%**

For this dataset, careful feature engineering and leakage prevention are more important than aggressive outlier removal.