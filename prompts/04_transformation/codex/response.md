For this churn classification problem, I recommend **binary encoding for Yes/No variables, one-hot encoding for nominal categories, and selective scaling and log transformation for numerical features**, depending on the classifier.

Since we have 7,043 customers, mixed data types and a positive-class F1 objective, I would use **CatBoost as the primary candidate**, alongside XGBoost and logistic regression as benchmarks.

# 1. Encoding categorical variables

## 1.1 Binary encoding (0/1)

Use binary encoding for columns with two possible states.

| Column | Encoding |
|---|---|
| `Gender` | Female = 0, Male = 1 |
| `Under 30` | No = 0, Yes = 1 |
| `Senior Citizen` | No = 0, Yes = 1 |
| `Married` | No = 0, Yes = 1 |
| `Dependents` | No = 0, Yes = 1 |
| `Referred a Friend` | No = 0, Yes = 1 |
| `Phone Service` | No = 0, Yes = 1 |
| `Multiple Lines` | No = 0, Yes = 1 |
| `Internet Service` | No = 0, Yes = 1 |
| `Online Security` | No = 0, Yes = 1 |
| `Online Backup` | No = 0, Yes = 1 |
| `Device Protection Plan` | No = 0, Yes = 1 |
| `Premium Tech Support` | No = 0, Yes = 1 |
| `Streaming TV` | No = 0, Yes = 1 |
| `Streaming Movies` | No = 0, Yes = 1 |
| `Streaming Music` | No = 0, Yes = 1 |
| `Unlimited Data` | No = 0, Yes = 1 |
| `Paperless Billing` | No = 0, Yes = 1 |
| `Churn Value` | 0 = Stayed/Joined, 1 = Churned (target) |

**Why?** Binary encoding preserves all information in a single column without unnecessarily increasing dimensionality.

For the CSV service variables, map `No internet service` and `No phone service` to 0 while retaining the separate service availability indicators.

Binary features generally do not require scaling.

---

## 1.2 One-hot encoding

Use one-hot encoding for categorical variables without a reliable numerical ordering.

| Column | Categories | Recommended encoding |
|---|---:|---|
| `Offer` | 6, including missing category | One-hot |
| `Internet Type` | 4, including No Internet | One-hot |
| `Contract` | 3 | One-hot |
| `Payment Method` (XLSX) | 3 | One-hot |
| `PaymentMethod` (CSV) | 4 | One-hot |
| `InternetService` (CSV) | 3 | One-hot |
| `Contract` (CSV) | 3 | One-hot |

The additional CSV versions are included if we retain the conflicting features from both sources for model comparison.

### Example — Internet Type

| Internet Type | DSL | Fiber Optic | Cable | No Internet |
|---|---:|---:|---:|---:|
| DSL | 1 | 0 | 0 | 0 |
| Fiber Optic | 0 | 1 | 0 | 0 |
| Cable | 0 | 0 | 1 | 0 |
| No Internet | 0 | 0 | 0 | 1 |

This avoids introducing an artificial numerical relationship between different internet technologies.

For logistic regression, consider dropping one reference category per feature. For tree-based classifiers, retaining all categories is generally fine.

### Special case — Contract

Contract has a natural duration ordering.

| Contract | Optional ordinal encoding |
|---|---:|
| Month-to-Month | 0 |
| One Year | 1 |
| Two Year | 2 |

Although ordinal encoding is reasonable, **I would start with one-hot encoding** because the difference in churn risk between monthly and annual contracts may be much larger than the difference between annual and two-year contracts.

For CatBoost, pass these categories directly to the model using its native categorical feature support.

---

## 1.3 Ordinal encoding

| Column | Treatment |
|---|---|
| `Satisfaction Score` | Preserve existing 1–5 ordering, only if confirmed available before churn |
| `Contract` | Optional ordinal alternative for testing |

Avoid using arbitrary label encoding for `Offer`, `Internet Type` or `Payment Method`.

For example, assigning Offer A = 1 through Offer E = 5 would imply an ordering that is unsupported by the available data.

---

## 1.4 High-cardinality categorical variables

The profiling identified two particularly high-cardinality geographical features.

| Column | Unique values | Recommended treatment |
|---|---:|---|
| `City` | 1,106 | Exclude from baseline or use native CatBoost encoding |
| `Zip Code` | 1,626 | Exclude from baseline or use native CatBoost encoding |
| `Customer ID` | 7,043 | Exclude entirely from predictors |

One-hot encoding City and ZIP Code would generate up to 2,732 additional columns for only 7,043 customers.

This increases sparsity and the risk of overfitting.

### Recommended geographical representation

Start with:

- `Latitude`
- `Longitude`
- `Population`

Then test whether including City or ZIP Code improves validation F1.

If using a model without native categorical support, alternatives include:

- **Frequency encoding** — replace each category with its training-set frequency.
- **Smoothed target encoding** — replace each category with a regularized estimate of its churn probability.

Target encoding must be performed out-of-fold within the training data to prevent target leakage.

# 2. Scaling numerical variables

Scaling depends heavily on the machine learning algorithm.

For logistic regression, SVM, KNN and neural networks, scaling is important. For decision trees, Random Forest, XGBoost and CatBoost, scaling is generally unnecessary.

## 2.1 StandardScaler

Standardization transforms each feature to approximately zero mean and unit variance.

\[
z=\frac{x-\mu}{\sigma}
\]

I would use it for the following features when training logistic regression or another scale-sensitive model.

| Column | Observed range | Recommended scaling |
|---|---:|---|
| `Age` | 19–80 | StandardScaler |
| `Tenure in Months` | 1–72 | StandardScaler |
| `Monthly Charge` | 18.25–118.75 | StandardScaler |
| `Avg Monthly Long Distance Charges` | 0–49.99 | StandardScaler |
| `Avg Monthly GB Download` | 0–85 | StandardScaler |
| `Latitude` | 32.56–41.96 | StandardScaler |
| `Longitude` | −124.30 to −114.19 | StandardScaler |
| `Number of Dependents` | 0–9 | StandardScaler |
| `Number of Referrals` | 0–11 | StandardScaler |

**Why?** These features have different measurement units and ranges. Standardization prevents large numerical magnitudes from disproportionately affecting regularization and distance calculations.

---

## 2.2 RobustScaler

Robust scaling uses the median and interquartile range.

\[
x_{\text{scaled}}=\frac{x-\text{median}}{Q_3-Q_1}
\]

It is useful for continuous features with substantial skew or extreme values.

| Column | IQR outliers | Recommended treatment |
|---|---:|---|
| `Total Long Distance Charges` | 196 | Consider RobustScaler |
| `Total Revenue` | 21 | Consider RobustScaler |
| `Population` | 57 | Consider RobustScaler |
| `Avg Monthly GB Download` | 362 | Optional RobustScaler |

I would compare robust scaling against log transformation followed by standardization for these features.

**Avoid RobustScaler as the default for zero-IQR features**, including `Total Refunds`, `Total Extra Data Charges` and `Number of Dependents`. Their quartiles are concentrated at zero, so the IQR provides little useful scaling information.

---

## 2.3 MinMaxScaler

Min-max normalization transforms values to a predefined range, typically 0–1.

\[
x_{\text{normalized}}=\frac{x-x_{\min}}{x_{\max}-x_{\min}}
\]

I would reserve this mainly for experiments with neural networks or KNN.

| Feature | Suitable for MinMaxScaler? |
|---|---|
| Age | Yes |
| Tenure | Yes |
| Monthly Charge | Yes |
| Number of Referrals | Yes |
| Satisfaction Score | Yes, if eligible |
| Total Revenue | Less suitable due to extreme values |
| Population | Less suitable due to extreme values |

For this dataset, StandardScaler would be my default for scale-sensitive classifiers.

# 3. Normalization and skewness correction

Several financial features have long right tails. Their distributions may benefit from logarithmic transformation.

## 3.1 Log transformation

Use:

\[
x'=\log(1+x)
\]

Adding 1 allows zero-valued observations to remain valid.

| Column | Recommended transformation | Reason |
|---|---|---|
| `Total Charges` | `log1p` | Cumulative billing amount |
| `Total Revenue` | `log1p` | Large cumulative monetary values |
| `Total Long Distance Charges` | `log1p` | Long right tail |
| `Total Refunds` | `log1p` + binary indicator | Many zeros |
| `Total Extra Data Charges` | `log1p` + binary indicator | Many zeros |
| `Population` | `log1p` | Geographic population differences |
| `Avg Monthly GB Download` | Optional `log1p` | Heavy-usage customers |

For scale-sensitive models, apply StandardScaler after the log transformation.

### Example

| Original charge | Log1p transformed |
|---:|---:|
| 0 | 0.00 |
| 10 | 2.40 |
| 100 | 4.62 |
| 1,000 | 6.91 |
| 10,000 | 9.21 |

This reduces the influence of extreme magnitudes while preserving the ordering of observations.

For tree-based models, I would initially retain the original numerical values.

## 3.2 Zero-heavy numerical variables

Two particularly useful feature engineering opportunities are refunds and extra data charges.

| Original column | Additional binary feature |
|---|---|
| `Total Refunds` | `has_refund` |
| `Total Extra Data Charges` | `has_extra_data_charges` |

For example:

```python
df["has_refund"] = (df["total_refunds"] > 0).astype(int)

df["has_extra_data_charges"] = (
    df["total_extra_data_charges"] > 0
).astype(int)
```

This allows the model to learn separately whether an event happened and how large the amount was.

## 3.3 Avoid row-wise normalization

I would not use L1 or L2 row normalization across the entire customer table.

Each customer has meaningful absolute values for tenure, monthly charges, usage and revenue. Row-wise normalization would change these magnitudes based on unrelated features and make their interpretation more difficult.

# 4. Columns to exclude before preprocessing

The following columns should be excluded from the baseline feature matrix.

| Column | Reason |
|---|---|
| `Customer ID` | Unique identifier |
| `ID` from population table | Lookup identifier |
| `Count` | Constant |
| `Quarter` | Constant |
| `Country` | Constant |
| `State` | Constant |
| `Lat Long` | Redundant with latitude and longitude |
| `Churn` | Duplicate target |
| `Churn Label` | Duplicate target |
| `Customer Status` | Target leakage |
| `Churn Category` | Target leakage |
| `Churn Reason` | Target leakage |
| `Churn Score` | Existing predictive score |
| `CLTV` | Exclude pending calculation and timing verification |
| `Satisfaction Score` | Exclude pending timing verification |
| Identical duplicate source columns | Redundancy |

Keep `Churn Value` separately as the target variable \(y\).

# 5. Complete preprocessing recommendation

The following is the configuration I would actually start with.

| Feature group | Logistic Regression | XGBoost | CatBoost |
|---|---|---|---|
| Binary variables | 0/1 | 0/1 | 0/1 |
| Offer | One-hot | One-hot | Native categorical |
| Internet Type | One-hot | One-hot | Native categorical |
| Contract | One-hot | One-hot | Native categorical |
| Payment Method | One-hot | One-hot | Native categorical |
| City and ZIP Code | Exclude initially | Exclude initially | Test native categorical |
| Age | StandardScaler | Original | Original |
| Tenure | StandardScaler | Original | Original |
| Monthly Charge | StandardScaler | Original | Original |
| Average usage | StandardScaler | Original | Original |
| Dependents and referrals | StandardScaler | Original | Original |
| Total Charges | Log1p + StandardScaler | Original | Original |
| Total Revenue | Log1p + StandardScaler | Original | Original |
| Long Distance Charges | Log1p + StandardScaler | Original | Original |
| Refunds | Log1p + indicator + scaling | Original + indicator | Original + indicator |
| Extra Data Charges | Log1p + indicator + scaling | Original + indicator | Original + indicator |
| Population | Log1p + StandardScaler | Original | Original |
| Latitude and Longitude | StandardScaler | Original | Original |

For the binary indicators created alongside monetary features, leave the indicators unscaled.

# 6. Recommended preprocessing pipeline

```text
Integrated dataset (7,043 customers)
             │
             ▼
Remove leakage and redundant columns
             │
             ▼
Resolve structural missing values
             │
             ▼
Stratified train/test split
             │
             ▼
       Training data
             │
       ┌─────┴──────────┐
       ▼                ▼
   Logistic         Tree-based
   Regression         models
       │                │
   Binary 0/1       Binary 0/1
   One-hot          Native / One-hot
   Log1p            Original numeric
   StandardScaler   No scaling
       │                │
       └─────┬──────────┘
             ▼
  Stratified cross-validation
             │
             ▼
   Optimize threshold for F1
             │
             ▼
    Final held-out evaluation
```

Fit all data-dependent preprocessing operations exclusively within the training folds, including scaling, frequency encoding, target encoding and learned imputation.

# 7. Special considerations for maximizing F1

The dataset has the following class distribution.

| Class | Customers | Percentage |
|---|---:|---:|
| Non-churn | 5,174 | 73.46% |
| Churn | 1,869 | 26.54% |

I would also test:

- **Class weighting** — compare unweighted training against a positive-class weight of approximately 2.77.
- **Stratified five-fold cross-validation** — preserve class proportions.
- **Decision threshold optimization** — maximize F1 using out-of-fold predicted probabilities instead of automatically using 0.5.
- **Feature selection** — compare retaining and removing redundant or conflicting source features.

The optimization metric should explicitly be:

\[
F1_{\text{churn}=1}
=\frac{2\times Precision\times Recall}{Precision+Recall}
\]

## Final recommendation

| Decision | My recommendation |
|---|---|
| Primary classifier | CatBoost |
| Benchmark classifiers | XGBoost and logistic regression |
| Binary encoding | 0/1 |
| Nominal encoding | Native CatBoost or one-hot |
| High-cardinality encoding | Exclude initially, then test native encoding |
| Numerical scaling | StandardScaler for scale-sensitive models |
| Skewness correction | Selective log1p transformation |
| Tree-based scaling | None |
| Outlier removal | None automatically |
| Row-wise normalization | None |
| Evaluation | Positive-class F1 with threshold tuning |

**I would start with CatBoost using native categorical encoding and unscaled numerical features.** This provides a relatively simple baseline suited to the mixed feature types in this dataset. The recommended preprocessing choices are based on the observed data profiles and classifier properties. Their actual F1 performance still needs to be established through validation.