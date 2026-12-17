# Question 3: Encoding, scaling and normalization

I built and tested the full preprocessing pipeline in `_scratch/transform.py`. It takes the cleaned 34 input columns from Q2 and turns them into **45 model features**. It runs with no errors, and I scored it with 5-fold stratified cross-validation, F1 for churn = 1.

**The main points:**
- Use **one-hot encoding** for categorical columns and an **ordinal code** for Contract.
- Apply **log1p** to the skewed money and count columns, then a **StandardScaler**.
- Do all of this in one `ColumnTransformer` inside a `Pipeline`, so everything is fitted on the training folds only.
- Scaling is needed for linear and distance-based models and doesn't matter for trees.

---

## 1. Column-by-column plan

| Group | Columns | Encoding / transform | Why |
|---|---|---|---|
| **Yes/No binary (15)** | Gender, Senior Citizen, Married, Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection Plan, Premium Tech Support, Streaming TV, Streaming Movies, Streaming Music, Unlimited Data, Paperless Billing | **Binary 0/1** (`OneHotEncoder(drop='if_binary')`) | Two values need one column. Keeping both 0/1 columns would be redundant and causes perfect collinearity in logistic regression. |
| **Nominal, no order** | Offer (None, A–E), Internet Type (None, DSL, Cable, Fiber Optic), Payment Method (3 levels) | **One-hot**, `handle_unknown='ignore'` | No natural order. Label codes 0..k would invent one (e.g. "Offer E > Offer A"). Few levels (3–6), so no dimensionality problem. Fiber Optic and Offer E are strong churn signals and need their own columns. |
| **Ordinal** | Contract (Month-to-Month < One Year < Two Year) | **Ordinal 0/1/2** (explicit category order) | The levels are ordered by commitment length, and churn falls the same way: 45.8%, 10.7%, 2.5%. One column keeps that order. One-hot also works if you prefer it. |
| **Skewed numeric** | Total Charges, Total Long Distance Charges, Avg Monthly GB Download, Population, Total Refunds, Total Extra Data Charges | **`log1p`, then StandardScaler** | Skew from 0.9 to 4.3 (Q2). The log pulls in long tails so a few large values don't dominate linear or distance models. `log1p` handles the many zeros safely (log1p(0) = 0). |
| **Roughly symmetric numeric** | Age, Tenure in Months, Monthly Charge, Avg Monthly LD Charges, Number of Referrals, Number of Dependents (capped at 3), Latitude, Longitude | **StandardScaler only** | Already near-symmetric, but on very different scales (dependents 0–3 vs charges up to 118). Z-scoring puts them on the same scale. |
| **Engineered flags** | has_refund, has_extra_data (from Q2) | **Pass through (0/1)** | Already 0/1. Scaling binary flags isn't needed. |
| **Excluded** | Customer ID; target `Churn Value`; leakage and redundant columns (Q1) | **Drop** | The ID is not a feature. The target must never be transformed together with the features. |

**Target:** `Churn Value` is already 0/1, so no encoding is needed. Keep it imbalanced (26.5%) and handle that in the model with `class_weight='balanced'` or threshold tuning. Don't change the labels themselves.

---

## 2. Which scaler, and normalization or standardization?

- **Use StandardScaler (z-score)** for logistic regression, SVM, KNN and neural networks. These models are sensitive to feature scale, and regularization (L1/L2) penalises coefficients unfairly if features have different units.
- **Don't use MinMax normalization as the default.** It squeezes everything into 0–1 using the min and max, so one extreme value (e.g. Total Charges 8,684) compresses all other customers into a small range. After log1p either scaler works, but StandardScaler is the safer default. RobustScaler is an option if you skip the log.
- **Don't use row-wise normalization** (`Normalizer`, L2 per row). It is for text and vector data, not tabular customer features with mixed units.
- **Tree models** (Decision Tree, Random Forest, Gradient Boosting) **need no scaling or log.** Splits depend only on the order of values. They still need the categorical encoding.

**Results that confirm this** (5-fold CV, F1 churn = 1):

| Model | No log, no scaling | Scaling only | **log1p + scaling** |
|---|---|---|---|
| Logistic Regression | 0.675 (did not converge) | 0.688 | **0.691** |
| Random Forest | **0.714** | n/a | 0.714 (same) |

Scaling helps logistic regression clearly. Without it, the solver failed to converge after 3,000 iterations. The log adds a small extra gain. For Random Forest the result is exactly the same with or without the transforms, as expected.

---

## 3. Things to avoid

1. **Fit on train only.** Put the `ColumnTransformer` inside a `Pipeline` with the model. Then `cross_val_score` and `GridSearchCV` refit the scaler and encoders in each fold, and the test set never influences the means, standard deviations or category lists.
2. **No target encoding or mean encoding** for these low-level categories. One-hot is enough and has no leakage risk. If you later use Zip Code or City (1,626 and 1,106 levels), use target encoding **only** inside the CV folds.
3. **Don't scale the one-hot or binary columns** for most models. They are already on a 0/1 scale, and leaving them as 0/1 keeps the coefficients easy to read.
4. **Latitude and Longitude:** standard scaling is fine for linear models. Trees can use them raw. Don't one-hot or bin them by city.
5. **Keep the column lists in code** (an `assert` that every column is assigned to exactly one group, as in my script). That way a new or renamed column can't silently get the wrong treatment.

---

## 4. Code skeleton

```python
binary  = ['Gender','Senior Citizen','Married','Phone Service','Multiple Lines','Internet Service',
           'Online Security','Online Backup','Device Protection Plan','Premium Tech Support',
           'Streaming TV','Streaming Movies','Streaming Music','Unlimited Data','Paperless Billing']
nominal = ['Offer','Internet Type','Payment Method']
ordinal = ['Contract']
skewed  = ['Total Charges','Total Long Distance Charges','Avg Monthly GB Download',
           'Population','Total Refunds','Total Extra Data Charges']
plain   = ['Age','Tenure in Months','Monthly Charge','Avg Monthly Long Distance Charges',
           'Number of Dependents','Number of Referrals','Latitude','Longitude']
flags   = ['has_refund','has_extra_data']

pre = ColumnTransformer([
    ('bin',  OneHotEncoder(drop='if_binary'), binary),
    ('nom',  OneHotEncoder(handle_unknown='ignore'), nominal),
    ('ord',  OrdinalEncoder(categories=[['Month-to-Month','One Year','Two Year']]), ordinal),
    ('skew', make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), skewed),
    ('num',  StandardScaler(), plain),
    ('flag', 'passthrough', flags)])

model = Pipeline([('pre', pre),
                  ('clf', LogisticRegression(max_iter=3000, class_weight='balanced'))])
```

For tree models, use the same `pre` but replace the `skew` and `num` steps with `'passthrough'`. That gives a final matrix of **45 features** for 7,043 customers, ready for model selection with F1 on churn = 1.
