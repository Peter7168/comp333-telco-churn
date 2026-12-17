I’ll check the status fields and overlapping predictors for signs of leakage, then separate the features we can use now from those that need a timing check.

For this churn classifier, I would divide the features into four groups:

1. **Keep** — relevant predictors available before churn.
2. **Drop** — target leakage, identifiers, constants and unnecessary duplicates.
3. **Create** — engineered features representing customer behavior, loyalty, spending and service engagement.
4. **Investigate** — potentially useful features whose availability or reliability needs verification.

The most important finding is that **several columns in the IBM status file can cause serious target leakage**, potentially making the model appear much more accurate than it would be in production.

# 1. Target leakage analysis

Target leakage occurs when a model receives information during training that would not be available when making a real prediction.

## 1.1 Definite target leakage

| Column | Risk | Recommendation | Reason |
|---|---|---|---|
| `Churn Value` | Target | Keep as **y only** | Binary outcome we want to predict |
| `Churn` | Critical | Drop from X | Duplicate target |
| `Churn Label` | Critical | Drop from X | Duplicate target |
| `Customer Status` | Critical | Drop | Explicitly identifies churned customers |
| `Churn Category` | Critical | Drop | Describes why the customer churned |
| `Churn Reason` | Critical | Drop | Information collected about the churn event |

The data confirms several concerning relationships.

| Observation | Count |
|---|---:|
| Customers with churn = 1 | 1,869 |
| Customers with status = Churned | 1,869 |
| Customers with a recorded Churn Reason | 1,869 |
| Customers with a recorded Churn Category | 1,869 |
| Customers with churn = 0 | 5,174 |
| Missing Churn Reason | 5,174 |
| Missing Churn Category | 5,174 |
| Disagreements between CSV Churn and XLSX Churn Label | 0 |

Even creating a feature such as `has_churn_reason` could reveal the outcome. Exclude these columns **before imputation, encoding and feature engineering**.

## 1.2 Potential target leakage

| Column | Risk | Recommendation |
|---|---|---|
| `Churn Score` | Very high | Exclude |
| `Satisfaction Score` | Very high | Exclude from baseline |
| `CLTV` | High | Exclude from baseline |
| `Total Refunds` | Medium | Verify timing |
| `Total Revenue` | Medium | Verify timing and calculation |
| `Tenure in Months` | Medium | Confirm measurement date |
| `Offer` | Medium | Confirm offer occurred before prediction |
| `Total Charges` | Medium | Confirm billing cutoff |

### Churn Score

This is an existing churn risk score. Including it could cause our classifier to depend on another model whose training data and calculation methodology are unknown.

I would exclude it entirely from the initial model.

### Satisfaction Score

Potentially an excellent predictor, but its usefulness depends on when it was collected.

- A satisfaction survey completed before the prediction date is potentially valid.
- A cancellation survey completed after the customer decided to leave is leakage.

I would exclude it until its collection timing is established.

### CLTV (Customer Lifetime Value)

CLTV could contain assumptions about future retention, customer lifespan or future revenue.

Without knowing its calculation methodology, we cannot establish whether it incorporates future information.

### Temporal leakage across the dataset

Both the services and status files contain only Q3 observations. There is no separate historical snapshot establishing that all features were measured before the outcome.

For a prospective churn model, we ideally want:

```text
Customer information          Prediction          Future outcome
available through June 30     July 1               July–September
───────────────────────────────│───────────────────────────────
          Features             │          Churn target
```

The available files support a cross-sectional classification experiment. Their suitability for forecasting future churn requires additional timing information.

---

# 2. Features to keep

## 2.1 Demographic features

| Feature | Decision | Reason |
|---|---|---|
| `Age` | Keep | Customer lifecycle and demographic differences |
| `Gender` | Keep for evaluation | Test predictive contribution and fairness |
| `Under 30` | Drop initially | Derived from Age |
| `Senior Citizen` | Drop initially | Likely redundant with Age |
| `Married` | Keep | Household characteristics |
| `Dependents` | Drop initially if consistent with count | Redundant with Number of Dependents |
| `Number of Dependents` | Keep | More detailed household information |

For tree-based models, Age can capture nonlinear relationships without manually introducing age thresholds.

I would also evaluate model performance with and without demographic attributes, particularly Age and Gender, and check subgroup performance before operational use.

## 2.2 Customer relationship and loyalty

| Feature | Decision | Reason |
|---|---|---|
| `Tenure in Months` | Keep | Measures customer relationship duration |
| `Contract` | Keep | Represents contractual commitment |
| `Number of Referrals` | Keep | Potential loyalty and engagement indicator |
| `Referred a Friend` | Drop if redundant | Can potentially be derived from referral count |
| `Offer` | Keep after timing verification | Promotional activity |

These are among the features I would prioritize for evaluation because of their plausible relationship with customer retention.

## 2.3 Service subscription features

| Feature | Decision | Reason |
|---|---|---|
| `Phone Service` | Keep | Basic service relationship |
| `Multiple Lines` | Keep | Service complexity |
| `Internet Service` | Keep initially | Service availability |
| `Internet Type` | Keep | Technology and service differences |
| `Online Security` | Keep | Additional service engagement |
| `Online Backup` | Keep | Additional service engagement |
| `Device Protection Plan` | Keep | Additional service engagement |
| `Premium Tech Support` | Keep | Support availability |
| `Streaming TV` | Keep | Entertainment usage |
| `Streaming Movies` | Keep | Entertainment usage |
| `Streaming Music` | Keep | Entertainment usage |
| `Unlimited Data` | Keep | Data plan characteristics |
| `Avg Monthly GB Download` | Keep | Actual service usage |

Once `Internet Type` includes a `No Internet` category, the separate `Internet Service` flag may become redundant. Test removing it.

## 2.4 Billing and financial features

| Feature | Decision | Reason |
|---|---|---|
| `Payment Method` | Keep | Payment behavior and automation |
| `Paperless Billing` | Keep | Billing preferences |
| `Monthly Charge` | Keep | Current price exposure |
| `Total Charges` | Keep initially | Historical spending |
| `Avg Monthly Long Distance Charges` | Keep | Usage and spending behavior |
| `Total Long Distance Charges` | Test removal | Potentially redundant with tenure and monthly average |
| `Total Refunds` | Conditional keep | Possible customer dissatisfaction |
| `Total Extra Data Charges` | Keep if available before cutoff | Potential bill shock |
| `Total Revenue` | Test removal | Potentially redundant financial aggregate |

For logistic regression, I would be especially careful about multicollinearity between tenure, monthly charges, cumulative charges and revenue.

For tree-based models, compare validation performance with and without redundant financial aggregates.

## 2.5 Geographic features

| Feature | Decision | Reason |
|---|---|---|
| `Country` | Drop | Constant |
| `State` | Drop | Constant |
| `City` | Drop initially | 1,106 unique categories |
| `Zip Code` | Drop initially | 1,626 unique categories |
| `Lat Long` | Drop | Redundant combined representation |
| `Latitude` | Keep for testing | Geographic variation |
| `Longitude` | Keep for testing | Geographic variation |
| `Population` | Keep | Market size and geographic context |

City and ZIP Code may contain useful information, but they introduce considerable overfitting risk with only 7,043 customers.

---

# 3. Features to drop

Here is the consolidated exclusion list for the baseline model.

| Category | Columns |
|---|---|
| Identifiers | `Customer ID`, `customerID`, population `ID` |
| Constants | All `Count` columns, `Quarter`, `Country`, `State` |
| Direct leakage | `Churn`, `Churn Label`, `Customer Status`, `Churn Category`, `Churn Reason` |
| Potential leakage | `Churn Score`, `Satisfaction Score`, `CLTV` |
| Redundant demographic features | `Under 30`, `Senior Citizen` |
| Redundant geographic features | `Lat Long` |
| High-cardinality features | `City`, `Zip Code` |
| Duplicate source columns | Identical CSV/XLSX fields after reconciliation |

Keep customer identifiers separately for reporting, auditing and matching predictions back to customers.

# 4. Handling conflicting features from the two IBM sources

There is an additional risk specific to this dataset. The two sources contain conflicting values for some customer characteristics, and those differences may themselves be associated with churn.

For example, I checked the relationship between the two versions of `Dependents` and the churn label.

| Dependents source | Customers with dependents | Churners among them | Churn rate |
|---|---:|---:|---:|
| CSV | 2,110 | 326 | 15.45% |
| XLSX | 1,627 | 106 | 6.52% |

The XLSX version has a substantially stronger apparent relationship with churn.

That does not establish leakage, but it warrants investigation into how the two datasets were produced. The differences might reflect changed definitions, data corrections or synthetic modifications.

My recommendation is:

| Conflicting feature | Baseline choice | Alternative to evaluate |
|---|---|---|
| Dependents | XLSX Number of Dependents | CSV Dependents |
| Tenure | XLSX Tenure in Months | CSV tenure |
| Contract | XLSX Contract | CSV Contract |
| Payment Method | CSV PaymentMethod | XLSX Payment Method |
| Internet Type | XLSX Internet Type | CSV InternetService |
| Total Charges | XLSX Total Charges | Cleaned CSV TotalCharges |

I would initially exclude source disagreement indicators from the production-oriented baseline. They could allow the model to learn artifacts of the integration process.

Compare the versions through controlled experiments before deciding whether to retain both.

---

# 5. New features to create

Feature engineering should focus on plausible reasons why customers leave.

## 5.1 Customer loyalty features

| New feature | Calculation | Rationale |
|---|---|---|
| `is_new_customer` | Tenure ≤ 6 months | Early customer lifecycle |
| `is_long_term_customer` | Tenure ≥ 36 months | Established relationship |
| `is_month_to_month` | Contract = Month-to-Month | Low contractual commitment |
| `has_referrals` | Number of Referrals > 0 | Customer advocacy |
| `referrals_per_year` | Referrals × 12 / max(Tenure, 1) | Loyalty adjusted for tenure |

The proposed tenure thresholds are starting hypotheses for validation.

### Optional tenure groups

| Tenure | Group |
|---|---|
| 0–6 months | New |
| 7–12 months | Early |
| 13–24 months | Developing |
| 25–48 months | Established |
| 49+ months | Long-term |

Retain the original continuous tenure feature as well when testing these groups.

## 5.2 Service engagement features

### A. Number of subscribed add-on services

```python
addon_columns = [
    "online_security",
    "online_backup",
    "device_protection_plan",
    "premium_tech_support",
    "streaming_tv",
    "streaming_movies",
    "streaming_music",
    "unlimited_data"
]

df["addon_count"] = df[addon_columns].sum(axis=1)
```

Customers with many subscribed services may face greater switching costs.

### B. Protection service count

\[
\text{protection_count}=
\text{Online Security}+
\text{Online Backup}+
\text{Device Protection}+
\text{Premium Tech Support}
\]

Range: 0–4.

### C. Streaming service count

\[
\text{streaming_count}=
\text{Streaming TV}+
\text{Streaming Movies}+
\text{Streaming Music}
\]

Range: 0–3.

### D. Additional service features

| Feature | Calculation |
|---|---|
| `has_bundle` | Phone Service = 1 and Internet Service = 1 |
| `internet_without_support` | Internet Service = 1 and Premium Tech Support = 0 |
| `internet_without_security` | Internet Service = 1 and Online Security = 0 |
| `internet_without_addons` | Internet Service = 1 and addon_count = 0 |

These features capture combinations of services that individual binary columns may not express efficiently.

## 5.3 Financial features

### A. Historical average monthly spending

\[
\text{avg_historical_charge}=
\frac{\text{Total Charges}}{\max(\text{Tenure},1)}
\]

This makes cumulative spending more comparable across customers with different tenures.

### B. Current versus historical charge difference

\[
\text{charge_gap}=
\text{Monthly Charge}-\text{avg_historical_charge}
\]

A positive difference may indicate that current charges exceed historical average spending. It should not be interpreted as a confirmed price increase without billing history.

### C. Additional financial features

| New feature | Calculation | Purpose |
|---|---|---|
| `has_refund` | Total Refunds > 0 | Refund activity |
| `has_extra_data_charges` | Total Extra Data Charges > 0 | Unexpected charges |
| `refund_ratio` | Total Refunds / max(Total Charges, 1) | Relative refund magnitude |
| `extra_data_cost_per_month` | Extra Data Charges / max(Tenure, 1) | Monthly overage burden |
| `monthly_revenue` | Total Revenue / max(Tenure, 1) | Tenure-adjusted value |
| `charge_per_service` | Monthly Charge / max(Number of subscribed services, 1) | Approximate service value |

Create these only when their underlying billing information is available before the prediction date.

## 5.4 Payment behavior features

The CSV payment method is particularly useful because it distinguishes automatic payment methods from electronic checks.

| New feature | Calculation |
|---|---|
| `automatic_payment` | Bank transfer (automatic) or Credit card (automatic) |
| `electronic_check` | PaymentMethod = Electronic check |
| `manual_payment` | Electronic check or Mailed check |
| `paperless_manual_payment` | Paperless Billing = 1 and manual_payment = 1 |

These features may capture differences in payment convenience and customer commitment.

## 5.5 Interaction features

Interactions can help identify customers who exhibit combinations of potential risk factors.

| New feature | Calculation |
|---|---|
| `new_monthly_customer` | Tenure ≤ 6 and Month-to-Month |
| `monthly_charge_exposure` | Monthly Charge × is_month_to_month |
| `fiber_without_support` | Fiber Optic and no Premium Tech Support |
| `fiber_without_security` | Fiber Optic and no Online Security |
| `overage_without_unlimited` | Extra Data Charges > 0 and Unlimited Data = 0 |
| `usage_without_unlimited` | Avg Monthly GB Download × (1 − Unlimited Data) |

These are especially useful candidates for logistic regression. CatBoost and XGBoost can learn many interactions automatically.

---

# 6. Which features should we prioritize?

Based on their business relevance, these would be my initial priorities for testing.

| Priority | Feature | Expected relevance |
|---:|---|---|
| 1 | Contract | Customer commitment |
| 2 | Tenure in Months | Customer lifecycle |
| 3 | Monthly Charge | Price sensitivity |
| 4 | Number of Referrals | Customer loyalty |
| 5 | Payment Method | Payment behavior |
| 6 | Internet Type | Service experience |
| 7 | Premium Tech Support | Support availability |
| 8 | Online Security | Service engagement |
| 9 | Number of Dependents | Household characteristics |
| 10 | Offer | Promotional activity |
| 11 | Add-on count | Switching costs |
| 12 | Charge gap | Current versus historical spending |
| 13 | Automatic payment | Payment convenience |
| 14 | New monthly customer | Combined lifecycle and commitment |
| 15 | Total Extra Data Charges | Unexpected billing |

These are hypotheses based on feature meaning, **not measured feature importance rankings**.

# 7. How to select the final features

I would compare five feature sets using the same stratified cross-validation folds.

| Experiment | Feature set | Objective |
|---|---|---|
| A | Cleaned original CSV features | Establish a benchmark |
| B | Cleaned integrated features | Measure the benefit of integration |
| C | Integrated + engineered features | Measure the benefit of feature engineering |
| D | Reduced feature set | Remove unnecessary/redundant features |
| E | Alternative source versions | Evaluate conflicting IBM fields |

For each experiment:

1. Train CatBoost, XGBoost and logistic regression.
2. Optimize the classification threshold using training-fold predictions.
3. Evaluate positive-class F1 on held-out folds.
4. Calculate permutation importance on validation data.
5. Perform feature ablation by removing individual feature groups and measuring the change in F1.
6. Choose the most compact feature set that delivers consistently strong performance.

Perform feature selection inside the validation procedure to avoid leaking information from the test set.

# 8. Final recommendation

I would begin with the following baseline feature set, subject to the prediction-time checks above.

| Feature group | Selected features |
|---|---|
| Demographics | Age, Gender, Married, Number of Dependents |
| Loyalty | Tenure, Number of Referrals, Contract, Offer |
| Services | Phone Service, Multiple Lines, Internet Type, Online Security, Online Backup, Device Protection, Premium Tech Support, Streaming TV, Streaming Movies, Streaming Music, Unlimited Data |
| Usage | Avg Monthly GB Download, Avg Monthly Long Distance Charges |
| Billing | Payment Method, Paperless Billing, Monthly Charge, Total Charges, Total Refunds, Total Extra Data Charges |
| Geography | Latitude, Longitude, Population |
| Engineered | Add-on Count, Protection Count, Streaming Count, Automatic Payment, Charge Gap, Has Refund, Has Extra Data Charges, New Monthly Customer |
| Target | Churn Value |

This gives us **30 original predictors and 8 engineered predictors**, before categorical encoding.

The three most important safeguards are:

- **Exclude all outcome-derived information and unverified predictive scores.**
- **Verify that features existed before the churn prediction cutoff.**
- **Validate engineered features and conflicting source versions against positive-class F1.**

A leakage-free model with a lower but reproducible F1 score is more useful than a seemingly exceptional model that relies on information obtained after customers have already churned.