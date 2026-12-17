I’ll inspect the eight files, check which keys uniquely identify customers, and measure disagreements before recommending how to combine them.

## 1. Join the two sources horizontally

**Build one table with 7,043 rows, one per customer.** The two IBM sources describe the same customers, so stacking them vertically would duplicate observations and potentially introduce train/test leakage.

I checked all eight files using Python-based data profiling and join comparisons. The customer IDs match perfectly across all seven customer-level files.

| File | Rows | Join key | Relationship |
|---|---:|---|---|
| `account_billing.csv` | 7,043 | `customerID` | 1:1 |
| `customer_profiles.csv` | 7,043 | `customerID` | 1:1 |
| `service_subscriptions.csv` | 7,043 | `customerID` | 1:1 |
| `Telco_customer_churn_demographics.xlsx` | 7,043 | `Customer ID` | 1:1 |
| `Telco_customer_churn_location.xlsx` | 7,043 | `Customer ID` | 1:1 |
| `Telco_customer_churn_services.xlsx` | 7,043 | `Customer ID` | 1:1 |
| `Telco_customer_churn_status.xlsx` | 7,043 | `Customer ID` | 1:1 |
| `Telco_customer_churn_population.xlsx` | 1,671 | `Zip Code` | Many-to-one |

Rename both customer identifiers to `customer_id`. Use the status table as the base and left-join the remaining customer tables, then join population through the location table.

**Verified join results**

- 7,043 unique customers.
- Zero missing or duplicate customer IDs.
- Zero unmatched customers across sources.
- All 1,626 customer ZIP codes have a population match.
- The final join preserves exactly 7,043 rows.

The population file's `ID` is unrelated to the customer identifier.

## 2. Map overlapping columns

I recommend using the XLSX source as the primary schema because it contains richer demographic, service, geographic and financial information. Preserve the CSV versions of genuinely conflicting variables until model validation.

### Demographics

| CSV column | XLSX column | Recommended output | Treatment |
|---|---|---|---|
| `gender` | `Gender` | `gender` | Identical |
| `SeniorCitizen` | `Senior Citizen` | `senior_citizen` | Convert Yes/No to 1/0 and verify |
| `Partner` | `Married` | `married` | Identical values |
| `Dependents` | `Dependents` | `dependents` | Resolve conflicts |
| `tenure` | `Tenure in Months` | `tenure_months` | Resolve conflicts |

### Services

| CSV column | XLSX column | Recommended output |
|---|---|---|
| `PhoneService` | `Phone Service` | `phone_service` |
| `MultipleLines` | `Multiple Lines` | `multiple_lines` |
| `InternetService` | `Internet Service` | `internet_service` (binary) |
| `InternetService` | `Internet Type` | `internet_type` (categorical) |
| `OnlineSecurity` | `Online Security` | `online_security` |
| `OnlineBackup` | `Online Backup` | `online_backup` |
| `DeviceProtection` | `Device Protection Plan` | `device_protection` |
| `TechSupport` | `Premium Tech Support` | `tech_support` |
| `StreamingTV` | `Streaming TV` | `streaming_tv` |
| `StreamingMovies` | `Streaming Movies` | `streaming_movies` |

The CSV source encodes service availability differently. Normalize it as follows.

| Original CSV value | Canonical value |
|---|---|
| `Yes` | 1 |
| `No` | 0 |
| `No internet service` | 0 |
| `No phone service` | 0 |

Retain the separate phone and internet availability indicators so that the model can distinguish customers without internet access from customers who declined an optional service.

### Billing and target

| CSV column | XLSX column | Recommended output |
|---|---|---|
| `Contract` | `Contract` | `contract` |
| `PaperlessBilling` | `Paperless Billing` | `paperless_billing` |
| `PaymentMethod` | `Payment Method` | `payment_method` |
| `MonthlyCharges` | `Monthly Charge` | `monthly_charges` |
| `TotalCharges` | `Total Charges` | `total_charges` |
| `Churn` | `Churn Label`, `Churn Value` | `churn` |

## 3. Handle disagreements between sources

This is the most important integration decision. The two sources contain genuine differences beyond naming and formatting.

### Actual discrepancies found

| Variable | Disagreements | % of customers | Interpretation |
|---|---:|---:|---|
| Gender | 0 | 0% | Identical |
| Partner / Married | 0 | 0% | Identical |
| Phone service | 0 | 0% | Identical |
| Paperless billing | 0 | 0% | Identical |
| Monthly charges | 0 | 0% | Identical |
| Churn label | 0 | 0% | Identical |
| Tenure | 11 | 0.16% | Different recorded tenure |
| Contract | 265 | 3.76% | Different contract assignments |
| Dependents | 551 | 7.82% | Different demographic information |
| Multiple lines | 682 | 9.68% | Different service encoding |
| Each internet add-on | 1,526 | 21.67% | Different service encoding |
| Internet type | 2,356 | 33.45% | Different categories and missing-value encoding |
| Payment method | 6,658 | 94.53% | Different category definitions and assignments |

These comparisons normalize capitalization and whitespace. They precede semantic recoding, so some counts represent encoding differences rather than genuine contradictions.

`TotalCharges` also requires numeric conversion before meaningful comparison. The CSV stores it as text and has 11 missing values, while the XLSX column is numeric and complete.

### Recommended resolution rules

| Variable | Recommended decision | Reason |
|---|---|---|
| Identical columns | Keep one copy | Avoid redundant features |
| Senior citizen | Convert to binary, verify row-level agreement | Both sources have identical category totals |
| Dependents | Prefer XLSX as the baseline | Can be checked against `Number of Dependents` |
| Tenure | Prefer XLSX as the baseline | Complete positive tenure values |
| Total charges | Prefer XLSX | Numeric and complete |
| Contract | Retain both versions initially | Genuine differences may affect churn prediction |
| Internet type | Retain both versions initially | XLSX introduces an additional Cable category |
| Payment method | Retain both versions initially | CSV preserves Electronic check and automatic payment distinctions |
| Service add-ons | Normalize to binary | Preserve availability separately |
| Churn | Keep one binary target | Both text labels agree for every customer |

**Do not automatically assume the XLSX source is correct whenever values disagree.** The files alone do not establish which source is authoritative. XLSX precedence is a proposed baseline that should be validated.

For example, the payment method distributions differ substantially.

| CSV payment method | Customers | XLSX payment method | Customers |
|---|---:|---|---:|
| Electronic check | 2,365 | Bank Withdrawal | 3,909 |
| Mailed check | 1,612 | Mailed Check | 385 |
| Bank transfer (automatic) | 1,544 | Credit Card | 2,749 |
| Credit card (automatic) | 1,522 | | |

A simple category rename would lose information and introduce questionable mappings.

Keep these columns separately during experimentation:

```text
payment_method_csv
payment_method_xlsx
contract_csv
contract_xlsx
internet_type_csv
internet_type_xlsx
dependents_csv
dependents_xlsx
tenure_csv
tenure_xlsx
```

Maintain disagreement indicators in the integration audit. Only use them as predictive features if both sources will be available at prediction time and their discrepancies are stable.

## 4. Keep the additional XLSX features

The richer IBM source provides several potentially useful predictors unavailable in the CSV files.

| Feature group | Additional columns |
|---|---|
| Demographics | Age, Under 30, Number of Dependents |
| Geography | City, Zip Code, Latitude, Longitude, Population |
| Referrals | Referred a Friend, Number of Referrals |
| Commercial | Offer |
| Usage | Avg Monthly GB Download, Avg Monthly Long Distance Charges |
| Services | Streaming Music, Unlimited Data |
| Financial | Total Refunds, Total Extra Data Charges, Total Long Distance Charges, Total Revenue |

Retain these in the integrated dataset, subject to confirming that they were available before the prediction cutoff.

Remove constant and redundant fields such as `Count`, `Quarter`, and the combined `Lat Long` string when latitude and longitude are already retained.

## 5. Prevent target leakage

The status XLSX file contains information that could produce an artificially high F1 score.

| Column | Decision |
|---|---|
| `Churn Value` | **Use as target** |
| `Churn Label` | Exclude from predictors |
| `Churn` | Exclude from predictors |
| `Customer Status` | Exclude — directly reveals outcome |
| `Churn Category` | Exclude — post-churn information |
| `Churn Reason` | Exclude — post-churn information |
| `Churn Score` | Exclude — existing predictive score |
| `Satisfaction Score` | Exclude until collection timing is established |
| `CLTV` | Exclude until calculation and timing are established |
| `customer_id` | Keep for identification only |

The target distribution is:

| Churn | Customers | Percentage |
|---|---:|---:|
| 0 | 5,174 | 73.46% |
| 1 | 1,869 | 26.54% |
| **Total** | **7,043** | **100%** |

The CSV `Churn` and XLSX `Churn Label` agree on all 7,043 records. The numeric `Churn Value` also has matching class totals.

## 6. Choose the conflict policy using F1

Since the objective is **F1 for churn = 1**, I would compare four integration strategies using the same stratified validation folds.

| Experiment | Features | Purpose |
|---|---|---|
| A | CSV features only | Original baseline |
| B | XLSX features only, leakage removed | Richer-source baseline |
| C | Integrated features with XLSX precedence | Clean consolidated dataset |
| D | Integrated features with both versions of conflicting fields | Test whether source differences add predictive value |

Use stratified five-fold cross-validation, fit preprocessing within each fold, and tune the classification threshold using validation predictions to maximize positive-class F1. Reserve an untouched test set for final evaluation.

Select the simplest integration strategy that delivers consistently strong validation F1.

## Final recommendation

Build a **7,043-row customer master table** using `customer_id`, enrich it with population using `zip_code`, standardize equivalent columns, retain genuinely conflicting source values for evaluation, and create one binary `churn` target.

My recommended starting point is **Experiment D**, with Experiment C as the simpler alternative. The join and discrepancy counts above have been verified against the attached files. Which conflict policy achieves the highest F1 remains an empirical question that requires model validation.