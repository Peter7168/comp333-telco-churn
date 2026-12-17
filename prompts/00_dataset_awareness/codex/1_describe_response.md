Yes. The **IBM Telco Customer Churn dataset** is a widely used benchmark dataset for binary classification, customer retention analysis, and predictive modeling.

| Attribute | Description |
|---|---|
| **Dataset name** | IBM Telco Customer Churn |
| **Rows** | 7,043 |
| **Columns** | 21 |
| **Predictor variables** | 19 (excluding customer ID and target) |
| **Identifier** | `customerID` |
| **Target column** | `Churn` |
| **Target values** | `Yes` / `No` |
| **Churn rate** | 26.54% |
| **Missing values** | 11 blank entries in `TotalCharges` |
| **Original source** | IBM Watson Analytics sample data |
| **Filename** | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |

### Target distribution

| Churn | Customers | Percentage |
|---|---:|---:|
| No (retained) | 5,174 | 73.46% |
| Yes (churned) | 1,869 | 26.54% |
| **Total** | **7,043** | **100%** |

The target indicates whether a customer left the company within the last month.

### Features

The dataset contains four main categories of customer information.

- **Demographics** — Gender, senior citizen status, partner, and dependents.
- **Account information** — Tenure, contract type, paperless billing, and payment method.
- **Subscribed services** — Phone service, multiple lines, internet service, online security, online backup, device protection, technical support, streaming TV, and streaming movies.
- **Financial information** — Monthly charges and total charges.

### Origin and availability

The dataset was originally published by **IBM** as a sample dataset for its Watson Analytics platform. It represents a fictional telecommunications company and is intended for demonstrating customer churn analytics.

It is commonly available through:

- [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [IBM GitHub – Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d)

**Note:** These statistics refer to the classic 21-column version. IBM has also published an expanded version containing additional geographic, customer satisfaction, and churn-related information.