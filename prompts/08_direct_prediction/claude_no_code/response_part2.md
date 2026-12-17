I saved predictions for all 470 test customers to `predictions.csv`, with the columns `row_id,churn`. I predicted churn (1) for 134 of them, about 28.5%, which is close to the churn rate I saw in the training sample. I wrote no code and ran nothing: I read both files and scored each customer by hand. That means the scores could contain arithmetic or copying mistakes, and I didn't measure how accurate the rule is.

## How I made the predictions

**1. Reading the 400 training customers.** I went through all 400 rows and compared the customers who left with those who stayed. These patterns stood out:

- **Contract type mattered most.** Almost every customer who left was on a month-to-month contract. Two-year customers almost never left, and one-year customers rarely did.
- **Fiber optic internet** customers left much more often than DSL customers. Customers with no internet service hardly ever left.
- **Length of time as a customer (tenure) mattered.** Most customers who left had been with the company less than a year, and many for only 1 to 3 months. Long-time customers usually stayed. The exception was fiber customers on month-to-month contracts who paid by electronic check.
- **Paying by electronic check** and **paperless billing** came up more often among customers who left.
- **Senior citizens** (65 and over) left more often.
- **Customers who stayed** often had dependents (`number_of_dependents` above 0), had referred two or more friends, or had online security or tech support.
- Columns like city, ZIP code, coordinates, population and gender didn't show any clear link to churn.

**2. A points score built from those patterns.** For each customer I added up:

| Feature | Points |
|---|---|
| Contract: month-to-month / one year / two year | +3 / 0 / −2 |
| Internet: fiber / DSL / none | +2 / +0.5 / −2 |
| Tenure: 3 months or less / 4–12 / 13–24 / 25–48 / 49 or more | +2.5 / +1.5 / +0.5 / 0 / −1 |
| Pays by electronic check | +1 |
| Paperless billing | +0.5 |
| Senior citizen | +1 |
| Has dependents | −2.5 |
| Referred 2 or more friends | −1.5 |
| Has online security | −0.5 |
| Has tech support | −0.5 |

**3. The cutoff.** A customer is predicted to churn if their score is **5.5 or higher**. I chose this cutoff by checking it by hand against many training rows. A few things follow from it:

- No two-year customer and no customer without internet on a one-year or two-year contract can reach 5.5, so they are all predicted 0. A one-year customer could reach it in theory, but none in the test file did.
- Customers without internet on a month-to-month contract who have been there 3 months or less could only reach the cutoff if they are also seniors or pay by electronic check with paperless billing. None did, so they were all predicted 0. This matches the training data, where only about 4 of 18 such customers left.
- Customers on a month-to-month fiber plan who are new, pay by electronic check, or are seniors usually score above the cutoff.

**4. Where it can be wrong.** The rule doesn't catch customers on one-year contracts who still leave, such as some senior fiber customers paying by electronic check. Long-time DSL customers on month-to-month contracts were a mixed group in training, so some of those predictions will be wrong too. A few customers with 0 months of tenure and a blank `total_charges` were predicted 0, because none of the three such customers in the training sample left.
