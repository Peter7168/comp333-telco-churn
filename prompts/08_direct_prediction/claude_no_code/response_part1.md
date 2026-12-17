I saved the predictions to `predictions.csv`. It has the header `row_id,churn` and one row for each of the 470 test customers, TE00000 to TE00469. I predicted 132 churners (1) and 338 stayers (0), which is about 28%. The training sample's churn rate looked similar when I read through it.

I didn't write or run any code. I read both CSV files, worked out a scoring rule by looking at the 400 training customers, and then scored each test row myself.

**What drives churn in the training data**
1. **Contract type** matters most. Almost every churner was on a month-to-month contract. Two-year customers almost never left (one exception), and one-year customers rarely did.
2. **Tenure.** New customers, especially in their first year, left much more often. Customers with more than about 4 years almost always stayed.
3. **Internet type.** Fiber-optic customers churned the most and DSL customers less. Customers with no internet service hardly ever churned, even on monthly contracts.
4. **Payment and billing.** Paying by electronic check and having paperless billing both went with more churn.
5. **No add-on services.** Customers with neither online security nor tech support churned more.
6. **Referrals and dependents.** Customers who had referred 2 or more friends, or who had dependents, mostly stayed.
7. **Age.** Older customers (65+) churned a bit more.

**The scoring rule I applied to each test row**

| Factor | Points |
|---|---|
| Contract | Month-to-month +2, one year 0, two year −2 |
| Internet | Fiber +1.5, DSL 0, none −1.5 |
| Tenure (months) | 6 or less +2, 7–12 +1.5, 13–24 +0.5, 25–48 0, over 48 −1 |
| Electronic check | +1 |
| Paperless billing | +0.5 |
| Has internet but no online security and no tech support | +0.5 |
| 2 or more referrals | −2 |
| 1 or more dependents | −1.5 |
| Age 65 or older | +0.5 |

A customer with **4.5 points or more is predicted to churn (1)**. Everyone else is predicted to stay (0). In practice:
- Customers with no internet can't reach 4.5, so they were all predicted to stay.
- Two-year customers can't reach it either. One-year customers could in theory, but none in the test set did.
- So every predicted churner is a month-to-month internet customer, mostly on fiber, usually new, often paying by electronic check.

**Limitations**
- When I checked the rule against training rows, it got most of them right. But I didn't count the exact accuracy, because that would mean scoring all 400 rows.
- I scored each row by hand, so a few scores may have small mistakes.
- The rule is least reliable for month-to-month fiber customers with 1 to 3 years of tenure. In the training data those were close to a coin flip.
- It also can't spot unusual churners, such as long-tenure customers on one-year contracts. A few of those did leave in the training data.
- I didn't use city, zip code, location, gender or the different charge totals. In the training sample they didn't separate churners from stayers well.
