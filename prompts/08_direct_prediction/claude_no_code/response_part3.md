I saved predictions for all 469 test customers to `predictions.csv`, with columns `row_id,churn`. I predicted 123 of them as churners (1), about 26%, and the other 346 as staying (0). I wrote and ran no code; everything below comes from reading the two files and reasoning by hand.

I couldn't test the predictions, because the test file has no answers. The churn rates below are my own rough counts from reading the 400 training rows, so treat them as estimates. On data like this, simple rules usually get about 75–80% right; mine probably land near that, but I can't confirm it.

## What drives churn in the training data

- **Contract type matters most.** Customers on one-year or two-year contracts almost never left. Nearly all churn was on month-to-month contracts.
- **Internet type comes next.** Month-to-month fiber-optic customers left most often. DSL customers left less often, and customers with no internet rarely left.
- **New customers leave more.** Among month-to-month fiber customers, roughly 75% left in their first year and about 65% in months 13–24. After 24 months it fell to roughly 25–30%.
- **Referrals protect against churn.** Month-to-month customers with short tenure and 2 or more referrals almost all stayed, even on fiber.
- **Some weaker signals push toward churn:** paying by electronic check, being a senior, and having neither online security nor tech support. Having both online security and tech support was protective.
- **Some columns didn't help:** gender, city, zip code, latitude/longitude and population showed no useful pattern.

## The rules I applied to each test row

1. A one-year or two-year contract gives **0**.
2. Month-to-month with no internet gives **0**.
3. Month-to-month with fiber gives **1** if tenure is 24 months or less, unless the customer has 2 or more referrals, or has both online security and tech support. Anything else is **0**, including all fiber customers over 24 months.
4. Month-to-month with DSL:
   - Tenure of 12 months or less gives **1**, with the same exceptions as rule 3.
   - Tenure of 13–24 months gives **1** only if they pay by electronic check and have fewer than 2 referrals.
   - A senior paying by electronic check, with fewer than 2 referrals and no dependents, gives **1** up to 48 months.
   - Everything else is **0**.

## Where I expect errors

- **Long-tenure fiber customers on month-to-month.** In training, about 25–30% of them still left, and I predicted 0 for all of them.
- **One-year and two-year contracts.** A few long-contract fiber customers who pay by electronic check did churn in training, and the rules can't catch them.
- **Short-tenure customers with 2 or more referrals.** I followed the referral rule strictly, so a few new seniors on fiber are predicted 0 even though they look risky.
