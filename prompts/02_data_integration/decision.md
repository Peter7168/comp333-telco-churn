# Stage 1: Data integration

## What Claude recommended
Join on the customer ID (population on zip code), with `validate="1:1"` checks. Use the
**Cognos source as the base**: when the two sources disagree on a shared column (contract,
dependents, tenure, payment method), take the Cognos value. Don't add "sources disagree" flags.

## Where we agreed
Same join keys, same 1:1 checks, same rule to settle conflicts per column (not per row),
same list of leaky columns to exclude.

## Where the LLM was wrong, and what we did instead
**The conflict rule.** Claude itself measured that the 265 customers whose contract differs
between the sources have a churn rate of **0%**, and warned that such edits are tied to the
label. It still recommended taking the Cognos contract.

How we checked it (`src/final_pipeline.py`, HistGradientBoosting, same split):

| Contract taken from | CV F1 (dev) | Test F1 |
|---|---|---|
| Source 1 (ours) | 0.694 | 0.699 |
| Cognos (LLM) | 0.728 | 0.730 |

The LLM's choice scores 0.03 higher, but the gain comes from those 265 rows: in Cognos they
were moved to 1- and 2-year contracts and every one of them stayed. That is the label leaking
into a feature, not a better pipeline. We kept **source 1 as the authority** for every shared
column and use source 2 only for the columns source 1 does not have.

**Tenure of the 11 brand-new customers.** Claude said to take Cognos (tenure 10). Source 1
says tenure 0 and no bill yet, and Cognos' own total charge is exactly 10 × the monthly charge,
which looks generated. We kept tenure 0 and fill the blank total charge with 0. Measured
difference: none (CV F1 0.679 vs 0.678, `results/tables/exp_nulls.csv`, constant vs cross_source).

## Open point for the team
Two columns we do take from Cognos, `internet_type` (61 "Cable" customers who are fiber in
source 1 all churn) and `number_of_dependents` (34 customers all churn), show the same kind of
label-tied edit. Dropping both lowers CV F1 from 0.694 to 0.670.
