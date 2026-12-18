# Data integration: what we decided

Both LLMs agreed on the joins (customer ID for everything, zip code for population) and we
used that.

The disagreement was what to do when the two sources give different values for the same
customer. Claude said take the Cognos value. Codex said keep both versions and let F1 pick.

We tested both on the contract column:

| Contract taken from | Test F1 |
|---|---|
| Source 1 only (what we use) | 0.699 |
| Cognos (Claude) | 0.730 |
| Both versions (Codex) | 0.732 |

Their options score higher, but we didn't take them. The 265 customers whose contract is
different in Cognos all stayed, every single one. A real customer wouldn't come with that kind
of hint, so the extra F1 is just the answer leaking into the data. We kept source 1 for every
shared column.

For the 11 brand-new customers, Claude wanted Cognos' tenure of 10. Source 1 says 0 and they
have no bill yet, and Cognos' total charge is exactly 10 times the monthly charge, which looks
made up. We kept 0. It made no difference to F1 anyway.

One thing we're still not fully happy with: two columns we take from Cognos,
`internet_type` and `number_of_dependents`, show the same kind of pattern on a few customers
(61 and 34). Dropping them costs about 0.02 F1. We kept them and we mention it as a limit.
