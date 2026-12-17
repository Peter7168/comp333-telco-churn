# Stage 0: Data discovery

## What Claude recommended
A per-file profile, a list of quality problems (text `TotalCharges` with 11 hidden blanks,
inconsistent labels between sources, structural blanks in `Offer` and `Internet Type`,
constant and duplicate columns, conflicts between the two sources) and a list of 6 leaky
columns. Verdict: the data is enough for a churn classifier.

## How we validated it
We compared every count with our own profiling (`results/tables/dataset_stats.csv`,
`null_report.csv`, `integration_conflicts.csv`): 7,043 customers in every customer file,
1,671 zip codes in the population file, 3,877 blank `offer`, 1,526 blank `internet_type`,
11 blank `total_charges`, 1,869 churners. All matched.

## What we changed
Nothing. The profile agreed with ours. Two points were new to us and are now in our notes:
the `Lat Long` text column has small glitches (we already use the numeric latitude and
longitude), and the 454 "Joined" customers all have tenure of 3 months or less.

## Codex
This question was not part of the Codex run, so stage 0 has Claude's answer only. Codex did
profile the files at the start of its integration answer (`02_data_integration/codex/`), and
its counts match Claude's and ours (7,043 customers in every customer file, 1,671 zip codes,
1,626 used, all keys matched).
