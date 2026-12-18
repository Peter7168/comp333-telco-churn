# Data discovery: what we decided

Claude's profile of the 8 files matched ours: 7,043 customers in every file, 3,877 blank offers,
1,526 blank internet types, 11 blank total charges, 1,869 churners. We didn't change anything.

Two things we hadn't noticed: the "Lat Long" text column has small glitches (we already use the
separate latitude and longitude columns), and the 454 "Joined" customers are all 3 months or
newer.

We only asked Claude this question. Codex profiled the files at the start of its integration
answer and its counts match.
