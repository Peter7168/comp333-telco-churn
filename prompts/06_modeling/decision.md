# Modeling: what we decided

Claude recommended HistGradientBoosting with tuned settings and a tuned cutoff, and reported
F1 around 0.72. Codex recommended CatBoost.

We tried Claude's settings on our data and they didn't help: 0.699 with the default model,
0.699 with its settings, 0.695 with the tuned cutoff. Its 0.72 came from its own data table,
which used the Cognos contract column (the leak from the integration stage).

CatBoost isn't installed in our setup so we didn't test it. HistGradientBoosting is the same
kind of model and it also came out best in our own comparison of 4 models, so we kept it with
the default settings.
