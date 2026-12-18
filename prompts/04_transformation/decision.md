# Transformation: what we decided

Both LLMs said the same thing: one-hot encode the categories, log + standard scale the skewed
numbers, and don't bother scaling for tree models.

That matches what we measured. Scaling helps logistic regression a lot (0.632 to 0.682) but our
final model is a tree model and its F1 barely moved. We kept the transformation in the pipeline
anyway since it doesn't hurt and the logistic regression comparison needs it.

We used Yeo-Johnson instead of log. It does the same job and also works with negative values.
Both scored about the same in our tests (0.679 vs 0.680).

One-hot encoding the city column created over 1,000 columns, which is what led to the feature
selection step.
