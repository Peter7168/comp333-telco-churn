# Testing: what we decided

Both LLMs gave a similar checklist and we ran it on our final model:

- Test F1 0.699, and a bootstrap 95% interval of 0.66 to 0.73
- Cross-validation F1 0.694, close to the test score
- A model trained on shuffled labels gets 0.32, so ours is learning something real
- Predicting "churn" for everyone gets 0.42
- No customer is in both the training and test sets, and no leaky column reaches the model

The interval is about 0.035 wide on each side. That's why we treat the small changes in our
improvement table as noise and don't claim them as gains.

Claude said its own 0.72 was "trustworthy", but that number had the contract leak in it, so we
didn't use it.
