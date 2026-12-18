# Cleaning: what we decided

We agreed with both LLMs on the blanks. An empty offer means no offer and an empty internet
type means no internet, so we fill them with "None" instead of guessing a value.

Both LLMs said to keep the outliers. We cap them at the IQR limits. We compared the two:
capping was better in cross-validation (0.699 vs 0.692) and worse on the test set (0.680 vs
0.688). Both gaps are smaller than the normal variation between folds, so it really doesn't
matter here. We stuck to our rule of deciding on cross-validation, never on the test set, and
kept the capping.

Claude also warned that IQR flags every non-zero value in mostly-zero columns like refunds. Our
code already skips those columns.
