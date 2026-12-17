"""The final pipeline the team agreed on, one data preparation step at a time.

Every step is scored with the same metric (binary F1, churn = 1) and the same model:
- 5-fold cross-validation F1 on the 80% development set (used to make decisions),
- F1 on the locked 20% test set (1,409 customers, the same rows the LLMs predicted).

Run: python -m src.final_pipeline
"""
from dataclasses import replace

import pandas as pd
from sklearn.metrics import f1_score

from src import lake
from src.config import TABLES
from src.experiments import Recipe, evaluate, prepare_fold, split_dev_test

MODEL = "hist_gb"

# Baseline: the integrated data as collected. Columns with blanks are left out
# (the model cannot read blanks), outliers kept, no scaling, categories as integer codes.
BASELINE = Recipe(use_source2=True, use_engineered=False, nulls="drop_columns",
                  outliers="keep", normalizer="none", scaler="none", encoder="ordinal",
                  model=MODEL)
# Cleaning: fill the structural blanks, cap outliers at the IQR fences (train fences only).
CLEANING = replace(BASELINE, nulls="constant", outliers="cap_iqr")
# Transformation: Yeo-Johnson on skewed columns, standard scaling, one-hot encoding.
TRANSFORMATION = replace(CLEANING, normalizer="yeo_johnson", scaler="standard",
                         encoder="onehot")
# Feature selection: drop city (1,106 values, 1,090 one-hot columns of noise).
FS_DROP = ["city"]

STEPS = [("baseline", BASELINE, []),
         ("cleaning", CLEANING, []),
         ("transformation", TRANSFORMATION, []),
         ("feature selection", TRANSFORMATION, FS_DROP)]


def load():
    df = lake.read("silver", "customers_integrated")
    dev, test = split_dev_test(df)
    return dev.reset_index(drop=True), test


def test_f1(dev, test, recipe, drop=()):
    pipe, X_tr, y_tr, X_te, y_te = prepare_fold(dev.drop(columns=list(drop)),
                                                test.drop(columns=list(drop)), recipe)
    pipe.fit(X_tr, y_tr)
    return f1_score(y_te, pipe.predict(X_te))


def score_step(dev, test, recipe, drop=()):
    cv = evaluate(dev.drop(columns=list(drop)), recipe)
    return {"cv_f1": cv["f1"], "cv_f1_std": cv["f1_std"], "n_features": cv["n_features"],
            "test_f1": round(test_f1(dev, test, recipe, drop), 4)}


def run():
    dev, test = load()
    rows = []
    for name, recipe, drop in STEPS:
        r = {"step": name, **score_step(dev, test, recipe, drop)}
        rows.append(r)
        print(f"{name:<18} CV F1 {r['cv_f1']:.4f} ± {r['cv_f1_std']:.4f}   "
              f"test F1 {r['test_f1']:.4f}   features {r['n_features']}")
    table = pd.DataFrame(rows)
    base = table.iloc[0]
    table["baseline_cv_f1"] = base["cv_f1"]
    table["delta_cv"] = (table["cv_f1"] - base["cv_f1"]).round(4)
    table["baseline_test_f1"] = base["test_f1"]
    table["delta_test"] = (table["test_f1"] - base["test_f1"]).round(4)
    table.to_csv(TABLES / "improvement_table.csv", index=False)
    return table


if __name__ == "__main__":
    run()
