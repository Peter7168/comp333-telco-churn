"""Score an LLM's direct churn predictions against our models on the same test set.

The LLM's file needs two columns: row_id and churn (1 = leaves, 0 = stays).
Run: python -m src.score_llm prompts/07_direct_prediction/claude/predictions.csv claude
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src import lake
from src.config import TABLES, TARGET
from src.experiments import FINAL, prepare_fold, split_dev_test, stage_recipes
from src.llm_inputs import ANSWERS
from src.train import best_model_name
from dataclasses import replace


def model_f1(df, recipe):
    train, test = split_dev_test(df)
    pipe, X_tr, y_tr, X_te, y_te = prepare_fold(train, test, recipe)
    pipe.fit(X_tr, y_tr)
    return f1_score(y_te, pipe.predict(X_te))


def run(pred_path, llm):
    answers = pd.read_csv(ANSWERS)
    pred = pd.read_csv(pred_path)
    pred.columns = [c.strip().lower() for c in pred.columns]
    merged = answers.merge(pred[["row_id", "churn"]], on="row_id", how="left",
                           suffixes=("", "_pred"))
    missing = merged["churn_pred"].isna().sum()
    if missing:
        print(f"warning: {missing} test rows have no prediction; counted as 'stays'")
    merged["churn_pred"] = merged["churn_pred"].fillna(0).astype(int)
    tn, fp, fn, tp = confusion_matrix(merged[TARGET], merged["churn_pred"]).ravel()
    llm_f1 = f1_score(merged[TARGET], merged["churn_pred"])

    df = lake.read("silver", "customers_integrated")
    baseline = model_f1(df, dict(stage_recipes())["1. raw source 1"])
    final = model_f1(df, replace(FINAL, model=best_model_name()))

    row = {"llm": llm, "test_rows": len(merged), "missing_predictions": int(missing),
           "llm_f1": round(llm_f1, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
           "baseline_model_f1": round(baseline, 4), "final_model_f1": round(final, 4)}
    out = TABLES / "llm_vs_pipeline.csv"
    table = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if not table.empty:
        table = table[table["llm"] != llm]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "llm")
