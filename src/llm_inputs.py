"""Make the files we give an LLM for the direct-prediction test.

The LLM gets the training rows with the churn column, and the locked test rows
without it. Customer IDs are replaced by a row number so the LLM cannot look a
customer up from memory. The test answers stay in results/ and are never uploaded.

Run: python -m src.llm_inputs
"""
from pathlib import Path

from src import lake
from src.config import LEAKY_COLUMNS, ROOT, TABLES, TARGET
from src.experiments import split_dev_test

OUT = ROOT / "prompts" / "07_direct_prediction" / "llm_inputs"
ANSWERS = TABLES / "llm_test_answers.csv"
DROP = ["customer_id", "tenure_s2", "total_charges_s2"] + LEAKY_COLUMNS


def run():
    df = lake.read("silver", "customers_integrated")
    train, test = split_dev_test(df)
    train = train.drop(columns=DROP).reset_index(drop=True)
    test = test.drop(columns=DROP).reset_index(drop=True)
    train.insert(0, "row_id", [f"TR{i:05d}" for i in range(len(train))])
    test.insert(0, "row_id", [f"TE{i:05d}" for i in range(len(test))])

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train_with_churn.csv", index=False)
    test.drop(columns=[TARGET]).to_csv(OUT / "test_without_churn.csv", index=False)
    test[["row_id", TARGET]].to_csv(ANSWERS, index=False)
    print(f"train: {train.shape}, test: {test.shape}, churn rate {train[TARGET].mean():.3f}")
    print(f"files in {OUT.relative_to(ROOT)}, answers in {ANSWERS.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
