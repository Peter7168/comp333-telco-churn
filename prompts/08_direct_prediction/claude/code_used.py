"""Churn prediction: train on train_with_churn.csv, predict test_without_churn.csv.
Run from /home/claude/claude_side/predict/ ."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

train = pd.read_csv("train_with_churn.csv")
test = pd.read_csv("test_without_churn.csv")

# ---------- quick EDA ----------
print("train", train.shape, "test", test.shape)
print("churn rate:", train.churn.mean().round(3))
print("missing (train):\n", train.isna().sum()[train.isna().sum() > 0])
for c in ["contract", "internet_type", "offer", "payment_method"]:
    print(train.groupby(c, dropna=False).churn.agg(["mean", "size"]))


# ---------- cleaning / features ----------
def prep(df):
    df = df.copy()
    # missing 'offer' = no offer; missing 'internet_type' = no internet
    df["offer"] = df["offer"].fillna("None")
    df["internet_type"] = df["internet_type"].fillna("None")
    # missing total_charges are new customers (tenure 0) -> 0
    df["total_charges"] = df["total_charges"].fillna(0)
    # simple engineered features
    df["n_addon_services"] = (df[["online_security", "online_backup", "device_protection",
                                  "tech_support", "streaming_tv", "streaming_movies"]] == "Yes").sum(axis=1)
    df["charges_per_month_hist"] = df["total_charges"] / df["tenure"].replace(0, 1)
    df["is_new"] = (df["tenure"] <= 6).astype(int)
    return df


train_p, test_p = prep(train), prep(test)
y = train_p["churn"].values

# Dropped: row_id (identifier), city / zip_code (too many levels, ~1100 cities),
# latitude/longitude/population kept as numeric location info.
drop = ["row_id", "churn", "city", "zip_code"]
features = [c for c in train_p.columns if c not in drop]
cat_cols = [c for c in features if train_p[c].dtype == object or str(train_p[c].dtype) in ("str", "string")]
num_cols = [c for c in features if c not in cat_cols]
print("categorical:", cat_cols)
print("numeric:", num_cols)

X, X_test = train_p[features], test_p[features]

pre_lin = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
pre_tree = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

models = {
    "logreg": Pipeline([("pre", pre_lin), ("m", LogisticRegression(max_iter=3000, C=0.5))]),
    "random_forest": Pipeline([("pre", pre_tree), ("m", RandomForestClassifier(
        n_estimators=500, min_samples_leaf=3, random_state=0, n_jobs=-1))]),
    "hist_gb": Pipeline([("pre", pre_tree), ("m", HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0, random_state=0))]),
}

# ---------- 5-fold stratified cross-validation ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = {}
for name, model in models.items():
    p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    oof[name] = p
    print(f"{name:14s} AUC={roc_auc_score(y, p):.4f}  acc@0.5={accuracy_score(y, p >= 0.5):.4f}  "
          f"F1@0.5={f1_score(y, p >= 0.5):.4f}")

ens = np.mean([oof[k] for k in models], axis=0)
print(f"{'ensemble':14s} AUC={roc_auc_score(y, ens):.4f}  acc@0.5={accuracy_score(y, ens >= 0.5):.4f}  "
      f"F1@0.5={f1_score(y, ens >= 0.5):.4f}")
for t in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55]:
    print(f"  threshold {t}: acc={accuracy_score(y, ens >= t):.4f} F1={f1_score(y, ens >= t):.4f}")

# ---------- fit on all training data, predict test ----------
probs = np.mean([m.fit(X, y).predict_proba(X_test)[:, 1] for m in models.values()], axis=0)
THRESH = 0.5
out = pd.DataFrame({"row_id": test["row_id"], "churn": (probs >= THRESH).astype(int)})
out.to_csv("predictions.csv", index=False)
print("wrote predictions.csv", out.shape, "predicted churn rate:", out.churn.mean().round(3))

# feature importance (logistic regression coefficients) for the explanation
lr = models["logreg"]
names = lr.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(lr.named_steps["m"].coef_[0], index=names).sort_values()
print("most churn-reducing:\n", coefs.head(10))
print("most churn-increasing:\n", coefs.tail(10))
