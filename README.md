# Telco Customer Churn: an LLM-assisted pipeline

**COMP 333 · Team 8 (Stats and Furious)**
Mohammed Al-Nabulsi, Samer Hasna, Marc El Haddad, Mehran Bordbar, Peter Samaha, Boudy Joe Samaha

We predict whether a telecom customer will cancel their service (**binary classification**,
target `churn`), using two IBM data sources about the same 7,043 customers.
**Metric: binary F1 for churn = 1**, used for every comparison.

**LLMs used:** Claude Opus 5.5 (Anthropic) and ChatGPT (OpenAI, version in `prompts/`)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Peter7168/comp333-telco-churn/blob/main/notebooks/COMP333_Final_Pipeline.ipynb)

Colab: https://colab.research.google.com/github/Peter7168/comp333-telco-churn/blob/main/notebooks/COMP333_Final_Pipeline.ipynb

## Repository

| Path | Contents |
|---|---|
| `slides.pdf` | Presentation slides |
| `notebooks/` | The final Colab notebook (only the final pipeline) |
| `prompts/` | Every prompt and full LLM response, by stage and by LLM, plus what we decided (`decision.md`) |
| `results/` | Improvement table (`results/tables/improvement_table.csv`), LLM comparison (`llm_vs_pipeline.csv`) and all experiment tables |
| `data/raw/` | The 8 source files (3 CSV + 5 Excel) |
| `src/` | Pipeline code, one file per step |
| `tests/` | Automated checks, run on GitHub on every push |
| `dashboard/` | Streamlit dashboard |

## Improvement over the baseline

Same model at every step (HistGradientBoosting). CV F1 is 5-fold cross-validation on the 80%
development set, used for decisions; test F1 is the locked 20% test set (1,409 customers).

| Step | CV F1 | Delta | Test F1 | Delta |
|---|---|---|---|---|
| Baseline (integrated data, no preparation) | 0.691 | | 0.699 | |
| Cleaning | 0.699 | +0.008 | 0.680 | −0.019 |
| Transformation | 0.694 | +0.003 | 0.694 | −0.005 |
| Feature selection | 0.694 | +0.003 | 0.699 | +0.000 |

## Pipeline vs. direct LLM prediction (same 1,409 test customers)

| Predictor | Test F1 |
|---|---|
| Our final pipeline | 0.699 |
| Claude Opus 5.5, direct prediction (wrote its own code) | 0.666 |
| Claude Opus 5.5, direct prediction (no code, by hand) | 0.616 |

## How to run

**Colab:** click the badge above, then **Runtime → Run all**.

**Locally** (Python 3.11+):

```bash
git clone https://github.com/Peter7168/comp333-telco-churn.git
cd comp333-telco-churn
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.ingest && python -m src.integrate     # build the integrated table
python -m src.final_pipeline                        # improvement table
python -m src.score_llm prompts/08_direct_prediction/claude/predictions.csv claude
```

`python -m src.pipeline` runs every experiment from the earlier phase (about 6 minutes).

## Data sources

* IBM Telco Customer Churn (CSV): https://github.com/IBM/telco-customer-churn-on-icp4d
* IBM Cognos Analytics 11.1.3 Telco customer churn module (Excel):
  https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113
