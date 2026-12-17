# Cross-critique: one LLM reviews the other

Claude Opus 5.5 was given Codex's full answers for the two stages where the LLMs disagreed most
(integration and modeling) and asked to critique them. The reverse direction (Codex critiques
Claude) goes in `codex/` when it is run.

## Integration: the critique changed Claude's own answer
- In its first answer (`02_data_integration/claude/`), Claude chose the Cognos value for
  conflicting columns.
- Reviewing Codex's "keep both versions" plan, Claude measured the conflict groups again
  (contract 0% churn, fiber→cable 100%, dependents no→yes 100%) and **reversed itself**: use the
  source 1 (CSV) value for every shared column, no second copies, no disagreement flags. It also
  showed that picking the integration rule by F1 rewards the leak.
- That is the rule our pipeline already uses. Two LLMs arguing reached the same conclusion we
  reached by testing, and the critique gives a second, independent check of it.
- It also confirmed our open point: Cognos `number_of_dependents` and `internet_type` carry the
  same kind of label-tied edits (see `02_data_integration/decision.md`).

## Modeling: useful corrections, no change to our model
Claude found a real bug in Codex's CatBoost example (no `cat_features`, so the main reason for
choosing CatBoost is lost), an inconsistent validation design, and too many settings tuned on
5,600 rows. It asked for the all-churn baseline (F1 0.42) and a bootstrap interval on the test
F1. We already report both (`07_testing/decision.md`).

## Did using two LLMs help?
Yes, at integration. Each LLM alone gave a rule that would have let the leak in (Claude: take
Cognos; Codex: keep both and let F1 decide, test F1 0.732). Putting one against the other
exposed both flaws and produced the rule we use. For cleaning, transformation and feature
selection they mostly agreed, and agreement alone did not settle anything: we still measured
each choice.
