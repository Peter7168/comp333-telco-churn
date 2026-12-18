# Cross-critique: what we found

We gave Claude Codex's answers for integration and modeling and asked it to critique them.

On integration, Claude changed its mind. Its first answer was to take the Cognos values. After
reading Codex's "keep both versions" plan, it rechecked the conflicting customers and said to
use source 1 for every shared column. That's the rule we had already picked by testing, so the
two LLMs arguing ended up where we did.

On modeling, Claude found a real bug in Codex's CatBoost code (it never tells CatBoost which
columns are categories) and said Codex was tuning too many things for 5,600 rows. It didn't
change our model.

Did using two LLMs help? Yes, mainly at integration. Each one alone gave us a rule that let the
leak in. Comparing them showed us both mistakes.
