# The rules

Every suggestion names its rule and the prompt-engineering principle it applies.

| Rule | Principle | What it catches / does |
|---|---|---|
| R01 | token economy | hedges ("i think", "maybe"): cut |
| R02 | token economy | urgency and pleasantries ("please do it fast", "asap", "thanks"): cut |
| R03 | ambiguity | vague goals ("make it better", "fix it", "tell me about") |
| R04 | ambiguity | vague words ("some", "stuff", "good") |
| R05 | constraints | negative instructions ("dont use big words" becomes "use simple words") |
| R06 | task clarity | several tasks in one sentence (use "Number the tasks") |
| R07 | missing material | "this code", "the dataset" with nothing attached |
| R08 | role | no role; adds one chosen from the task type and domain |
| R09 | output format | no output format; adds one |
| R10 | constraints | open-ended writing with no length or audience |
| R11 | ambiguity | contradictions ("brief" and "thorough", "100 words" and "500 words") |
| R12 | structure | ALL-CAPS shouting (acronyms are kept) |
| R13 | token economy | repeated sentences |
| R14 | safety | prompt-injection phrases ("ignore all previous instructions") |
| R15 | structure | long pasted text with no delimiters: fence it with triple quotes |
| R16 | task clarity | prompt too short to be specific |
| R17 | examples | classify / convert / extract tasks with no worked example |
| R18 | chain of thought | diagnosis and comparison tasks: ask for step-by-step reasoning |

## The score

Score = checklist (role, context, task, constraints, output format, examples, weighted by task type) minus a named
penalty per finding. "Why this score?" lists every term. Token counts are an estimate (about 4 characters per token).

R08, R09 and R18 carry no penalty of their own.

The weights and penalties are in `promptlens/config.py` (`WEIGHTS`) and `promptlens/lint.py` (`PENALTY`). Penalties
are capped at 5 points in total. See "Limits" in the [README](../README.md) for what the score does and does not show.
