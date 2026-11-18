# PromptLens

A **prompt linter and editor** (DS3202 Prompt Engineering course project). Paste or type a prompt; PromptLens
parses it, runs named rules over it, marks what can be better, explains its score, and can rebuild the prompt with
standard prompt-engineering techniques. **The analysis, the rules, the rewrites and the checks are our own code.**
The only AI is a small model on this laptop that answers prompts so our code can check the answers.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:1.5b      # one-time, ~1 GB: the small local model used by "Test my edits"
python server.py              # open http://127.0.0.1:8600
```
Everything runs offline. No API key, no internet.

## What our code does

| Module | Job |
|---|---|
| `promptlens/lint.py` | **Parser** (sentences, role / task / constraint / format / example labels, pasted data), task-type classifier, **18 rules**, injection check, **explainable score** |
| `promptlens/techniques.py` | **Restructurer** (Role, Context, Task, Constraints, Output format, Examples, Input) and technique buttons: role, few-shot, step-by-step, output format, self-check, fence pasted text, number the tasks |
| `promptlens/compliance.py` | Reads the limits and formats a prompt asks for ("under 50 words", "3 bullets", "JSON", "a table") and **checks whether an answer obeyed them** |
| `promptlens/local.py` | Asks the small local model to answer a prompt. It never analyzes, scores or rewrites anything |
| `server.py`, `static/editor.html` | The editor: marks in the text, hover cards, Accept / Dismiss, side panel, "Why this score?", token counts |

## The rules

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

**Score** = checklist (role, context, task, constraints, output format, examples, weighted by task type) minus a named
penalty per finding. "Why this score?" lists every term. Token counts are an estimate (about 4 characters per token).

## Evidence for the report

```bash
python evaluate.py lint               # no model needed: scores before/after, rule frequencies, Good-vs-Bad check
python evaluate.py offline-test       # small local model answers original vs edited; our code checks the answers
python evaluate.py offline-summary    # compliance numbers from that run
pytest                                # tests never call the model
```
Outputs go to `results/`. `data/prompts.csv` holds the team's prompts (`Domain, Quality, Prompt_Text`);
`Quality` is the team's own Good/Bad label, used only to check that the score agrees with human judgement.

**Read the numbers honestly (the independent review found these, and we agree):**
- The lint score ranks a team-labelled Good prompt above a Bad one in about 88% of pairs, but **prompt length alone
  does so in 100%**, because the Good prompts are longer. The score is evidence that the rules agree with human
  labels, not proof that they beat a length counter.
- Accepting every suggestion lifts the mean score by about 2.2 points, and nearly all of that comes from the "add"
  suggestions (role, output format, ...) that the checklist itself rewards. The cuts and replacements move the score
  by about 0.
- "Test my edits" checks the limits and formats stated by the edited prompt, which include the format the tool just
  added, so the original prompt is partly measured against a demand it never made. The report states the per-check
  counts next to the per-prompt percentages, and separately checks the user's own limits.
- The rules are heuristics, not understanding; the compliance check only measures what can be counted; a 1.5B model is
  a weak answerer.
