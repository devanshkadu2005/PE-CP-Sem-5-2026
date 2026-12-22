# PromptLens

A prompt linter and editor: it marks weak spots in a prompt, explains its score, and can rebuild the prompt into clear sections.

https://github.com/user-attachments/assets/10a4d15e-d2db-46b4-be11-3af2af97b4b7

![The editor with marks in the text, a hover card, and the list behind the score](docs/screenshot-editor.png)

This is a team course project for DS3202 Prompt Engineering.

## What it does

- Runs [18 named rules](docs/rules.md) as you type and marks words to cut, replace or fix. You accept or dismiss each one.
- Gives a score out of 10. "Why this score?" lists every point added or taken away.
- Has buttons that add a role, an example, an output format and other standard parts, or restructure the whole prompt.
- Flags common prompt-injection phrases such as "ignore all previous instructions".
- "Test my edits" has a small AI model on your computer answer the old and new prompts three times each, then counts
  whether the answers kept to the limits and formats the new prompt asks for.

The marks, the score and the rewrites come from plain Python rules, not from an AI model. The model only answers
prompts in "Test my edits".

![Test my edits: both answers side by side with the checks under each](docs/screenshot-test.png)

## How it works

```mermaid
flowchart LR
    A[Editor page] -->|prompt text| B[server.py]
    B --> C[lint.py: rules and score]
    C -->|marks, score, reasons| A
    B --> D[core.py and techniques.py: apply edits]
    D -->|new text| A
    B --> E[local.py: Ollama model answers both prompts]
    E --> F[compliance.py: check the answers]
    F -->|pass or fail per limit| A
```

1. The page sends your text to a local server after a short pause in typing.
2. `lint.py` splits it into sentences, labels them (role, task, constraint, format, example) and guesses the task type.
3. The rules run and return suggestions. The score is a checklist weighted by task type, minus a penalty for most findings.
4. When you accept a suggestion or press a button, the server edits the text and the page checks it again.
5. "Test my edits" sends both prompts to the local model. `compliance.py` then counts words, bullets, table rows and so
   on in each answer.

## Tech stack

| Tool | Why |
|---|---|
| Python standard library (`http.server`) | The app itself needs no Python packages |
| HTML, CSS and JavaScript in one file | No build step, and the page loads nothing from the internet |
| Ollama with `qwen2.5:1.5b` | Answers prompts on your own computer, with no API key |
| pandas, matplotlib | Tables and a chart for the evaluation script |
| pytest | Tests, which never call the model |

## Run it locally

You need Python 3.10 or newer (tested on 3.15, Windows 11).

```bash
git clone https://github.com/devanshkadu2005/PE-CP-Sem-5-2026.git
cd PE-CP-Sem-5-2026
python server.py
```

Open http://127.0.0.1:8600. Everything except "Test my edits" works at this point.

For "Test my edits", install [Ollama](https://ollama.com), keep it running, and download the model once (about 1 GB):

```bash
ollama pull qwen2.5:1.5b
```

If the page says the model is not installed after you have downloaded it, check that Ollama is running.

For the tests and the evaluation script:

```bash
pip install -r requirements.txt
python -m pytest
python evaluate.py lint               # scores before and after, rule counts; no model needed
python evaluate.py offline-test       # the local model answers original and edited prompts
python evaluate.py offline-summary    # totals from that run
```

The evaluation script writes to `results/`.

## Limits

- The score is not proof of quality. On the 36 prompts in `data/prompts.csv` it ranks a prompt labelled Good above one
  labelled Bad in 87% of pairs, but prompt length alone does so in 100%, because the Good prompts are longer.
- Accepting every suggestion raises the mean score by about 2.2 points. Nearly all of that comes from added parts (role,
  output format and so on) that the checklist itself rewards. Cuts and replacements move it by about 0.
- "Test my edits" checks the limits in the edited prompt, including any format the tool just added, so the original
  prompt is partly marked on something it never asked for. `offline-summary` reports the user's own limits separately.
- Three answers from a small model is a small sample. In the example above the edit made no overall difference.
- The rules match words and patterns. They do not understand the prompt, and they can misjudge the task type.
- After "Restructure", the checker does not recognise a role written as "Role: You are...", so it can lower the score and
  suggest the role again.
- Prompts are limited to 4,000 characters. Token counts are estimates (about 4 characters per token).

## Credits and data sources

- `data/prompts.csv` holds the team's 36 prompts. The Good and Bad labels are the team's own.
  `data/dev_prompts.csv` is a separate set of 8 used while tuning an earlier version.
- The local model is [Qwen2.5 1.5B](https://ollama.com/library/qwen2.5), run through Ollama. It is not included here.
