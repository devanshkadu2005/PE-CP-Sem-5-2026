# PromptLens

A Grammarly-style editor for prompts (DS3202 Prompt Engineering course project).

Type a prompt. When you pause, PromptLens underlines what can be better:
red = fix, grey strikethrough = cut, blue = replace. Hover a mark for the suggestion and the prompt-engineering
principle behind it, then **Accept** or **Dismiss**. Missing things (a role, an output format, your code or data)
appear as green "add" cards in the side panel. **Test my edits** runs your starting prompt and your edited prompt
through the same AI 5 times and a different AI judges each pair blind, so you see whether your edits helped.

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your GROQ_API_KEY in .env
python server.py            # the editor: http://127.0.0.1:8600
```

**Demo mode (offline):** tick the switch in the header to answer only from the saved cache (no internet, no key).
Pick an example prompt that was already analyzed. `cache/` and `results/` are git-ignored: copy both folders to the
demo laptop, next to `server.py`, and start the server from the project folder.

## Evidence for the report

```bash
python evaluate.py run                    # data/prompts.csv: suggest edits, accept them all, compare (resumable, cached)
python evaluate.py summary                # summary.csv (rewritten vs unchanged), chart, losses.csv
python evaluate.py pairs                  # export pairs for blind human rating, then:
python evaluate.py agreement --ratings results/ratings.csv
python evaluate.py risk --csv labelled.csv   # prompt-injection flag precision/recall on a public dataset
pytest                                    # tests never call the real API
```

Free-tier note: Groq allows about 200,000 tokens per day per model. `evaluate.py run` stops cleanly at the limit;
run the same command again after it resets and it continues. Model names live in `promptlens/config.py`; keep the
analyzer and the judge in different model families.

Design: `docs/superpowers/specs/2026-11-18-promptlens-editor-design.md`.
