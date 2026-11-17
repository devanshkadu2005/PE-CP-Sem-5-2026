# PromptLens

Analyzes a prompt against a checklist, rewrites it without inventing requirements, and measures
(pairwise, bias-controlled LLM judge) whether the rewrite wins. DS3202 Prompt Engineering course project.

```bash
pip install -r requirements.txt
cp .env.example .env        # then put your GROQ_API_KEY in .env
streamlit run app.py        # the app
python evaluate.py run      # batch over data/prompts.csv (resumable, cached)
python evaluate.py summary  # tables, chart, losses
python evaluate.py pairs    # export pairs for blind human rating, then:
python evaluate.py agreement --ratings results/ratings.csv
pytest                      # tests never call the real API
```

**Demo mode:** tick "Demo mode (offline)" in the sidebar to replay cached results with no internet or key.
Pick one of the example prompts that was already run with `evaluate.py run` or in the app.
Model names live in `promptlens/config.py`; keep analyzer and judge in different model families.

`cache/` and `results/` are git-ignored. To demo on another laptop, copy both folders next to `app.py`, and always start the app from the project folder.
