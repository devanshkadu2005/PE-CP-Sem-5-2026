"""PromptLens UI. Run: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from promptlens import config, core, llm

RESULTS = Path("results/results.jsonl")
S = st.session_state

st.set_page_config(page_title="PromptLens", layout="wide")
st.title("PromptLens")
st.caption("Analyze a prompt, improve it without inventing requirements, and measure whether the improvement helps.")


def demo_examples() -> list[str]:
    if not RESULTS.exists():
        return []
    prompts = []
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        try:
            prompts.append(json.loads(line)["prompt"])
        except (ValueError, KeyError):  # a line cut off by Ctrl+C
            pass
    return prompts


def load_example() -> None:
    if S.get("example"):
        S.prompt = S.example


def guarded(fn, *args):
    """Run an LLM step; turn every expected failure into a friendly message."""
    try:
        with st.spinner("Working..."):
            return fn(*args)
    except ValueError as e:
        st.warning(str(e))
    except llm.DemoMiss:
        st.warning("Not in the demo cache. Pick one of the example prompts in the sidebar.")
    except llm.LLMError as e:
        st.error(str(e))
    return None


S.setdefault("demo", llm.DEMO)
S.setdefault("prompt", "")
with st.sidebar:
    st.toggle("Demo mode (offline)", key="demo", help="Replays cached results. No internet or API key needed.")
    llm.DEMO = S.demo
    if S.demo:
        examples = demo_examples()
        if examples:
            st.selectbox("Example prompts", examples, index=None, key="example", on_change=load_example)
        else:
            st.caption("No cached examples yet. Run `python evaluate.py run` first.")

st.text_area("Your prompt", key="prompt", height=140, placeholder="Paste a prompt to analyze...")

# 1. Analyze
if st.button("Analyze", key="analyze", type="primary"):
    S.update(analysis=None, rw_result=None, cmp_result=None)
    try:
        prompt = core.validate_prompt(S.prompt)
    except ValueError as e:
        st.warning(str(e))
    else:
        analysis = guarded(core.analyze, prompt)
        if analysis:
            S.update(analysis=analysis, analyzed_prompt=prompt, rw_id=S.get("rw_id", 0) + 1)

a = S.get("analysis")
if a:
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Score (out of 10)", f"{a['score']}")
    c2.metric("Task type", a["task_type"])
    c3.metric("Technique", a["technique"])
    weights = config.WEIGHTS.get(a["task_type"], config.WEIGHTS["other"])
    rows = []
    for item in config.ITEMS:
        entry = a["items"][item]
        status = "✓" if entry["present"] else ("not needed" if weights[item] == 0 else "✗")
        rows.append({"Item": item, "Status": status, "Reason": entry["reason"]})
    st.table(pd.DataFrame(rows))
    rules = a["rules"]
    st.caption(f"Word count: {rules['word_count']} · Vague words: {', '.join(rules['vague_words']) or 'none'} · "
               f"Format hint: {'yes' if rules['has_format_hint'] else 'no'}")
    if a["risk"]["flag"]:
        st.error(f"Risk flag: {a['risk']['reason']}")

    # 2. Rewrite
    high = a["score"] >= 8
    if high:
        st.info("Score is 8 or higher: no rewrite needed.")
    if st.button("Rewrite anyway" if high else "Rewrite", key="rewrite"):
        rw = guarded(core.rewrite, S.analyzed_prompt, a)
        if rw:
            S.update(rw_result=rw, cmp_result=None, rw_id=S.rw_id + 1)

rw = S.get("rw_result")
if a and rw:
    st.subheader("Improved prompt")
    st.code(rw["improved"], language=None, wrap_lines=True)
    if not rw["changes"]:
        st.info("Your prompt already covers everything that matters for this task, so it is left unchanged.")
    else:
        st.markdown("**What changed**")
    for c in rw["changes"]:
        st.markdown(f"- {c['change']}: *{c['reason']}*")
    if rw["placeholders"]:
        st.markdown("**Fill in the blanks.** Leave one empty to use its neutral default.")
    for name, default in rw["placeholders"].items():
        st.text_input(name, value=default, key=f"ph_{S.rw_id}_{name}")

    # 3. Compare
    if st.button("Compare original vs improved", key="compare"):
        values = {n: S.get(f"ph_{S.rw_id}_{n}", "") for n in rw["placeholders"]}
        filled = core.fill_placeholders(rw["improved"], values, rw["placeholders"])
        S.cmp_result = guarded(core.compare, S.analyzed_prompt, filled)

cmp = S.get("cmp_result")
if a and rw and cmp:
    st.subheader("Does the improved prompt win?")
    m1, m2, m3 = st.columns(3)
    m1.metric("Win rate (improved)", f"{cmp['win_rate']:.0%}")
    m2.metric("Avg tokens, original", f"{cmp['avg_tokens_original']:.0f}")
    m3.metric("Avg tokens, improved", f"{cmp['avg_tokens_improved']:.0f}")
    st.caption("Win rate = share of judge verdicts for the improved prompt (a tie counts half). The judge is a different "
               "model and sees the two answers in random order. Read it next to the token counts: longer answers can win by length alone.")
    for i, r in enumerate(cmp["runs"], 1):
        with st.expander(f"Run {i}: {r['winner']} won"):
            left, right = st.columns(2)
            left.markdown("**Original prompt's answer**")
            left.write(r["output_original"])
            right.markdown("**Improved prompt's answer**")
            right.write(r["output_improved"])
            st.caption(f"Judge: {r['reason']}")
