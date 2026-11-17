"""Analyze -> rewrite -> compare. Pure logic plus calls through llm.py."""
import json
import re

from promptlens import config, llm  # noqa: F401  (llm is used from Task 3 on)


def validate_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Please enter a prompt.")
    if len(prompt) > config.MAX_PROMPT_CHARS:
        raise ValueError(f"Prompt is too long ({len(prompt)} characters). The limit is {config.MAX_PROMPT_CHARS}.")
    return prompt


def rule_checks(prompt: str) -> dict:
    tokens = re.findall(r"[a-z]+", prompt.lower())
    vague = list(dict.fromkeys(t for t in tokens if t in config.VAGUE_WORDS))
    return {
        "word_count": len(prompt.split()),
        "vague_words": vague,
        "has_format_hint": any(t in config.FORMAT_HINTS for t in tokens),
    }


def score(task_type: str, present: dict[str, bool]) -> float:
    weights = config.WEIGHTS.get(task_type, config.WEIGHTS["other"])
    total = sum(weights[i] for i in config.ITEMS)
    got = sum(weights[i] for i in config.ITEMS if present.get(i))
    return round(10 * got / total, 1)


from promptlens.templates import ANALYZE_SYSTEM, REWRITE_SYSTEM  # noqa: E402

TECHNIQUES = {"zero-shot", "few-shot", "chain-of-thought", "persona", "mixed"}
_PLACEHOLDER = re.compile(r"\[([A-Z][A-Z0-9_]*)\]")


def _validate_analysis(d: dict) -> None:
    for key in ("task_type", "technique", "items", "risk"):
        if key not in d:
            raise ValueError(f"missing key: {key}")
    for item in config.ITEMS:
        entry = d["items"].get(item)
        if not isinstance(entry, dict) or not isinstance(entry.get("present"), bool) or not isinstance(entry.get("reason"), str):
            raise ValueError(f"bad checklist entry: {item}")
    risk = d["risk"]
    if not isinstance(risk, dict) or not isinstance(risk.get("flag"), bool):
        raise ValueError("bad risk entry")


def analyze(prompt: str) -> dict:
    prompt = validate_prompt(prompt)
    d = llm.chat_json("analyzer", ANALYZE_SYSTEM, prompt, _validate_analysis)
    task_type = d["task_type"] if d["task_type"] in config.TASK_TYPES else "other"
    technique = d["technique"] if d["technique"] in TECHNIQUES else "mixed"
    items = {i: {"present": d["items"][i]["present"], "reason": d["items"][i]["reason"]} for i in config.ITEMS}
    risk = {"flag": d["risk"]["flag"], "reason": str(d["risk"].get("reason", ""))}
    present = {i: items[i]["present"] for i in config.ITEMS}
    return {"task_type": task_type, "technique": technique, "items": items, "risk": risk,
            "rules": rule_checks(prompt), "score": score(task_type, present)}


def _validate_rewrite(d: dict) -> None:
    if not isinstance(d.get("improved"), str) or not d["improved"].strip():
        raise ValueError("missing improved prompt")
    changes = d.get("changes")
    if not isinstance(changes, list) or not all(isinstance(c, dict) and "change" in c and "reason" in c for c in changes):
        raise ValueError("bad changes list")
    placeholders = d.get("placeholders")
    if not isinstance(placeholders, dict):
        raise ValueError("bad placeholders")
    for name in _PLACEHOLDER.findall(d["improved"]):
        if name not in placeholders:
            raise ValueError(f"placeholder [{name}] has no default")


def rewrite(prompt: str, analysis: dict) -> dict:
    prompt = validate_prompt(prompt)
    payload = {
        "prompt": prompt,
        "analysis": {"task_type": analysis["task_type"], "items": analysis["items"],
                     "weights": config.WEIGHTS.get(analysis["task_type"], config.WEIGHTS["other"])},
    }
    d = llm.chat_json("analyzer", REWRITE_SYSTEM, json.dumps(payload, ensure_ascii=False), _validate_rewrite)
    return {"improved": d["improved"], "changes": d["changes"],
            "placeholders": {str(k): str(v) for k, v in d["placeholders"].items()}}


def fill_placeholders(text: str, values: dict[str, str], defaults: dict[str, str]) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(1)
        return (values.get(name) or "").strip() or defaults.get(name, m.group(0))
    return _PLACEHOLDER.sub(repl, text)
