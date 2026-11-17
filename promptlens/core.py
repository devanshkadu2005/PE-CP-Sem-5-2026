"""Shared helpers: input validation, the checklist score, and applying chosen suggestions to a prompt."""
import re

from promptlens import config


def validate_prompt(prompt: str) -> str:
    # Normalize line endings: a browser textarea sends \n, a Windows CSV cell holds \r\n, and the
    # cache key must be identical for both or offline demo replay misses.
    prompt = (prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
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




def apply(prompt: str, suggestions: list[dict], ids: set[str] | None = None) -> str:
    """Apply chosen suggestions (all that have a replacement when ids is None). Advice-only ones are skipped; a span
    that overlaps an earlier one is skipped so the text is never garbled."""
    chosen = [s for s in suggestions if s.get("replacement") is not None and (ids is None or s["id"] in ids)]
    spans, last_end = [], -1
    for s in sorted((s for s in chosen if s["kind"] != "add"), key=lambda s: s["start"]):
        if s["start"] >= last_end:
            spans.append(s)
            last_end = s["end"]
    text = prompt
    for s in reversed(spans):  # right to left keeps earlier offsets valid
        text = text[:s["start"]] + s["replacement"] + text[s["end"]:]
    if spans:
        text = re.sub(r"[ \t]{2,}", " ", text).strip()  # cuts leave double spaces behind
    for s in chosen:
        if s["kind"] == "add" and s["position"] == "start":
            text = s["replacement"] + "\n" + text
    for s in chosen:
        if s["kind"] == "add" and s["position"] == "end":
            text = text.rstrip() + "\n\n" + s["replacement"]
    return text


