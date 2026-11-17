"""Analyze -> rewrite -> compare. Pure logic plus calls through llm.py."""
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
