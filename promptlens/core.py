"""Analyze -> rewrite -> compare. Pure logic plus calls through llm.py."""
import hashlib
import json
import random
import re

from promptlens import config, llm, stats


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


from promptlens.templates import ANALYZE_SYSTEM, JUDGE_SYSTEM, REWRITE_SYSTEM, SUGGEST_SYSTEM  # noqa: E402

TECHNIQUES = {"zero-shot", "few-shot", "chain-of-thought", "persona", "mixed"}
_PLACEHOLDER = re.compile(r"\[([A-Z][A-Z0-9_]*)\]")


def _validate_analysis(d: dict) -> None:
    for key in ("task_type", "technique", "items", "risk"):
        if key not in d:
            raise ValueError(f"missing key: {key}")
    if not isinstance(d["items"], dict):
        raise ValueError("items must be an object")
    for item in config.ITEMS:
        entry = d["items"].get(item)
        if not isinstance(entry, dict) or not isinstance(entry.get("present"), bool) or not isinstance(entry.get("reason"), str):
            raise ValueError(f"bad checklist entry: {item}")
    risk = d["risk"]
    if not isinstance(risk, dict) or not isinstance(risk.get("flag"), bool):
        raise ValueError("bad risk entry")


def _analysis_from(d: dict, prompt: str) -> dict:
    task_type = d["task_type"] if d["task_type"] in config.TASK_TYPES else "other"
    technique = d["technique"] if d["technique"] in TECHNIQUES else "mixed"
    items = {i: {"present": d["items"][i]["present"], "reason": d["items"][i]["reason"]} for i in config.ITEMS}
    risk = {"flag": d["risk"]["flag"], "reason": str(d["risk"].get("reason", ""))}
    present = {i: items[i]["present"] for i in config.ITEMS}
    return {"task_type": task_type, "technique": technique, "items": items, "risk": risk,
            "rules": rule_checks(prompt), "score": score(task_type, present)}


def analyze(prompt: str) -> dict:
    prompt = validate_prompt(prompt)
    d = llm.chat_json("analyzer", ANALYZE_SYSTEM, prompt, _validate_analysis)
    return _analysis_from(d, prompt)


def _validate_suggest(d: dict) -> None:
    _validate_analysis(d)
    if not isinstance(d.get("suggestions"), list):
        raise ValueError("suggestions must be a list")


def _suggestion(kind, principle, original, replacement, position, reason, start, end, source) -> dict:
    key = f"{kind}|{original}|{replacement}|{position}"
    return {"id": hashlib.sha1(key.encode()).hexdigest()[:10], "kind": kind, "principle": principle,
            "original": original, "replacement": replacement, "start": start, "end": end,
            "position": position, "reason": reason, "source": source}


def _locate(prompt: str, raw: list) -> list[dict]:
    """Turn the model's quoted suggestions into positioned ones. Models are bad at character offsets, so we find
    the quoted words ourselves; a quote that is not in the prompt verbatim drops that suggestion."""
    out, cursor = [], {}
    for r in raw:
        if not isinstance(r, dict):
            continue
        kind, principle = r.get("kind"), r.get("principle")
        original, replacement, position = r.get("original") or "", r.get("replacement"), r.get("position")
        reason = str(r.get("reason", ""))
        if kind not in config.KINDS or principle not in config.PRINCIPLES:
            continue
        if replacement is not None and not isinstance(replacement, str):
            continue
        if kind == "add":
            if position not in ("start", "end"):
                continue
            out.append(_suggestion(kind, principle, "", replacement, position, reason, None, None, "llm"))
            continue
        if kind == "cut" or (kind == "replace" and replacement == ""):
            kind, replacement = "cut", ""  # replacing words with nothing is a cut
        if not isinstance(original, str) or not original.strip():
            continue
        if kind in ("replace", "fix") and replacement is not None and replacement == original:
            continue
        i = prompt.find(original, cursor.get(original, 0))  # repeated words map to successive occurrences
        if i < 0:
            continue
        cursor[original] = i + len(original)
        out.append(_suggestion(kind, principle, original, replacement, None, reason, i, i + len(original), "llm"))
    return out


def suggest(prompt: str) -> dict:
    prompt = validate_prompt(prompt)
    d = llm.chat_json("analyzer", SUGGEST_SYSTEM, prompt, _validate_suggest)
    result = _analysis_from(d, prompt)
    found = _locate(prompt, d["suggestions"])
    vague = "|".join(re.escape(w) for w in sorted(config.VAGUE_WORDS, key=len, reverse=True))
    for m in re.finditer(rf"\b({vague})\b", prompt, re.IGNORECASE):
        if any(s["start"] is not None and s["start"] < m.end() and m.start() < s["end"] for s in found):
            continue  # the model already has an opinion about these words
        found.append(_suggestion("fix", "ambiguity", m.group(0), None, None,
                                 f"Vague word: say exactly what you mean by '{m.group(0)}'.", m.start(), m.end(), "rule"))
    result["suggestions"] = found[:config.MAX_SUGGESTIONS]
    return result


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


def _validate_rewrite(d: dict, original: str = "") -> None:
    if not isinstance(d.get("improved"), str) or not d["improved"].strip():
        raise ValueError("missing improved prompt")
    changes = d.get("changes")
    if not isinstance(changes, list) or not all(isinstance(c, dict) and "change" in c and "reason" in c for c in changes):
        raise ValueError("bad changes list")
    placeholders = d.get("placeholders")
    if not isinstance(placeholders, dict):
        raise ValueError("bad placeholders")
    for name, default in placeholders.items():
        # a name fill_placeholders cannot match would reach the target model as literal "[Name]"
        if not _PLACEHOLDER.fullmatch(f"[{name}]"):
            raise ValueError(f"placeholder name {name!r} must be UPPER_SNAKE_CASE")
        if not isinstance(default, str) or not default.strip():
            raise ValueError(f"placeholder [{name}] needs a non-empty text default")
        if default.strip() in (name, f"[{name}]"):
            raise ValueError(f"placeholder [{name}] default must be real text, not the placeholder itself")
    own = set(_PLACEHOLDER.findall(original))  # bracket tokens the user wrote (e.g. an anonymized [NAME])
    for name in _PLACEHOLDER.findall(d["improved"]):
        if name not in placeholders and name not in own:
            raise ValueError(f"placeholder [{name}] has no default")


def rewrite(prompt: str, analysis: dict) -> dict:
    prompt = validate_prompt(prompt)
    weights = config.WEIGHTS.get(analysis["task_type"], config.WEIGHTS["other"])
    if not any(weights[i] > 0 and not analysis["items"][i]["present"] for i in config.ITEMS):
        return {"improved": prompt, "changes": [], "placeholders": {}}  # nothing worth fixing: never reword a good prompt
    payload = {
        "prompt": prompt,
        "analysis": {"task_type": analysis["task_type"], "items": analysis["items"],
                     "weights": config.WEIGHTS.get(analysis["task_type"], config.WEIGHTS["other"])},
    }
    d = llm.chat_json("analyzer", REWRITE_SYSTEM, json.dumps(payload, ensure_ascii=False),
                      lambda d: _validate_rewrite(d, prompt))
    return {"improved": d["improved"], "changes": d["changes"],
            "placeholders": {str(k): str(v) for k, v in d["placeholders"].items()}}


def fill_placeholders(text: str, values: dict[str, str], defaults: dict[str, str]) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(1)
        return (values.get(name) or "").strip() or defaults.get(name, m.group(0))
    return _PLACEHOLDER.sub(repl, text)


def _validate_verdict(d: dict) -> None:
    d["winner"] = str(d.get("winner", "")).strip().lower()  # tolerate 1, " 2", "Tie"
    if d["winner"] not in {"1", "2", "tie"}:
        raise ValueError("winner must be '1', '2' or 'tie'")
    d["reason"] = str(d.get("reason", ""))


def compare(original: str, improved: str, runs: int = config.RUNS, rng: random.Random | None = None) -> dict:
    # Stable default seed (not built-in hash(), which changes per process) so reruns hit the cache.
    rng = rng or random.Random(int(hashlib.sha256(original.encode()).hexdigest(), 16) % 2**32)
    results = []
    for i in range(runs):
        out_o = llm.chat("target", "", original, run=i)
        out_i = llm.chat("target", "", improved, run=i)
        improved_first = rng.random() < 0.5
        first, second = (out_i, out_o) if improved_first else (out_o, out_i)
        user = "\n\n".join([f"ORIGINAL PROMPT:\n{original}", f"RESPONSE 1:\n{first['text']}", f"RESPONSE 2:\n{second['text']}"])
        verdict = llm.chat_json("judge", JUDGE_SYSTEM, user, _validate_verdict)
        if verdict["winner"] == "tie":
            winner = "tie"
        else:
            winner = "improved" if (verdict["winner"] == "1") == improved_first else "original"
        results.append({"winner": winner, "improved_first": improved_first, "reason": verdict["reason"],
                        "output_original": out_o["text"], "output_improved": out_i["text"],
                        "tokens_original": out_o["tokens"], "tokens_improved": out_i["tokens"]})
    n = len(results) or 1
    return {"runs": results,
            "win_rate": stats.win_rate([r["winner"] for r in results]),
            "avg_tokens_original": sum(r["tokens_original"] for r in results) / n,
            "avg_tokens_improved": sum(r["tokens_improved"] for r in results) / n}
