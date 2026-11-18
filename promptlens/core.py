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




def _join(out: str, chunk: str, seam: bool) -> str:
    """Append the text after an edit. Only the join is tidied (double spaces, a space before punctuation, doubled
    punctuation), so indentation and spacing everywhere else, including pasted code, stay exactly as written."""
    if not seam:
        return out + chunk
    gap_l = out[len(out.rstrip(" \t")):]
    gap_r = chunk[:len(chunk) - len(chunk.lstrip(" \t"))]
    left, right = out.rstrip(" \t"), chunk.lstrip(" \t")
    if left and left[-1] in ",;:" and (not right or right[0] == "\n"):
        left = left[:-1]  # a cut at the end of a line must not leave its comma behind
    if left and right and left[-1] == "(" and right[0] == ")":  # a cut that emptied a bracket
        l, r = left[:-1].rstrip(" \t"), right[1:].lstrip(" \t")
        return l + r if not l or not r or r[0] in ",;:.!?\n" else l + " " + r
    if not left:
        return right
    if not right:  # two edits with only spaces between them must not be glued together
        return left + (" " if (gap_l or gap_r) and not left.endswith("\n") else "")
    if right[0] in ".!?" and left[-1] in ".!?":
        return left + right[1:]
    if right[0] in ",;:.!?" and left[-1] in ",;:":
        return left[:-1] + right
    if right[0] in ",;:.!?" or right[0] == "\n" or left[-1] == "\n":
        return left + right
    return left + (" " if gap_l or gap_r else "") + right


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
    if spans:
        out, pos, seam = "", 0, False
        for s in spans:
            out = _join(out, prompt[pos:s["start"]], seam) + s["replacement"]
            pos, seam = s["end"], True
        text = _join(out, prompt[pos:], seam).strip()
        if not text:
            return prompt  # accepting everything must never wipe the prompt
    for s in chosen:
        if s["kind"] == "add" and s["position"] == "start":
            text = s["replacement"] + "\n" + text
    for s in chosen:
        if s["kind"] == "add" and s["position"] == "end":
            text = text.rstrip() + "\n\n" + s["replacement"]
    return text


