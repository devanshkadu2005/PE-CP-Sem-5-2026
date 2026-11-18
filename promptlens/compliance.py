"""Did the answer obey the prompt? Read the limits and formats a prompt asks for, then check an answer against them.

All plain code: no model decides whether an answer is good, only whether it did what the prompt measurably asked."""
import json
import re

UNITS = r"(words?|sentences?|bullets?|points?|lines?|paragraphs?|characters?|chars|steps?|items?)"
RANGE_RE = re.compile(rf"\b(?:between\s+(\d+)\s+and\s+(\d+)|(\d+)\s*(?:-|–|to)\s*(\d+))\s*{UNITS}\b", re.I)
NEGATION_BEFORE = re.compile(r"\b(?:don'?t|dont|do not|never|without|avoid|no)\b[^.,;:!?]{0,25}$", re.I)
MAX_RE = re.compile(rf"\b(?:under|below|at most|no more than|fewer than|max(?:imum)?(?: of)?|within|less than|up to|not more than)\s+(\d+)\s*{UNITS}\b", re.I)
MIN_RE = re.compile(rf"\b(?:at least|minimum(?: of)?|min|more than|no fewer than)\s+(\d+)\s*{UNITS}\b", re.I)
EXACT_RE = re.compile(rf"(?<!\w)(?:exactly\s+|about\s+|around\s+)?(\d+)\s*{UNITS}\b", re.I)
FORMAT_CHECKS = {
    "json": re.compile(r"\b(?:as |in |return |valid )json\b|\bjson (?:only|object|format)\b", re.I),
    "table": re.compile(r"\b(?:as |in |a )table\b|\btable (?:with|format)\b", re.I),
    "bullets": re.compile(r"\bbullet(?:ed)? points\b|\bbullets\b|\bbulleted list\b", re.I),
    "numbered": re.compile(r"\bnumbered (?:list|steps)\b", re.I),
    "code_only": re.compile(r"\b(?:only the (?:\w+ )?code|code only|return only (?:the )?(?:\w+ )?code)\b", re.I),
}


def _unit(raw: str) -> str:
    raw = raw.lower().rstrip("s")
    return {"point": "bullet", "item": "bullet", "char": "character"}.get(raw, raw)


def constraints_of(prompt: str) -> list[dict]:
    """Measurable demands found in the prompt text."""
    found, used = [], []
    for m in RANGE_RE.finditer(prompt):
        lo, hi = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        found.append({"kind": "range", "unit": _unit(m.group(5)), "value": int(lo), "hi": int(hi), "text": m.group(0)})
        used.append((m.start(), m.end()))
    for kind, pattern in (("max", MAX_RE), ("min", MIN_RE)):
        for m in pattern.finditer(prompt):
            found.append({"kind": kind, "unit": _unit(m.group(2)), "value": int(m.group(1)), "text": m.group(0)})
            used.append((m.start(), m.end()))
    for m in EXACT_RE.finditer(prompt):
        if any(s <= m.start() < e for s, e in used):
            continue
        unit = _unit(m.group(2))
        if unit in ("word", "character", "line", "paragraph") and not re.search(r"(?:exactly|about|around)", m.group(0), re.I) and unit != "word":
            continue  # '3 lines of poetry' is fine but only words / bullets / sentences / steps are checked as exact
        found.append({"kind": "about" if unit == "word" else "exact", "unit": unit, "value": int(m.group(1)), "text": m.group(0)})
    counted_bullets = any(f["unit"] == "bullet" for f in found)
    for name, pattern in FORMAT_CHECKS.items():
        m = pattern.search(prompt)
        if m and NEGATION_BEFORE.search(prompt[:m.start()]):
            continue  # "don't use bullet points" is the opposite of a demand for bullets
        if m and not (name == "bullets" and counted_bullets):  # "exactly 3 bullet points" is one demand, not two
            found.append({"kind": "format", "unit": name, "value": None, "text": m.group(0)})
    return found


def _numbered_run(text: str) -> int:
    """Length of the sequence 1., 2., 3. ... found anywhere in the text (a stray '3.' alone does not count)."""
    n = 0
    for m in re.findall(r"(?:^|\s)(\d{1,2})[.)]\s", text):
        if int(m) == n + 1:
            n += 1
    return n


def count(unit: str, text: str) -> int:
    text = text.strip()
    if unit == "word":
        return len(re.findall(r"\b[\w'-]+\b", text))
    if unit == "character":
        return len(text)
    if unit == "sentence":
        # each list line is one sentence; in prose a terminator counts only before whitespace or the end
        # ("3.14" and "Dr. Smith" are not sentence breaks)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        items = [ln for ln in lines if re.match(r"\s*(?:\d+[.)]|[-*•])\s+", ln)]
        prose = " ".join(ln.strip() for ln in lines if ln not in items)
        n = len(items)
        if prose:
            n += len(re.findall(r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\be\.g)(?<!\bi\.e)[.!?]+(?=\s|$)", prose))
            n += 0 if re.search(r"[.!?]\s*$", prose) else 1
        return n
    if unit == "paragraph":
        return len([p for p in re.split(r"\n\s*\n", text) if p.strip()])
    if unit == "line":
        return len([ln for ln in text.splitlines() if ln.strip()])
    if unit == "bullet":
        # "-"/"*" line markers, inline bullet characters, and numbered items 1,2,3... (even on one line)
        return len(re.findall(r"^\s*[-*]\s+", text, re.M)) + text.count("•") + _numbered_run(text)
    if unit == "step":
        return len(re.findall(r"^\s*(?:\d+[.)]|step\s*\d+)", text, re.M | re.I))
    return 0


def _format_ok(name: str, answer: str) -> tuple[bool, str]:
    body = re.sub(r"^```\w*\n|\n```\s*$", "", answer.strip())
    if name == "json":
        try:
            json.loads(body)
            return True, "valid JSON"
        except ValueError:
            return False, "not valid JSON"
    if name == "table":
        rows = [ln for ln in answer.splitlines() if ln.strip().startswith("|") and ln.count("|") >= 2]
        return len(rows) >= 2, f"{len(rows)} table rows"
    if name == "bullets":
        n = count("bullet", answer)
        return n >= 2, f"{n} bullets"
    if name == "numbered":
        n = len(re.findall(r"^\s*\d+[.)]\s+", answer, re.M))
        return n >= 2, f"{n} numbered lines"
    if name == "code_only":
        prose = re.sub(r"```.*?```", "", answer, flags=re.S)
        words = count("word", prose)
        return "```" in answer and words <= 8, f"{words} words outside code blocks"
    return False, "unknown format"


def check(answer: str, constraints: list[dict]) -> list[dict]:
    results = []
    for c in constraints:
        if c["kind"] == "format":
            ok, actual = _format_ok(c["unit"], answer)
            results.append({"constraint": c["text"], "expected": c["unit"], "actual": actual, "passed": ok})
            continue
        n = count(c["unit"], answer)
        if c["kind"] == "range":
            ok, expected = c["value"] <= n <= c["hi"], f"{c['value']} to {c['hi']} {c['unit']}s"
        elif c["kind"] == "max":
            ok, expected = n <= c["value"], f"at most {c['value']} {c['unit']}s"
        elif c["kind"] == "min":
            ok, expected = n >= c["value"], f"at least {c['value']} {c['unit']}s"
        elif c["kind"] == "about":
            ok, expected = abs(n - c["value"]) <= max(5, round(c["value"] * 0.15)), f"about {c['value']} words (within 15%)"
        else:
            ok, expected = n == c["value"], f"exactly {c['value']} {c['unit']}s"
        results.append({"constraint": c["text"], "expected": expected, "actual": f"{n} {c['unit']}s", "passed": ok})
    return results


def pass_rate(results: list[dict]) -> float | None:
    return sum(r["passed"] for r in results) / len(results) if results else None
