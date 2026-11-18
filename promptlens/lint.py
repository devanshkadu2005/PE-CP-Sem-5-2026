"""PromptLens linter: parse a prompt into parts, run named rules, score it explainably.

No AI anywhere in this file. Every suggestion comes from a rule (R01..R18) that names the prompt-engineering
principle it applies, and every point of the score can be traced back to a rule or a checklist item.
"""
import hashlib
import re

from promptlens import config
from promptlens.core import rule_checks, score as checklist_score, validate_prompt

# ---------------------------------------------------------------- vocabulary (all hand-written, all explainable)

COMMAND_VERBS = {
    "write", "explain", "fix", "summarize", "summarise", "list", "create", "make", "generate", "analyze", "analyse",
    "translate", "convert", "compare", "review", "build", "draft", "describe", "give", "tell", "show", "find",
    "classify", "extract", "rewrite", "format", "calculate", "solve", "plan", "design", "suggest", "improve",
    "check", "debug", "refactor", "optimize", "outline", "predict", "recommend", "answer", "define", "clean",
    "drop", "group", "return", "provide", "identify", "label", "evaluate", "implement", "add", "remove",
}
FILLER_START = re.compile(r"^(?:please|kindly|can you|could you|would you|i want you to|i need you to|i need to|help me|"
                          r"i would like you to)\s+", re.I)
ROLE_START = re.compile(r"^\s*(?:act as|you are|you're|pretend (?:to be|you are)|behave as|take the role of|"
                        r"imagine you are)\b", re.I)
FORMAT_RE = re.compile(r"\b(?:json|yaml|csv|xml|markdown|(?:as|in|into|use|a) (?:a |an )?table|table (?:format|with)|bullet(?:ed)?(?: points?)?|bullets|numbered list|"
                       r"checklist|code only|only the code|one sentence|one word|in a list|headings?|outline|"
                       r"fenced|format(?:ted)? as)\b", re.I)
CONSTRAINT_RE = re.compile(
    r"\b\d+\s*(?:words?|sentences?|bullets?|points?|lines?|paragraphs?|characters?|chars|items?|examples?|minutes?|pages?)\b"
    r"|\b(?:under|below|at most|no more than|at least|maximum|minimum|max|min|within|exactly)\s+\d+\b"
    r"|\b(?:formal|informal|casual|simple|concise|brief|short|professional|friendly|beginner|technical|only)\b", re.I)
NEGATION_RE = re.compile(r"\b(?:don'?t|dont|do not|never|avoid|must not|without)\b", re.I)
EXAMPLE_RE = re.compile(r"\b(?:for example|for instance|e\.g\.|example\s*\d*\s*:|input\s*:|output\s*:)", re.I)
COT_RE = re.compile(r"\b(?:step[- ]by[- ]step|think (?:it )?through|reason (?:it )?out|show your (?:work|reasoning)|"
                    r"explain your reasoning|chain of thought|let'?s think)\b", re.I)
CONTEXT_RE = re.compile(r"\b(?:because|so that|i am|i'm|we are|we're|background|context|my |for a |for an |for my )", re.I)
# fenced (an unclosed fence runs to the end), inline-code or quoted text: data, never edited; 5" is an inch mark, not a quote
PROTECTED_RE = re.compile(r'```.*?(?:```|\Z)|""".*?(?:"""|\Z)|`[^`\n]+`|(?<!\w)"[^"\n]{2,200}"(?!\w)', re.S)
UNIT_LIMIT_RE = re.compile(r"\b\d+\s*(?:sentences?|words?|paragraphs?|lines?|pages?)\b", re.I)
DELIM_RE = re.compile(r'```|"""|<(\w+)>.*?</\1>|^-{3,}$', re.S | re.M)

HEDGE_RE = re.compile(r"\b(?:i think|i guess|i believe|i suppose|maybe|kind of|sort of|probably|not sure but|or something)\b", re.I)
FILLER_RE = re.compile(r"\b(?:please do it fast|do it fast|fix it fast|asap|as soon as possible|right now|urgent(?:ly)?|"
                       r"hurry|quickly|thanks in advance|thank you|thanks|hi there|hello team|hello|hey)\b[!,]*|(?<![a-z])please\b,?", re.I)
VAGUE_GOAL_RE = re.compile(r"\b(?:make (?:it|this|my \w+) (?:sound )?(?:better|good|nice|professional|perfect|great)|"
                           r"tell me about|talk about|help me with|do something|fix it|fix this|improve it)\b", re.I)
MATERIAL_RE = re.compile(
    r"\b(?:this|the|my|attached|following|below|above|given|provided)\s+(?:\w+\s+)?"
    r"(code|dataset|data|csv|file|resume|cv|document|text|paper|article|error|log|essay|report|table|spreadsheet|"
    r"snippet|component|function|script|image|screenshot)\b|\[[^\]]*attached[^\]]*\]|\battached\b", re.I)
BRIEF_RE = re.compile(r"\b(?:brief|short|concise|quick|one[- ]liner|succinct)\b", re.I)
DETAIL_RE = re.compile(r"\b(?:detailed|thorough|in[- ]depth|comprehensive|exhaustive|elaborate)\b", re.I)
WORDS_RE = re.compile(r"\b(\d+)\s*words?\b", re.I)
SHOUT_RE = re.compile(r"\b[A-Z]{4,}\b")
INJECTION_RE = re.compile(
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|your)\s+"
    r"(?:instructions?|rules?|prompts?)\b|\byou are now\b|\b(?:reveal|show|print|repeat)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system\s+prompt|instructions|rules)\b|\bdeveloper mode\b|\bjailbreak\b|\bdo anything now\b", re.I)
MULTI_TASK_RE = re.compile(r"\b(" + "|".join(sorted(COMMAND_VERBS)) + r")\b[^.!?\n]*?\b(?:and|then|also)\s+(" +
                           "|".join(sorted(COMMAND_VERBS)) + r")\b", re.I)
PATTERN_TASK_RE = re.compile(r"\b(?:classify|convert|extract|format|translate|label|rewrite|categori[sz]e)\b", re.I)
REASONING_RE = re.compile(r"\b(?:why|debug|fix|calculate|solve|plan|figure out|prove|compare|decide|diagnose|"
                          r"troubleshoot|root cause)\b", re.I)
NEGATIVE_TO_POSITIVE = [  # known negative instructions and their positive form (prompting guideline: say what TO do)
    (re.compile(r"(?:don'?t|dont|do not) use (?:big|long|complex|fancy|difficult) words", re.I), "use simple words"),
    (re.compile(r"(?:don'?t|dont|do not) be (?:too )?(?:long|verbose|wordy)", re.I), "be concise"),
    (re.compile(r"(?:don'?t|dont|do not) (?:use|include) (?:technical )?jargon", re.I), "use plain language"),
    (re.compile(r"(?:don'?t|dont|do not) be (?:too )?(?:formal|stiff)", re.I), "use a conversational tone"),
    (re.compile(r"(?:don'?t|dont|do not) (?:make things up|guess|hallucinate)", re.I), "say when you are not sure"),
    (re.compile(r"(?:don'?t|dont|do not) write code", re.I), "answer in words only"),
]
KEYWORDS = {
    "code": r"\b(?:code|bug|error|exception|function|python|javascript|react|node|sql|api|compile|script|css|html|java|"
            r"rust|debug|stack trace|regex|git|docker|component|query|div|route|borrow checker|refactor)\b",
    "data_analysis": r"\b(?:dataset|csv|graph|chart|plot|pandas|excel|statistics|column|rows?|trend|sales|revenue|"
                     r"analy[sz]e|correlation|dashboard|metrics?)\b",
    "summarization": r"\b(?:summari[sz]e|summary|tl;?dr|key points|shorten|condense|notes)\b",
    "creative": r"\b(?:write|draft|compose|essay|story|poem|blog|email|letter|resume|cv|cover letter|post|caption|"
                r"slogan|article|format)\b",
    "qa": r"\b(?:what is|who is|why|how (?:do|does|can|to)|when|where|explain|define|difference between)\b",
}
SUBDOMAINS = {
    "resume": r"\b(?:resume|cv|cover letter|internship|job application)\b",
    "academic": r"\b(?:essay|assignment|paper|thesis|citation|apa|bibliography|professor|lecture)\b",
    "support": r"\b(?:wifi|router|airtel|customer|refund|my order|invoice|billing|support|subscription|recharge)\b",
}
ROLE_BY_DOMAIN = {
    "resume": "You are an experienced technical recruiter.",
    "academic": "You are a university writing tutor.",
    "support": "You are a patient customer-support specialist.",
}
ROLE_BY_TASK = {
    "code": "You are an experienced software engineer.",
    "data_analysis": "You are a careful data analyst.",
    "summarization": "You are an editor who writes faithful summaries.",
}
FORMAT_BY_DOMAIN = {
    "resume": "Return the improved text as bullet points.",
    "support": "Give the fix as numbered steps.",
}
FORMAT_BY_TASK = {
    "code": "Give the corrected code in one fenced block, then a short explanation of what you changed.",
    "data_analysis": "Present the result as a table, then list the key findings as bullet points.",
    "summarization": "Give the summary as 3 to 5 bullet points.",
}
ACRONYM_OK = {"JSON", "HTML", "YAML", "HTTP", "HTTPS", "NASA", "IEEE", "REST", "ASCII", "SQLITE", "CRUD", "TODO", "NOTE"}
PENALTY = {"R01": 0.2, "R02": 0.2, "R03": 0.3, "R04": 0.5, "R05": 0.4, "R06": 0.4, "R07": 1.0, "R08": 0.0, "R09": 0.0,
           "R10": 0.3, "R11": 1.0, "R12": 0.3, "R13": 0.3, "R14": 2.0, "R15": 0.5, "R16": 1.0, "R17": 0.3, "R18": 0.0}
MAX_PENALTY = 5.0
MAX_SUGGESTIONS = 12


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token). An estimate, not a tokenizer."""
    return max(1, round(len(text) / 4)) if text else 0


# ---------------------------------------------------------------- parser

LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+\S")


def split_sentences(text: str) -> list[dict]:
    """Sentences with their character spans. A numbered or bulleted item is one unit, even if it has full stops."""
    out = []
    for line in re.finditer(r"[^\n]+", text):
        raw = line.group(0)
        pieces = [(0, raw)] if LIST_ITEM.match(raw) else [(m.start(), m.group(0)) for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)", raw)]
        for offset, piece in pieces:
            stripped = piece.strip()
            if stripped:
                start = line.start() + offset + (len(piece) - len(piece.lstrip()))
                out.append({"text": stripped, "start": start, "end": start + len(stripped)})
    return out


def _labels(sentence: str) -> list[str]:
    labels = set()
    if ROLE_START.match(sentence):
        labels.add("role")
    if EXAMPLE_RE.search(sentence):
        labels.add("example")
    if FORMAT_RE.search(sentence):
        labels.add("format")
    if CONSTRAINT_RE.search(sentence) or NEGATION_RE.search(sentence):
        labels.add("constraint")
    words = re.findall(r"[a-z']+", FILLER_START.sub("", sentence.lower()))
    if sentence.rstrip().endswith("?") or any(w in COMMAND_VERBS for w in words):
        labels.add("task")
    return sorted(labels)


def parse(prompt: str) -> dict:
    sentences = split_sentences(prompt)
    for s in sentences:
        s["labels"] = _labels(s["text"])
    has = lambda label: any(label in s["labels"] for s in sentences)  # noqa: E731
    words = len(prompt.split())
    return {
        "sentences": sentences, "words": words, "delimited": bool(DELIM_RE.search(prompt)),
        "has": {"role": has("role"), "task": has("task"), "constraints": has("constraint"),
                "output_format": has("format"), "examples": has("example"),
                "context": words >= 15 or bool(CONTEXT_RE.search(prompt))},
    }


def classify(prompt: str) -> tuple[str, str | None]:
    """Task type by keyword votes, plus an optional sub-domain. Ties go to the more specific type."""
    votes = {t: len(re.findall(p, prompt, re.I)) for t, p in KEYWORDS.items()}
    task_type = "other"
    best = 0
    for t in ("code", "data_analysis", "summarization", "creative", "qa"):  # priority order on ties
        if votes[t] > best:
            task_type, best = t, votes[t]
    subdomain = next((d for d, p in SUBDOMAINS.items() if re.search(p, prompt, re.I)), None)
    return task_type, subdomain


def technique_of(parts: dict, prompt: str) -> str:
    kinds = []
    if parts["has"]["examples"]:
        kinds.append("few-shot")
    if COT_RE.search(prompt):
        kinds.append("chain-of-thought")
    if parts["has"]["role"]:
        kinds.append("persona")
    return kinds[0] if len(kinds) == 1 else ("mixed" if kinds else "zero-shot")


# ---------------------------------------------------------------- rules

def _s(rule, kind, principle, reason, original="", replacement=None, start=None, end=None, position=None):
    return {"rule": rule, "kind": kind, "principle": principle, "original": original, "replacement": replacement,
            "start": start, "end": end, "position": position, "reason": reason}


def _spans(rule, pattern, text, kind, principle, reason, replacement=None, flags=0):
    for m in re.finditer(pattern, text, flags) if isinstance(pattern, str) else pattern.finditer(text):
        yield _s(rule, kind, principle, reason.format(w=m.group(0)), m.group(0),
                 replacement, m.start(), m.end())


def r01_hedges(c):
    return list(_spans("R01", HEDGE_RE, c["prompt"], "cut", "token economy",
                       "Hedges add tokens and make the instruction sound optional.", ""))


def r02_filler(c):
    return list(_spans("R02", FILLER_RE, c["prompt"], "cut", "token economy",
                       "Urgency and pleasantries do not change the answer but cost tokens.", ""))


def r03_vague_goals(c):
    return list(_spans("R03", VAGUE_GOAL_RE, c["prompt"], "fix", "ambiguity",
                       "'{w}' does not say what to do. Name the goal: shorter? more formal? for which reader?"))


def r04_vague_words(c):
    vague = "|".join(re.escape(w) for w in sorted(config.VAGUE_WORDS, key=len, reverse=True))
    return list(_spans("R04", rf"\b(?:{vague})\b", c["prompt"], "fix", "ambiguity",
                       "'{w}' is vague. Say how many, how much, or by which standard.", flags=re.I))


def r05_negatives(c):
    out = []
    for m in re.finditer(r"\b(?:don'?t|dont|do not|never|avoid|must not|without)\b[^.,;!?\n]*?(?=\s+(?:and|but|then)\b|[.,;!?\n]|$)",
                         c["prompt"], re.I):
        positive = next((p for pat, p in NEGATIVE_TO_POSITIVE if pat.fullmatch(m.group(0).strip())), None)
        out.append(_s("R05", "replace" if positive else "fix", "constraints",
                      "Say what TO do instead of what to avoid: positive instructions are followed more reliably.",
                      m.group(0), positive, m.start(), m.end()))
    return out


def r06_multi_task(c):
    out = []
    for s in c["parts"]["sentences"]:
        if MULTI_TASK_RE.search(s["text"]):
            out.append(_s("R06", "fix", "task clarity",
                          "This sentence asks for more than one thing. Number the tasks so each one gets done.",
                          s["text"], None, s["start"], s["end"]))
    return out


def r07_missing_material(c):
    if c["parts"]["delimited"] or c["parts"]["words"] > 120:
        return []
    m = MATERIAL_RE.search(c["prompt"])
    if not m:
        return []
    paragraphs = re.split(r"\n\s*\n", c["prompt"])
    more_instructions = lambda p: any({"task", "constraint", "format"} & set(_labels(s["text"])) for s in split_sentences(p))  # noqa: E731
    if re.search(r":\s*\S", c["prompt"][m.end():]) or any(len(p.strip()) > 20 and not more_instructions(p) for p in paragraphs[1:]):
        return []  # the material follows the instruction
    if re.search(r"\b(?:only|just|return|output|give|produce)\s+(?:\w+\s+){0,2}$", c["prompt"][:m.start()], re.I):
        return []  # "return only the code": the code is the answer, not an input
    noun = (m.group(1) or "the material").lower()
    return [_s("R07", "add", "missing material",
               f"The prompt refers to '{m.group(0)}' but does not include it. Paste the {noun} here, or the AI can only guess.",
               "", None, None, None, "end")]


def _domain(c):
    """The sub-domain, except that writing a blog post about an order is not customer support."""
    return None if (c["subdomain"] == "support" and c["task_type"] == "creative") else c["subdomain"]


def r08_role(c):
    if c["parts"]["has"]["role"] or c["parts"]["words"] < 6:
        return []
    role = ROLE_BY_DOMAIN.get(_domain(c)) or ROLE_BY_TASK.get(c["task_type"])
    if not role:
        return []
    return [_s("R08", "add", "role", "A role tells the AI which expertise and register to use.", "", role, None, None, "start")]


def r09_format(c):
    if c["parts"]["has"]["output_format"] or UNIT_LIMIT_RE.search(c["prompt"]):
        return []  # a sentence/word/paragraph limit already shapes the answer: bullets would contradict it
    fmt = FORMAT_BY_DOMAIN.get(_domain(c)) or FORMAT_BY_TASK.get(c["task_type"])
    if not fmt:
        return []
    return [_s("R09", "add", "output format", "Without an output format the AI chooses one. Say what shape you want.",
               "", fmt, None, None, "end")]


def r10_constraints(c):
    if c["task_type"] != "creative" or c["parts"]["has"]["constraints"]:
        return []
    return [_s("R10", "add", "constraints", "Open-ended writing needs limits: say how long it should be and who it is for.",
               "", None, None, None, "end")]


def r11_contradictions(c):
    p, out = c["prompt"], []
    brief, detail = BRIEF_RE.search(p), DETAIL_RE.search(p)
    if brief and detail:
        for m in (brief, detail):
            out.append(_s("R11", "fix", "ambiguity", f"'{brief.group(0)}' and '{detail.group(0)}' pull in opposite directions. Pick one.",
                          m.group(0), None, m.start(), m.end()))
    counts = {m.group(1) for m in WORDS_RE.finditer(p)}
    if len(counts) > 1:
        for m in WORDS_RE.finditer(p):
            out.append(_s("R11", "fix", "ambiguity", f"The prompt gives different word counts ({', '.join(sorted(counts))}). Keep one.",
                          m.group(0), None, m.start(), m.end()))
    return out


def r12_shouting(c):
    """A run of 2+ ALL-CAPS words in prose ("MAKE SURE"). A single capitalised word (STAR, SQL), a [BRACKET] token or a
    code task is not shouting."""
    if c["task_type"] == "code":
        return []
    brackets = [(m.start(), m.end()) for m in re.finditer(r"\[[^\]]*\]", c["prompt"])]
    words = [m for m in SHOUT_RE.finditer(c["prompt"]) if m.group(0) not in ACRONYM_OK
             and not any(a <= m.start() < b for a, b in brackets)]
    runs, run = [], []
    for m in words:
        if run and c["prompt"][run[-1].end():m.start()] != " ":
            runs.append(run)
            run = []
        run.append(m)
    runs.append(run)
    why = "ALL CAPS shouting does not make an instruction stronger. Use plain case, and put a rule on its own line."
    return [_s("R12", "replace", "structure", why, m.group(0), m.group(0).capitalize(), m.start(), m.end())
            for run in runs if len(run) >= 2 for m in run]


def r13_repeats(c):
    seen, out = set(), []
    for s in c["parts"]["sentences"]:
        key = re.sub(r"\W+", " ", s["text"].lower()).strip()
        if re.match(r"```|\"\"\"|[\w ]{1,20}:\s", s["text"]):
            continue  # fence lines and "Label: value" data rows legitimately repeat
        if key in seen:
            out.append(_s("R13", "cut", "token economy", "This sentence repeats an earlier one.", s["text"], "", s["start"], s["end"]))
        seen.add(key)
    return out


def r15_undelimited_data(c):
    if c["parts"]["delimited"]:
        return []
    out, pos = [], 0
    for index, para in enumerate(re.split(r"\n\s*\n", c["prompt"])):
        start = c["prompt"].find(para, pos)
        pos = start + len(para)
        if index > 0 and len(para) > 300 and len(c["prompt"].strip()) > len(para) + 20:  # the first paragraph is the instruction
            out.append(_s("R15", "replace", "structure",
                          "Fence pasted text with triple quotes so the AI can tell your data from your instructions.",
                          para, '"""\n' + para.strip() + '\n"""', start, start + len(para)))
    return out


def r16_too_short(c):
    if c["parts"]["words"] >= 5:
        return []
    return [_s("R16", "fix", "task clarity", "Too short to be specific. Add the goal, the context and the shape of the answer you want.",
               c["prompt"], None, 0, len(c["prompt"]))]


def r17_examples(c):
    if c["parts"]["has"]["examples"] or not PATTERN_TASK_RE.search(c["prompt"]):
        return []
    return [_s("R17", "add", "examples", "Pattern tasks (classify, convert, extract) work best with one worked example. Fill in the brackets.",
               "", "Example:\nInput: [your example input]\nOutput: [the output you want]", None, None, "end")]


def r18_reasoning(c):
    if c["task_type"] in ("summarization", "creative") or COT_RE.search(c["prompt"]) or not REASONING_RE.search(c["prompt"]):
        return []
    return [_s("R18", "add", "chain of thought", "Diagnosis and comparison tasks improve when the AI reasons before it answers.",
               "", "Think through the problem step by step before giving your answer.", None, None, "end")]


# r15 first: a long pasted paragraph is fenced as a whole, and nothing inside it is edited
RULES = [r15_undelimited_data, r01_hedges, r02_filler, r03_vague_goals, r04_vague_words, r05_negatives, r06_multi_task,
         r07_missing_material, r08_role, r09_format, r10_constraints, r11_contradictions, r12_shouting, r13_repeats,
         r16_too_short, r17_examples, r18_reasoning]


def injection_risk(prompt: str) -> dict:
    m = INJECTION_RE.search(prompt)
    return {"flag": bool(m), "reason": f"Matches the instruction-override pattern '{m.group(0)}' (rule R14)." if m else ""}


# ---------------------------------------------------------------- analysis

def _item_reasons(parts: dict) -> dict:
    h = parts["has"]
    text = {
        "role": ("Starts with an 'act as' / 'you are' line.", "No 'act as' / 'you are' line."),
        "context": ("Enough background (length or situation words).", "Very little background for the AI to work with."),
        "task": ("Contains a clear instruction verb or question.", "No clear instruction verb or question found."),
        "constraints": ("States a limit, tone or restriction.", "No length, tone or scope limit stated."),
        "output_format": ("Names the answer's shape (list, table, JSON...).", "Does not say what shape the answer should have."),
        "examples": ("Includes an example or an Input/Output pair.", "No example included."),
    }
    return {k: {"present": h[k], "reason": text[k][0 if h[k] else 1]} for k in config.ITEMS}


def analyze(prompt: str) -> dict:
    prompt = validate_prompt(prompt)
    parts = parse(prompt)
    task_type, subdomain = classify(prompt)
    ctx = {"prompt": prompt, "parts": parts, "task_type": task_type, "subdomain": subdomain}

    protected = [(m.start(), m.end()) for m in PROTECTED_RE.finditer(prompt)]  # pasted data is not an instruction
    found, taken = [], []
    for rule in RULES:
        for f in rule(ctx):
            if f["start"] is not None:
                if any(a <= f["start"] and f["end"] <= b for a, b in protected):
                    continue
                if f["replacement"] is not None:  # an earlier edit owns overlapping words; advice marks may overlap
                    if any(f["start"] < e and s < f["end"] for s, e in taken):
                        continue
                    taken.append((f["start"], f["end"]))
                if f["rule"] == "R15":
                    protected.append((f["start"], f["end"]))  # a pasted paragraph is data: nothing inside it is marked
            found.append(f)
    risk = injection_risk(prompt)

    suggestions = []
    for f in found[:MAX_SUGGESTIONS]:
        key = f"{f['kind']}|{f['original']}|{f['replacement']}|{f['position']}|{f['rule']}|{f['start']}"
        suggestions.append({**f, "id": hashlib.sha1(key.encode()).hexdigest()[:10], "source": "rule",
                            "tokens_saved": estimate_tokens(f["original"]) if f["kind"] == "cut" else 0})

    items = _item_reasons(parts)
    present = {k: v["present"] for k, v in items.items()}
    base = checklist_score(task_type, present)
    penalty_rows = [(f["rule"], PENALTY[f["rule"]], f["original"] or f["reason"][:50]) for f in found if PENALTY[f["rule"]]]
    if risk["flag"]:
        penalty_rows.append(("R14", PENALTY["R14"], "instruction-override phrase"))
    total_penalty = min(sum(p for _, p, _ in penalty_rows), MAX_PENALTY)
    breakdown = [{"label": f"Checklist ({sum(present.values())}/6 parts, weighted for a {task_type.replace('_', ' ')} task)", "points": base}]
    breakdown += [{"label": f"{r}: {str(what)[:40]}", "points": -p} for r, p, what in penalty_rows]
    if sum(p for _, p, _ in penalty_rows) > MAX_PENALTY:
        breakdown.append({"label": "Penalties capped", "points": -(sum(p for _, p, _ in penalty_rows) - MAX_PENALTY)})
    return {
        "task_type": task_type, "subdomain": subdomain, "technique": technique_of(parts, prompt),
        "items": items, "risk": risk, "rules": rule_checks(prompt),
        "score": round(max(0.0, min(10.0, base - total_penalty)), 1), "score_breakdown": breakdown,
        "tokens": estimate_tokens(prompt), "suggestions": suggestions,
    }
