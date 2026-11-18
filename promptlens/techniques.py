"""Prompt-engineering techniques as code. Each one is a transformation we wrote: no AI rewrites anything here.

Every function takes the prompt text and returns {"text": new_text, "changed": bool, "note": why-or-why-not}."""
import re

from promptlens import core, lint

SELF_CHECK = "Before you answer, check your answer against the instructions above and fix anything that does not match."
STEP_BY_STEP = "Think through the problem step by step before giving your answer."
FEW_SHOT = "Example:\nInput: [your example input]\nOutput: [the output you want]"
FORMATS = {
    "json": "Return the answer as valid JSON only, with no text outside the JSON.",
    "table": "Present the answer as a table with one row per item.",
    "bullets": "Give the answer as bullet points, one idea per bullet.",
    "steps": "Give the answer as numbered steps in the order they should be done.",
}
FENCE_RE = re.compile(r'```.*?```|""".*?"""', re.S)
HEADER_RE = re.compile(r"^(?:Role|Context|Task|Constraints|Output format|Examples|Input):", re.M)
_SPLIT = re.compile(r"\s+(?:and then|and also|then|also|and)\s+(?=(?:" + "|".join(sorted(lint.COMMAND_VERBS)) + r")\b)", re.I)


def _result(text: str, original: str, note: str) -> dict:
    return {"text": text, "changed": text != original, "note": note}


def add_role(prompt: str) -> dict:
    prompt = core.validate_prompt(prompt)
    parts = lint.parse(prompt)
    if parts["has"]["role"]:
        return _result(prompt, prompt, "The prompt already starts with a role.")
    task_type, domain = lint.classify(prompt)
    role = lint.ROLE_BY_DOMAIN.get(domain) or lint.ROLE_BY_TASK.get(task_type) or "You are a knowledgeable assistant."
    return _result(role + "\n" + prompt, prompt, "Role prompting: a persona selects the expertise and register.")


def add_few_shot(prompt: str) -> dict:
    prompt = core.validate_prompt(prompt)
    if lint.parse(prompt)["has"]["examples"]:
        return _result(prompt, prompt, "The prompt already contains an example.")
    return _result(prompt.rstrip() + "\n\n" + FEW_SHOT, prompt, "Few-shot prompting: fill in the brackets with one worked example.")


def add_chain_of_thought(prompt: str) -> dict:
    prompt = core.validate_prompt(prompt)
    if lint.COT_RE.search(prompt):
        return _result(prompt, prompt, "The prompt already asks for step-by-step reasoning.")
    return _result(prompt.rstrip() + "\n\n" + STEP_BY_STEP, prompt, "Chain of thought: reasoning before the answer reduces mistakes on multi-step tasks.")


def add_output_format(prompt: str, kind: str | None = None) -> dict:
    prompt = core.validate_prompt(prompt)
    if lint.parse(prompt)["has"]["output_format"]:
        return _result(prompt, prompt, "The prompt already names an output format.")
    task_type, domain = lint.classify(prompt)
    line = FORMATS.get(kind or "") or lint.FORMAT_BY_DOMAIN.get(domain) or lint.FORMAT_BY_TASK.get(task_type) or FORMATS["bullets"]
    return _result(prompt.rstrip() + "\n\n" + line, prompt, "Output format: stating the shape of the answer makes it predictable and checkable.")


def add_self_check(prompt: str) -> dict:
    prompt = core.validate_prompt(prompt)
    if SELF_CHECK in prompt:
        return _result(prompt, prompt, "A self-check line is already there.")
    return _result(prompt.rstrip() + "\n\n" + SELF_CHECK, prompt, "Self-verification: asking the AI to check its own answer against the constraints.")


def delimit(prompt: str) -> dict:
    """Fence the longest pasted paragraph so the AI can tell your data from your instructions."""
    prompt = core.validate_prompt(prompt)
    paragraphs = re.split(r"\n\s*\n", prompt)
    if lint.parse(prompt)["delimited"]:
        return _result(prompt, prompt, "The prompt already fences its data.")
    if len(paragraphs) < 2:
        return _result(prompt, prompt, "Put the text you want processed in its own paragraph (after a blank line), then try again.")
    longest = max(paragraphs, key=len)
    fenced = '"""\n' + longest.strip() + '\n"""'
    return _result(prompt.replace(longest, fenced, 1), prompt, "Delimiters keep data separate from instructions (and blunt prompt injection).")


def number_steps(prompt: str) -> dict:
    """Turn 'do A and then B' into a numbered list so each task gets done."""
    prompt = core.validate_prompt(prompt)
    out, changed = [], False
    for s in lint.split_sentences(prompt):
        pieces = _SPLIT.split(s["text"].rstrip(".!? "))
        if len(pieces) > 1:
            changed = True
            out.append("Do the following in order:\n" + "\n".join(f"{i}. {p[0].upper() + p[1:]}" for i, p in enumerate(pieces, 1)))
        else:
            out.append(s["text"])
    text = "\n".join(out) if changed else prompt
    return _result(text, prompt, "Task decomposition: one numbered step per task." if changed else "No sentence asks for two things at once.")


def restructure(prompt: str) -> dict:
    """The prompt formatter: clean filler, then rebuild in a proven order: Role, Context, Task, Constraints, Output format, Examples, Input."""
    prompt = core.validate_prompt(prompt)
    if HEADER_RE.search(prompt):  # already in the Role/Context/Task/... layout: restructuring twice must not nest it
        return _result(prompt, prompt, "The prompt is already structured.")
    cuts = [s for s in lint.analyze(prompt)["suggestions"] if s["kind"] == "cut"]
    cleaned = core.apply(prompt, cuts) if cuts else prompt
    blocks = FENCE_RE.findall(cleaned)  # fenced data first, so a blank line inside it cannot split it
    paragraphs = [p for p in re.split(r"\n\s*\n", FENCE_RE.sub("\n\n", cleaned)) if p.strip()]
    data = blocks + [p for p in paragraphs if len(p) > 300]
    instructions = " ".join(p.strip() for p in paragraphs if p not in data)
    sections = {"Role": [], "Context": [], "Task": [], "Constraints": [], "Output format": [], "Examples": []}
    sentences = lint.split_sentences(instructions)
    for i, s in enumerate(sentences):
        if s["text"].endswith(":") and i + 1 < len(sentences) and lint.LIST_ITEM.match(sentences[i + 1]["text"]):
            continue  # "Do the following in order:" only introduces a list; the numbering says it already
        s = {**s, "text": re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", s["text"])}  # restructure numbers items itself
        labels = set(lint._labels(s["text"]))
        for label, section in (("role", "Role"), ("example", "Examples"), ("format", "Output format"),
                               ("task", "Task"), ("constraint", "Constraints")):
            if label in labels:
                sections[section].append(s["text"])
                break
        else:
            sections["Context"].append(s["text"])
    lines = []
    for name, items in sections.items():
        if not items:
            continue
        if name in ("Constraints",) or (name == "Task" and len(items) > 1):
            lines.append(f"{name}:\n" + "\n".join(f"- {i}" if name == "Constraints" else f"{n}. {i}" for n, i in enumerate(items, 1)))
        else:
            lines.append(f"{name}: " + " ".join(items))
    for block in data:
        body = block.strip()
        lines.append("Input:\n" + (body if '"""' in body or "```" in body else '"""\n' + body + '\n"""'))
    text = "\n\n".join(lines) if lines else prompt
    return _result(text, prompt, "Reordered into Role, Context, Task, Constraints, Output format, Examples, Input.")


# name -> (button label, principle, function)
TECHNIQUES = {
    "restructure": ("Restructure", "structure", restructure),
    "role": ("+ Role", "role", add_role),
    "few_shot": ("+ Example (few-shot)", "examples", add_few_shot),
    "cot": ("+ Step by step", "chain of thought", add_chain_of_thought),
    "format": ("+ Output format", "output format", add_output_format),
    "self_check": ("+ Self-check", "chain of thought", add_self_check),
    "delimit": ("Fence pasted text", "structure", delimit),
    "steps": ("Number the tasks", "task clarity", number_steps),
}


def apply(name: str, prompt: str) -> dict:
    if name not in TECHNIQUES:
        raise ValueError(f"Unknown technique '{name}'. Choose one of: {', '.join(TECHNIQUES)}.")
    return TECHNIQUES[name][2](prompt)
