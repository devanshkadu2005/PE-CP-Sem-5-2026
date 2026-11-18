"""A small model on this laptop (Ollama). It only ANSWERS prompts so our code can check the answers. It never analyzes,
scores or rewrites anything. Standard library only; nothing leaves the machine."""
import json
import urllib.error
import urllib.request

MODEL = "qwen2.5:1.5b"
URL = "http://127.0.0.1:11434"


class LocalModelError(Exception):
    pass


def _post(path: str, body: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:  # Ollama is up but refused: usually a missing model or too little memory
        raise LocalModelError(f"Ollama returned an error ({e.code}). Is the model installed, and is there enough free memory?") from e
    except TimeoutError as e:
        raise LocalModelError("The local model took too long to answer.") from e
    except (urllib.error.URLError, ConnectionError) as e:  # not running, or it dropped the connection
        raise LocalModelError("Ollama is not running. Start it with `ollama serve` (or open the Ollama app) and try again.") from e


def available(model: str = MODEL) -> bool:
    try:
        return any(m.get("name", "").startswith(model) for m in _post("/api/tags").get("models", []))
    except LocalModelError:
        return False


def ask(prompt: str, *, seed: int = 0, num_predict: int = 250, temperature: float = 0.7, model: str = MODEL) -> str:
    if not available(model):
        raise LocalModelError(f"The local model '{model}' is not installed. Run: ollama pull {model}")
    out = _post("/api/generate", {"model": model, "prompt": prompt, "stream": False,
                                  "options": {"seed": seed, "temperature": temperature, "num_predict": num_predict}})
    text = (out.get("response") or "").strip()
    if not text:
        raise LocalModelError("The local model returned an empty answer.")
    return text


def compare(original: str, edited: str, runs: int = 3, ask_fn=None) -> dict:
    """Run both prompts through the local model, then let OUR CODE check each answer.

    Two views: (1) the limits and formats the EDITED prompt states (did the model follow what you added?), and
    (2) the user's OWN limits from the ORIGINAL prompt (did the edit keep, or break, what the user asked for?)."""
    from promptlens import compliance, lint

    ask_fn = ask_fn or ask
    constraints = compliance.constraints_of(edited)
    own = compliance.constraints_of(original)
    rows, passed, own_passed = [], {"original": [], "edited": []}, {"original": [], "edited": []}
    for i in range(runs):
        a, b = ask_fn(original, seed=i), ask_fn(edited, seed=i)
        ca, cb = compliance.check(a, constraints), compliance.check(b, constraints)
        oa, ob = compliance.check(a, own), compliance.check(b, own)
        passed["original"] += [r["passed"] for r in ca]
        passed["edited"] += [r["passed"] for r in cb]
        own_passed["original"] += [r["passed"] for r in oa]
        own_passed["edited"] += [r["passed"] for r in ob]
        rows.append({"answer_original": a, "answer_edited": b, "checks_original": ca, "checks_edited": cb,
                     "own_checks_original": oa, "own_checks_edited": ob,
                     "words_original": compliance.count("word", a), "words_edited": compliance.count("word", b)})
    rate = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    return {"constraints": constraints, "own_constraints": own, "runs": rows,
            "compliance_original": rate(passed["original"]), "compliance_edited": rate(passed["edited"]),
            "own_rate_original": rate(own_passed["original"]), "own_rate_edited": rate(own_passed["edited"]),
            "tokens_prompt_original": lint.estimate_tokens(original), "tokens_prompt_edited": lint.estimate_tokens(edited)}
