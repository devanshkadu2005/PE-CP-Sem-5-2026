"""Local server for the PromptLens editor: python server.py  ->  http://127.0.0.1:8600

Standard library only. Serves static/editor.html and a small JSON API over our own code (promptlens.lint,
promptlens.techniques, promptlens.compliance). The only model involved is a small one running on this computer."""
import argparse
import csv
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from promptlens import config, core, lint, local, techniques

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "static" / "editor.html"
EXAMPLES = ROOT / "data" / "prompts.csv"
MAX_BODY = 1_000_000


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' is required.")
    return value


def api_suggest(body: dict) -> dict:
    result = lint.analyze(_text(body, "prompt"))  # rules only: instant, offline, no AI
    result["weights"] = config.WEIGHTS.get(result["task_type"], config.WEIGHTS["other"])  # for the 'not needed' chips
    return result


def api_technique(body: dict) -> dict:
    return techniques.apply(_text(body, "name"), _text(body, "prompt"))


def api_test(body: dict) -> dict:
    return local.compare(core.validate_prompt(_text(body, "original")), core.validate_prompt(_text(body, "edited")))


def api_apply(body: dict) -> dict:
    """Apply chosen suggestions to the text exactly as it is in the editor (the page re-locates their positions first),
    so the page has no editing logic of its own to keep in step with core.apply."""
    prompt = _text(body, "prompt")
    if not prompt.strip() or len(prompt) > config.MAX_PROMPT_CHARS:
        raise ValueError(f"The text must be between 1 and {config.MAX_PROMPT_CHARS} characters.")
    suggestions = body.get("suggestions")
    if not isinstance(suggestions, list) or len(suggestions) > 100:
        raise ValueError("'suggestions' must be a list of at most 100.")
    for s in suggestions:
        if not (isinstance(s, dict) and isinstance(s.get("id"), str) and s.get("kind") in ("cut", "replace", "fix", "add")
                and (s.get("replacement") is None or isinstance(s["replacement"], str))):
            raise ValueError("Each suggestion needs a text id, a kind, and a text (or null) replacement.")
        if s["kind"] == "add":
            if s.get("position") not in ("start", "end"):
                raise ValueError("An 'add' suggestion needs position 'start' or 'end'.")
        elif not (type(s.get("start")) is int and type(s.get("end")) is int and 0 <= s["start"] <= s["end"] <= len(prompt)):
            raise ValueError("start and end must be integers with 0 <= start <= end <= the text length.")
    ids = body.get("ids")
    if ids is not None and not (isinstance(ids, list) and all(isinstance(i, str) for i in ids)):
        raise ValueError("'ids' must be a list of text ids.")
    return {"text": core.apply(prompt, suggestions, set(ids) if ids is not None else None)}


ROUTES = {"/api/suggest": api_suggest, "/api/technique": api_technique, "/api/test": api_test, "/api/apply": api_apply}


def example_prompts() -> list[dict]:
    """The team's prompts (data/prompts.csv), for the 'load an example' picker."""
    if not EXAMPLES.exists():
        return []
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with EXAMPLES.open(encoding=encoding, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    else:
        return []
    out = []
    for row in rows:
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        prompt = row.get("prompt") or row.get("prompt_text") or row.get("text") or ""
        if prompt:
            out.append({"prompt": prompt, "domain": row.get("domain", "").lower(), "quality": row.get("quality", "").lower()})
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _local_host(self) -> bool:
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self._local_host():  # DNS-rebinding guard
            return self._json(403, {"error": "Forbidden"})
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/examples":
            self._json(200, {"prompts": example_prompts()})
        elif self.path == "/api/techniques":
            self._json(200, {"techniques": [{"name": n, "label": label, "principle": p}
                                            for n, (label, p, _) in techniques.TECHNIQUES.items()]})
        elif self.path == "/api/state":
            self._json(200, {"local_model": local.available()})
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        try:
            # Read the body first, always: refusing a request with unread data can reset the connection, and the
            # client would see a network error instead of our answer.
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= MAX_BODY:
                raise ValueError("Request too large or malformed.")
            raw = self.rfile.read(length)
            if not self._local_host():
                return self._json(403, {"error": "Forbidden"})
            # Browsers only send application/json cross-origin after a permission check, so other web pages
            # cannot make this server run the local model.
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                return self._json(415, {"error": "Content-Type must be application/json."})
            route = ROUTES.get(self.path)
            if route is None:
                return self._json(404, {"error": "Not found"})
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                raise ValueError("Request body is not valid JSON.")
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            self._json(200, route(body))
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except local.LocalModelError as e:
            self._json(503, {"error": str(e)})
        except Exception:  # never a traceback page, and the server keeps serving
            self._json(500, {"error": "Something went wrong on the server. Check the terminal and try again."})


def make_server(port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)  # local only


def main() -> None:
    parser = argparse.ArgumentParser(prog="server.py")
    parser.add_argument("--port", type=int, default=8600)
    args = parser.parse_args()
    httpd = make_server(args.port)
    print(f"PromptLens: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    if not local.available():
        print("Note: the small local model is not available, so 'Test my edits' will not work until you run: "
              f"ollama pull {local.MODEL}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
