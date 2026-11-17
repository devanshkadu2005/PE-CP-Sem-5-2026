"""Local server for the PromptLens editor: python server.py  ->  http://127.0.0.1:8600

Standard library only. Serves static/index.html and a small JSON API over promptlens.core."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from promptlens import config, core, llm

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "static" / "index.html"
RESULTS = ROOT / "results" / "results.jsonl"
MAX_BODY = 1_000_000


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str):
        raise ValueError(f"'{key}' is required.")
    return value


def api_suggest(body: dict) -> dict:
    result = core.suggest(_text(body, "prompt"))
    result["weights"] = config.WEIGHTS.get(result["task_type"], config.WEIGHTS["other"])  # for the 'not needed' chips
    return result


def api_compare(body: dict) -> dict:
    return core.compare(core.validate_prompt(_text(body, "original")), core.validate_prompt(_text(body, "improved")))


def api_demo(body: dict) -> dict:
    llm.DEMO = body.get("on") is True
    return {"demo": llm.DEMO}


ROUTES = {"/api/suggest": api_suggest, "/api/compare": api_compare, "/api/demo": api_demo}


def example_prompts() -> list[str]:
    """Prompts the batch has already analyzed: the ones demo mode can replay from the cache."""
    if not RESULTS.exists():
        return []
    prompts = []
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        try:
            prompt = json.loads(line)["prompt"]
        except (ValueError, KeyError):  # a line cut off by Ctrl+C
            continue
        if prompt not in prompts:
            prompts.append(prompt)
    return prompts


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
        elif self.path == "/api/state":
            self._json(200, {"demo": llm.DEMO})
        else:
            self._json(404, {"error": "Not found"})

    def do_POST(self):
        try:
            # Read the body first, always: refusing a request with unread data can reset the connection, and the
            # client would see a network error instead of our answer.
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("Request too large.")
            raw = self.rfile.read(length)
            if not self._local_host():
                return self._json(403, {"error": "Forbidden"})
            # Browsers only send application/json cross-origin after a permission check, so other web pages
            # cannot make this server spend the API key.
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
        except llm.DemoMiss as e:
            self._json(404, {"error": str(e)})
        except llm.DailyLimit as e:
            self._json(429, {"error": str(e)})
        except llm.LLMError as e:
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
    print(f"PromptLens editor: http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
