"""The only module that touches the network: cache, retry, JSON validation, demo mode."""
import hashlib
import json
import os
import re
import time
from typing import Callable

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError

from promptlens import config

load_dotenv()
DEMO = os.getenv("PROMPTLENS_DEMO") == "1"  # replay cache only; the UI may flip this


class LLMError(Exception):
    pass


class DemoMiss(LLMError):
    pass


class RateLimited(Exception):
    pass


class DailyLimit(LLMError):
    """Free-tier daily quota used up. Retrying is pointless until it resets."""


_clients: dict[str, OpenAI] = {}


def _call_api(role: str, messages: list[dict], temperature: float, json_mode: bool) -> tuple[str, int]:
    cfg = config.ROLES[role]
    key = os.getenv(cfg["key_env"])
    if not key:
        raise LLMError(f"{cfg['key_env']} is not set. Put it in .env (see .env.example).")
    if role not in _clients:
        # SDK defaults (600s timeout, 2 silent retries) froze batch runs for up to 30 min on one stalled request.
        # Fail fast instead; chat() retries with its own backoff.
        _clients[role] = OpenAI(base_url=cfg["base_url"], api_key=key, timeout=90, max_retries=0)
    kwargs = {"model": cfg["model"], "messages": messages, "temperature": temperature}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if cfg.get("extra"):
        kwargs["extra_body"] = cfg["extra"]
    try:
        resp = _clients[role].chat.completions.create(**kwargs)
    except RateLimitError as e:
        msg = str(e)
        if "per day" in msg or "(TPD)" in msg or "(RPD)" in msg:
            wait = re.search(r"try again in ([0-9hms.]+)", msg)
            raise DailyLimit(f"Daily free-tier limit reached for {cfg['model']} ({role}). "
                             f"Try again in {wait.group(1) if wait else 'a while'}. Finished work is saved.") from e
        raise RateLimited() from e
    except (APITimeoutError, APIConnectionError) as e:  # transient: back off and retry
        raise RateLimited() from e
    except Exception as e:
        raise LLMError(f"API call failed ({cfg['model']}): {e}") from e
    return resp.choices[0].message.content or "", resp.usage.total_tokens if resp.usage else 0


def _path(role, system, user, run, json_mode):
    cfg = config.ROLES[role]
    raw = json.dumps([cfg["model"], cfg["temperature"], cfg.get("extra", {}), system, user, run, json_mode])
    return config.CACHE_DIR / f"{hashlib.sha256(raw.encode()).hexdigest()}.json"


def _call_with_backoff(role: str, messages: list[dict], json_mode: bool) -> tuple[str, int]:
    for attempt in range(5):
        try:
            return _call_api(role, messages, config.ROLES[role]["temperature"], json_mode)
        except RateLimited:
            if attempt == 4:
                raise LLMError("Rate limit or network timeout 5 times in a row. Re-run later; cached work is kept.")
            time.sleep(min(2 ** attempt * 5, 60))  # 5+10+20+40s: spans a free-tier per-minute window


def chat(role: str, system: str, user: str, *, run: int = 0, json_mode: bool = False) -> dict:
    path = _path(role, system, user, run, json_mode)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:  # truncated write: treat as a miss so it can never wedge the app
            path.unlink(missing_ok=True)
    if DEMO:
        raise DemoMiss("Not in the demo cache. Pick one of the example prompts.")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    for _ in range(3):  # a reasoning model can spend every token thinking and return nothing
        text, tokens = _call_with_backoff(role, messages, json_mode)
        if text.strip():
            break
    else:
        raise LLMError("The model returned an empty answer 3 times (its hidden reasoning used the whole token budget).")
    out = {"text": text, "tokens": tokens}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    os.replace(tmp, path)  # atomic: a crash never leaves half a cache file
    return out


def chat_json(role: str, system: str, user: str, validate: Callable[[dict], None] | None = None) -> dict:
    last, bad_runs = None, []
    for run in (0, 1):  # retry passes run=1 so it never re-reads the bad cached answer
        out = chat(role, system, user, run=run, json_mode=True)
        try:
            data = json.loads(out["text"])
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            if validate:
                validate(data)
            return data
        except (ValueError, KeyError, TypeError) as e:
            last = e
            bad_runs.append(run)
    for run in bad_runs:  # only when both attempts failed: a rerun must call the API again
        _path(role, system, user, run, True).unlink(missing_ok=True)
    raise LLMError(f"The model returned unusable JSON twice (invalid, or failed the checks): {last}")
