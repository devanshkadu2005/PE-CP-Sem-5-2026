from pathlib import Path

GROQ_URL = "https://api.groq.com/openai/v1"

# One entry per role; any role can point at another OpenAI-compatible endpoint.
# analyzer and judge must stay in different model families (judge bias control).
ROLES = {
    "analyzer": {"model": "llama-3.3-70b-versatile", "base_url": GROQ_URL, "key_env": "GROQ_API_KEY", "temperature": 0},
    "target": {"model": "llama-3.1-8b-instant", "base_url": GROQ_URL, "key_env": "GROQ_API_KEY", "temperature": 0.7},
    "judge": {"model": "openai/gpt-oss-120b", "base_url": GROQ_URL, "key_env": "GROQ_API_KEY", "temperature": 0},
}

RUNS = 3
MAX_PROMPT_CHARS = 4000
CACHE_DIR = Path("cache")
