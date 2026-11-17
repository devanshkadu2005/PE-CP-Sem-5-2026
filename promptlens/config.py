from pathlib import Path

MAX_PROMPT_CHARS = 4000

ITEMS = ["role", "context", "task", "constraints", "output_format", "examples"]
TASK_TYPES = ["qa", "creative", "code", "summarization", "data_analysis", "other"]

# Weight 0 means "not needed for this task type" (shown as such, never as a miss).
WEIGHTS = {
    "qa":            {"role": 0, "context": 1, "task": 3, "constraints": 1, "output_format": 0, "examples": 0},
    "creative":      {"role": 1, "context": 2, "task": 3, "constraints": 2, "output_format": 1, "examples": 0},
    "code":          {"role": 1, "context": 2, "task": 3, "constraints": 2, "output_format": 1, "examples": 1},
    "summarization": {"role": 0, "context": 2, "task": 3, "constraints": 2, "output_format": 2, "examples": 0},
    "data_analysis": {"role": 1, "context": 3, "task": 3, "constraints": 1, "output_format": 2, "examples": 1},
    "other":         {"role": 1, "context": 2, "task": 3, "constraints": 1, "output_format": 1, "examples": 1},
}

VAGUE_WORDS = {"something", "stuff", "good", "nice", "etc", "things", "some", "better"}
FORMAT_HINTS = {"list", "table", "json", "bullet", "bullets", "words", "paragraph", "steps", "format"}

# The only tags a suggestion may carry: every edit the editor offers is named after a prompt-engineering principle.
PRINCIPLES = ["role", "context", "task clarity", "constraints", "output format", "examples", "ambiguity",
              "token economy", "chain of thought", "missing material", "structure"]
KINDS = ["fix", "cut", "replace", "add"]
