"""
Settings and request helpers for any OpenAI-compatible LLM server
(Ollama, vLLM, LM Studio, llama.cpp server, ...).

Everything is configured through environment variables; see .env.example.
"""
import os
import json
import re
import threading

import openai


def _env(name, default):
    # An empty variable (e.g. `FOO=` in a .env file) means "use the default".
    return os.environ.get(name) or default


BASE_URL = _env("LLM_BASE_URL", "http://localhost:11434/v1")
AGENT_MODEL = _env("LLM_MODEL", "qwen3.8:latest")      # drives self-improvement
SOLVER_MODEL = _env("LLM_SOLVER_MODEL", AGENT_MODEL)   # answers the task questions
EXTRA_MODELS = [m.strip() for m in _env("LLM_EXTRA_MODELS", "").split(",") if m.strip()]
AVAILABLE_MODELS = list(dict.fromkeys([AGENT_MODEL, SOLVER_MODEL, *EXTRA_MODELS]))

TIMEOUT = float(_env("LLM_TIMEOUT", "1800"))
MAX_CONCURRENCY = max(1, int(_env("LLM_MAX_CONCURRENCY", "2")))
REASONING_EFFORT = _env("LLM_REASONING_EFFORT", "")    # empty = model default
TOOL_CHOICE = _env("LLM_TOOL_CHOICE", "required")      # "omit" = don't send it

# The task evaluators start up to 48 threads. Hold the extra ones here so that
# time spent queueing does not count against the request timeout.
_slots = threading.BoundedSemaphore(MAX_CONCURRENCY)
_warned_models = set()

CONTINUE_PROMPT = "Continue improving the solver, following the system instructions. Use the provided tools."


def create_client(api_key=None):
    # Local servers ignore the key, but the client library requires one.
    return openai.OpenAI(
        base_url=BASE_URL,
        api_key=api_key or _env("LLM_API_KEY", "not-needed"),
        timeout=TIMEOUT,
        max_retries=int(_env("LLM_MAX_RETRIES", "1")),   # new
    )


def resolve_model(model):
    """Map unknown model names (e.g. a "gpt-4o" written by the agent) to AGENT_MODEL."""
    if not model:
        return AGENT_MODEL
    if model in AVAILABLE_MODELS:
        return model
    if model not in _warned_models:
        _warned_models.add(model)
        print(f"[llm] model '{model}' is not configured; using '{AGENT_MODEL}'")
    return AGENT_MODEL


def prepare_messages(messages):
    """
    Convert the history to plain dicts with a single leading system message.
    Some chat templates reject a second system message, and some (e.g. Qwen)
    reject a history with no user message, which happens once trimming has
    dropped the first one.
    """
    system_parts, others = [], []
    for message in messages:
        if not isinstance(message, dict):
            message = message.model_dump(exclude_none=True)
        role = message["role"]
        content = message.get("content")
        content = "" if content is None else str(content)
        if role == "system":
            system_parts.append(content)
            continue
        clean = {"role": role, "content": content}
        for key in ("tool_calls", "tool_call_id"):
            if message.get(key):
                clean[key] = message[key]
        others.append(clean)
    if not any(message["role"] == "user" for message in others):
        others.insert(0, {"role": "user", "content": CONTINUE_PROMPT})
    if system_parts:
        others.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return others


def create_completion(client, **kwargs):
    if REASONING_EFFORT:
        kwargs["extra_body"] = {"reasoning_effort": REASONING_EFFORT}
    with _slots:
        return client.chat.completions.create(**kwargs)


def parse_json(content):
    """Parse a JSON object, tolerating <think> blocks, code fences and surrounding text."""
    text = re.sub(r"^.*?</think>", "", content or "", flags=re.DOTALL).strip()
    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    return {"JSONDecodeError": content}
