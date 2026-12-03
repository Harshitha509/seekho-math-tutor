"""One place to talk to a model, whichever backend is chosen in .env (LLM_BACKEND).

Every other module calls ask_json(); none of them know which provider is behind it.
"""

import base64
import json
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

BACKENDS = ["groq", "gemini", "ollama"]

# Groq's free-tier limits are per model, so reading images and the text work use different models.
GROQ_VISION_DEFAULT = "qwen/qwen3.8-27b"
GROQ_TEXT_DEFAULT = "openai/gpt-oss-120b"

# Token usage of every call made in this process, so we can see what a demo costs.
USAGE_LOG = []
MAX_RETRIES = 4
# If a provider says "come back in an hour", that's a daily quota, not a blip; give up instead.
MAX_WAIT_SECONDS = 90


class LLMError(Exception):
    pass


def default_backend():
    return os.getenv("LLM_BACKEND", "groq").strip().lower()


def _require(name):
    value = os.getenv(name)
    if not value:
        raise LLMError(f"{name} is not set in .env")
    return value


def _mime(image_path):
    return "image/png" if image_path.lower().endswith(".png") else "image/jpeg"


# ---------- one function per backend: (prompt, image_path or None) -> raw text ----------

def _call_groq(prompt, image_path):
    from openai import OpenAI

    # max_retries=0 because we do our own retries below, the same way for every backend.
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=_require("GROQ_API_KEY"), max_retries=0)
    content = [{"type": "text", "text": prompt}]
    if image_path:
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{_mime(image_path)};base64,{encoded}"}})

    if image_path:
        model = os.getenv("GROQ_VISION_MODEL", GROQ_VISION_DEFAULT)
    else:
        model = os.getenv("GROQ_TEXT_MODEL", GROQ_TEXT_DEFAULT)
    extra = {}
    if "gpt-oss" in model:
        # A reasoning model: its thinking tokens count against the daily budget, so keep them short.
        extra["reasoning_effort"] = "low"

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        response_format={"type": "json_object"},
        temperature=0,
        **extra,
    )
    usage = response.usage
    USAGE_LOG.append({"model": model, "prompt": usage.prompt_tokens, "completion": usage.completion_tokens,
                      "total": usage.total_tokens})
    return response.choices[0].message.content


def _call_gemini(prompt, image_path):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_require("GEMINI_API_KEY"))
    contents = [prompt]
    if image_path:
        with open(image_path, "rb") as f:
            contents.insert(0, types.Part.from_bytes(data=f.read(), mime_type=_mime(image_path)))

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
    )
    return response.text


def _call_ollama(prompt, image_path):
    import ollama

    message = {"role": "user", "content": prompt}
    if image_path:
        message["images"] = [image_path]
    response = ollama.chat(
        model=_require("OLLAMA_MODEL"),
        messages=[message],
        format="json",
        options={"temperature": 0},
    )
    return response["message"]["content"]


CALLERS = {"groq": _call_groq, "gemini": _call_gemini, "ollama": _call_ollama}


# ---------- retries ----------

def _status_code(error):
    # Each SDK names it differently: openai -> status_code, google-genai -> code, ollama -> status_code.
    for attr in ("status_code", "code"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
    return None


def _retry_after(error):
    """Seconds the server asked us to wait, if it said so."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    value = headers.get("retry-after")
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    # Gemini puts it in the error body instead, e.g. "retryDelay': '56101s'".
    match = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+(?:\.\d+)?)s", str(error))
    return float(match.group(1)) if match else None


def _call_with_retries(backend, prompt, image_path):
    for attempt in range(MAX_RETRIES + 1):
        try:
            return CALLERS[backend](prompt, image_path)
        except LLMError:
            raise
        except Exception as e:
            code = _status_code(e)
            if code not in (429, 503) or attempt == MAX_RETRIES:
                raise LLMError(f"{backend} call failed: {type(e).__name__}: {e}") from e
            wait = _retry_after(e)
            if wait is None:
                wait = 2 ** (attempt + 1)  # 2, 4, 8, 16 seconds
            if wait > MAX_WAIT_SECONDS:
                # Keep the provider's own words: "tokens per day" and "per minute" need different fixes.
                raise LLMError(f"{backend} rate limit, retry in {wait / 60:.0f} min: {str(e)[:300]}") from e
            time.sleep(wait)


def _parse_json(text):
    # Some models still wrap JSON in ``` fences or emit <think> blocks before it.
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def ask_json(prompt, image_path=None, backend=None):
    """Ask the model and return its reply as a dict. Retries once on bad JSON; raises LLMError."""
    backend = backend or default_backend()
    if backend not in CALLERS:
        raise LLMError(f"Unknown backend '{backend}'. Use one of: {', '.join(BACKENDS)}")

    problem = ""
    for _ in range(2):
        raw = _call_with_retries(backend, prompt, image_path)
        try:
            return _parse_json(raw)
        except (json.JSONDecodeError, ValueError) as e:
            problem = str(e)
    raise LLMError(f"{backend} returned invalid JSON twice ({problem})")
