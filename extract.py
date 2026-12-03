"""Phase 1: turn a photo of a maths question + handwritten attempt into structured steps."""

import hashlib
import json
import os
import sys

from llm import LLMError, ask_json, default_backend

# Windows consoles default to cp1252, which can't print symbols like θ or √.
sys.stdout.reconfigure(encoding="utf-8")

PROMPT = """You are transcribing a photo of a Class 10 student's maths work.
The photo contains the question and the student's handwritten attempt.

Transcribe what the student ACTUALLY wrote, line by line, including their mistakes.
Do NOT correct anything. Do NOT solve the problem. Do NOT add steps that are not on the page.
If a line is wrong, copy it wrong.

Return ONLY a JSON object with this exact shape:
{
  "question": "<the question as text>",
  "steps": [
    {"line_no": 1, "written_text": "<exactly what the student wrote on this line>", "sympy_expr": "<SymPy version or null>"}
  ]
}

Rules for the fields:
- "question": the question text as written on the page. If there is a "Given:" line (or similar
  data such as "a = 3, d = 2"), add it to the end of the question, NOT to the steps.
- "steps": one entry per line of the student's working, in order, starting at line_no 1.
  Leave out labels like "Step 1:" or "Answer:", but keep everything else on the line.
- "written_text": plain text. Use ^ for powers, / for fractions, sqrt() for roots.
- "sympy_expr": the same line as a string SymPy's sympify() can parse, written exactly as
  the student wrote it (mistakes included). Use * for multiplication and ** for powers.
  Write an equation as Eq(left, right). If the line has several equations joined by "or",
  write them as a list, e.g. [Eq(x + 2, 0), Eq(x + 3, 0)].
  Use null if the line is words, not maths.
- A line that starts with "=" continues the previous line's expression. Its sympy_expr is
  Eq(<previous line's expression>, <this line's expression>), e.g. after "a^(3+2)" the line
  "= a^6" becomes Eq(a**(3+2), a**6). Its written_text stays as written, e.g. "= a^6".
- Drop end marks that are not maths, such as "//", "||" or "∴", from both fields.
"""

MAX_ATTEMPTS = 2  # one try plus one retry if the JSON parses but has the wrong shape

# Reading an image is the most expensive call, so each image is read once and remembered.
CACHE_FILE = os.path.join(".cache", "extractions.json")


def _validate(data):
    """Check the model's reply has the shape later phases rely on, and tidy it."""
    if not isinstance(data.get("question"), str):
        raise ValueError("'question' missing or not a string")
    if not isinstance(data.get("steps"), list) or not data["steps"]:
        raise ValueError("'steps' missing or empty")

    steps = []
    for i, step in enumerate(data["steps"], start=1):
        if not isinstance(step, dict) or not isinstance(step.get("written_text"), str):
            raise ValueError(f"step {i} has no 'written_text'")
        expr = step.get("sympy_expr")
        # Models sometimes return a real list for "or" lines; keep it as a string for SymPy.
        if isinstance(expr, list):
            expr = "[" + ", ".join(str(e) for e in expr) + "]"
        if expr is not None and not isinstance(expr, str):
            expr = str(expr)
        if isinstance(expr, str) and expr.strip().lower() in ("", "null", "none"):
            expr = None
        # Renumber ourselves so line_no is always 1..n regardless of what the model sent.
        steps.append({"line_no": i, "written_text": step["written_text"].strip(), "sympy_expr": expr})

    return {"question": data["question"].strip(), "steps": steps}


def cache_key(image_path, backend=None):
    """Same photo + same backend + same prompt = same transcription, whatever the file is called."""
    with open(image_path, "rb") as f:
        image_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    prompt_hash = hashlib.md5(PROMPT.encode()).hexdigest()[:8]
    return f"{backend or default_backend()}:{prompt_hash}:{image_hash}"


def load_cache():
    if os.path.isfile(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_to_cache(key, result):
    cache = load_cache()
    cache[key] = result
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def extract_steps(image_path, backend=None, use_cache=True):
    """Return {"question", "steps"} on success, or {"error": "..."} on failure. Never raises.

    backend is "groq", "gemini" or "ollama"; None means LLM_BACKEND from .env.
    use_cache=False forces a fresh read (compare.py does this to time the models).
    """
    if not os.path.isfile(image_path):
        return {"error": f"Image not found: {image_path}"}

    key = cache_key(image_path, backend)
    if use_cache:
        cached = load_cache().get(key)
        if cached:
            return cached

    result = _read_image(image_path, backend)
    if use_cache and "error" not in result:  # failures aren't cached, so the next try asks again
        _save_to_cache(key, result)
    return result


def _read_image(image_path, backend):
    last_problem = ""
    for _ in range(MAX_ATTEMPTS):
        try:
            data = ask_json(PROMPT, image_path=image_path, backend=backend)
        except LLMError as e:
            return {"error": str(e)}
        try:
            return _validate(data)
        except ValueError as e:
            last_problem = str(e)

    return {"error": f"model returned the wrong JSON shape after {MAX_ATTEMPTS} attempts ({last_problem})"}


def rebuild_sympy(steps, changed_line_nos, backend=None):
    """After the student edits lines, redo sympy_expr for just those lines in one text-only call.

    Returns {"steps": [...]} or {"error": "..."}. Lines not in changed_line_nos are left alone.
    """
    working = "\n".join(f"Line {s['line_no']}: {s['written_text']}" for s in steps)
    wanted = ", ".join(str(n) for n in changed_line_nos)
    prompt = f"""A student's maths working, line by line:
{working}

Write lines {wanted} as SymPy strings, exactly as written (mistakes included, do not correct them).
Use * and **, Eq(left, right) for equations, a list like [Eq(x + 2, 0), Eq(x + 3, 0)] for "or".
A line starting with "=" continues the previous line: write Eq(<previous expression>, <this expression>).
Use null for a line that is words, not maths.
Return ONLY JSON: {{"sympy": {{"<line number>": "<SymPy string or null>"}}}}"""
    try:
        data = ask_json(prompt, backend=backend)
    except LLMError as e:
        return {"error": str(e)}

    new_exprs = data.get("sympy") if isinstance(data.get("sympy"), dict) else {}
    updated = []
    for step in steps:
        step = dict(step)
        if step["line_no"] in changed_line_nos:
            expr = new_exprs.get(str(step["line_no"]))
            # Same tidying as _validate: "null" strings become None.
            step["sympy_expr"] = None if expr in (None, "", "null", "None") else str(expr)
        updated.append(step)
    return {"steps": updated}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract.py <image_path> [groq|gemini|ollama]")
        sys.exit(1)
    result = extract_steps(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(result, indent=2, ensure_ascii=False))
