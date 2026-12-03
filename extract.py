"""Phase 1: turn a photo of a maths question + handwritten attempt into structured steps."""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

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
"""

MAX_ATTEMPTS = 2  # one try plus one retry, as the model occasionally returns malformed JSON


def _call_ollama(image_path):
    import ollama

    model = os.getenv("OLLAMA_MODEL")
    if not model:
        raise RuntimeError("OLLAMA_MODEL is not set in .env")
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": PROMPT, "images": [image_path]}],
        format="json",
        # Low temperature: we want a faithful copy, not creativity.
        options={"temperature": 0},
    )
    return response["message"]["content"]


def _call_gemini(image_path):
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    client = genai.Client(api_key=api_key)

    with open(image_path, "rb") as f:
        image_bytes = f.read()
    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"),
        contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime), PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0,
        ),
    )
    return response.text


BACKENDS = {"ollama": _call_ollama, "gemini": _call_gemini}


def _validate(raw_text):
    """Parse the model's reply and check it has the shape later phases rely on."""
    data = json.loads(raw_text)

    if not isinstance(data, dict):
        raise ValueError("top level is not a JSON object")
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


def extract_steps(image_path, backend="gemini"):
    """Return {"question", "steps"} on success, or {"error": "..."} on failure. Never raises."""
    if backend not in BACKENDS:
        return {"error": f"Unknown backend '{backend}'. Use one of: {', '.join(BACKENDS)}"}
    if not os.path.isfile(image_path):
        return {"error": f"Image not found: {image_path}"}

    last_problem = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw = BACKENDS[backend](image_path)
        except Exception as e:
            # Connection/auth problems won't fix themselves on a retry, so stop here.
            return {"error": f"{backend} call failed: {type(e).__name__}: {e}"}
        try:
            return _validate(raw)
        except (json.JSONDecodeError, ValueError) as e:
            last_problem = str(e)

    return {"error": f"{backend} returned invalid JSON after {MAX_ATTEMPTS} attempts ({last_problem})"}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract.py <image_path> [ollama|gemini]")
        sys.exit(1)
    result = extract_steps(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gemini")
    print(json.dumps(result, indent=2, ensure_ascii=False))
