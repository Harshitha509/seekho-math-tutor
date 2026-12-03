"""Phase 2: find the first step where the student's reasoning broke.

SymPy decides whenever it can; Gemini is only asked about steps SymPy can't handle,
to classify the error, and to produce a hidden reference answer.
"""

import json
import os
import random
import re
import time

import sympy
from dotenv import load_dotenv
from sympy.core.parameters import evaluate

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
ERROR_TYPES = ["sign_error", "wrong_formula", "arithmetic", "concept", "other"]

# sympify() runs eval() under the hood, and these strings come from a model reading a photo.
# Only allow maths characters: no quotes, no dunder names, no attribute access.
SAFE_EXPR = re.compile(r"^[\w\s+\-*/^().,\[\]=]*$")

# Letters SymPy would otherwise treat as built-ins (E = 2.718..., I = sqrt(-1), N() and S()).
LOCALS = {name: sympy.Symbol(name) for name in ["E", "I", "N", "S", "O", "Q", "beta", "gamma"]}


# ---------- Gemini helpers ----------

def _ask_gemini(prompt):
    """Send a text prompt, get a JSON object back. Retries once on bad JSON, raises otherwise."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0),
            )
        except Exception as e:
            # 503 means Google is overloaded right now; worth one more try after a pause.
            if "503" in str(e) and attempt == 0:
                time.sleep(10)
                continue
            raise
        try:
            data = json.loads(response.text)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, TypeError):
            pass
    raise ValueError("Gemini did not return valid JSON")


def _steps_as_text(extracted):
    return "\n".join(f"Line {s['line_no']}: {s['written_text']}" for s in extracted["steps"])


def _ask_reference_and_judge(extracted):
    """One call for everything the LLM side needs before we know the wrong line.

    The free Gemini tier allows ~20 requests a day, so we don't make one call per step.
    The line verdicts are only used for lines SymPy can't decide.
    """
    prompt = f"""Question: {extracted['question']}
Student's working:
{_steps_as_text(extracted)}

Do two things.
A) Solve the question yourself (the student may be wrong).
B) For EACH line, say whether it is mathematically correct given the question (including any
   given values) and the line before it. Judge each line on its own: if an earlier line is wrong,
   judge the later line as if the earlier line were true.

Return ONLY JSON:
{{"question_sympy": "<the expression or equation the question asks about, as a SymPy string, or null>",
  "reference_answer": "<the correct final answer, plain text>",
  "reference_sympy": "<the correct final answer as a SymPy string, or null>",
  "line_correct": {{"1": true, "2": false, ...}}}}

SymPy rules: use * and **, write equations as Eq(left, right), several answers as a list
like [Eq(x, 2), Eq(x, 3)]. Use the same variable names the student uses (e.g. x, theta, a_10).
question_sympy is null unless the question itself contains an expression or equation."""
    return _ask_gemini(prompt)


def _classify_error(extracted, line_no, reference_answer):
    prompt = f"""Question: {extracted['question']}
Student's working:
{_steps_as_text(extracted)}

Line {line_no} is the first wrong line. The correct final answer is {reference_answer}.
Classify the mistake on line {line_no} as one of: {", ".join(ERROR_TYPES)}.
Return ONLY JSON:
{{"error_type": "<one of the types>",
  "explanation_for_tutor": "<one or two sentences: what the student did wrong and what they should have done>"}}"""
    data = _ask_gemini(prompt)
    error_type = data.get("error_type")
    if error_type not in ERROR_TYPES:
        error_type = "other"
    return error_type, str(data.get("explanation_for_tutor", ""))


# ---------- SymPy side ----------

def _parse(text):
    """Turn a SymPy string into ("eq", [lhs - rhs, ...]) or ("expr", value). None if it can't be parsed."""
    if not text or not SAFE_EXPR.match(text) or "__" in text:
        return None
    try:
        # evaluate(False) stops Eq(7*8, 54) collapsing straight to False, so we keep both sides.
        with evaluate(False):
            parsed = sympy.sympify(text.replace("^", "**"), locals=LOCALS)
    except Exception:
        return None

    items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    if len(items) == 1 and isinstance(items[0], sympy.Equality) and not items[0].free_symbols:
        # A line with no variables, like 7*8 = 54, is either simply false or stands for its value.
        lhs, rhs = items[0].lhs, items[0].rhs
        return ("expr", sympy.simplify(rhs)) if sympy.simplify(lhs - rhs) == 0 else ("false", None)
    if all(isinstance(item, sympy.Equality) for item in items):
        return ("eq", [sympy.simplify(item.lhs - item.rhs) for item in items])
    if len(items) == 1 and isinstance(items[0], sympy.Expr):
        return ("expr", sympy.simplify(items[0]))
    return None


def _same_value(a, b):
    diff = sympy.simplify(a - b)
    if diff == 0:
        return True
    if not diff.free_symbols:
        return False
    # simplify() can miss identities, so also test random numbers before calling them different.
    for _ in range(5):
        point = {s: random.uniform(0.3, 1.7) for s in diff.free_symbols}
        if abs(complex(diff.evalf(subs=point))) > 1e-9:
            return False
    return True


def _solutions(eq_items):
    symbol = list(eq_items[0].free_symbols)[0]
    found = set()
    for d in eq_items:
        found |= set(sympy.solve(d, symbol))
    return found


def sympy_equivalent(prev_text, cur_text, allow_dropped_roots=True):
    """True / False if SymPy can decide whether cur follows from prev, None if it can't."""
    prev, cur = _parse(prev_text), _parse(cur_text)
    if prev is None or cur is None:
        return None
    if prev[0] != cur[0] or prev[0] == "false":
        return None

    try:
        if prev[0] == "expr":
            if prev[1].free_symbols != cur[1].free_symbols:
                return None  # e.g. the student substituted given values; that needs context
            return _same_value(prev[1], cur[1])

        prev_syms = set().union(*(d.free_symbols for d in prev[1]))
        cur_syms = set().union(*(d.free_symbols for d in cur[1]))
        if prev_syms != cur_syms or len(prev_syms) != 1:
            return None  # only single-variable equations have a clear solution set
        before, after = _solutions(prev[1]), _solutions(cur[1])
        if allow_dropped_roots:
            # Dropping a root is allowed (c = 10 from c^2 = 100 in a length problem); gaining or changing one isn't.
            return bool(after) and after <= before
        return before == after
    except Exception:
        return None


# ---------- main entry point ----------

def check_steps(extracted):
    """Return where the student first went wrong. Returns {"error": ...} instead of raising."""
    try:
        return _check_steps(extracted)
    except Exception as e:
        return {"error": f"verification failed: {type(e).__name__}: {e}"}


def _check_steps(extracted):
    steps = extracted["steps"]
    ref = _ask_reference_and_judge(extracted)
    llm_verdicts = ref.get("line_correct") or {}
    reference_answer = str(ref.get("reference_answer", ""))

    # The question itself is "line 0", so a step copied wrongly from the question is caught too.
    anchor = ref.get("question_sympy")
    wrong_line, decided_by = None, None
    llm_checked = []

    for step in steps:
        expr = step["sympy_expr"]
        parsed = _parse(expr)
        if parsed and parsed[0] == "false":
            wrong_line, decided_by = step["line_no"], "sympy"
            break

        verdict = sympy_equivalent(anchor, expr) if anchor else None
        if verdict is False:
            wrong_line, decided_by = step["line_no"], "sympy"
            break
        if verdict is None:
            llm_checked.append(step["line_no"])
            # A missing verdict counts as correct: better to miss an error than invent one.
            if llm_verdicts.get(str(step["line_no"]), True) is False:
                wrong_line, decided_by = step["line_no"], "llm"
                break

        # Only parseable lines become the next anchor; a line of words shouldn't break the chain.
        if parsed:
            anchor = expr

    if wrong_line is None:
        # Every link held, so the last line should match the reference answer.
        last = steps[-1]["sympy_expr"]
        final_ok = sympy_equivalent(ref.get("reference_sympy"), last, allow_dropped_roots=False)
        if final_ok is False:
            if llm_checked:
                # SymPy verified every other link, so the mistake must be in one the LLM passed.
                wrong_line, decided_by = llm_checked[0], "llm"
            else:
                wrong_line, decided_by = steps[-1]["line_no"], "sympy"

    if wrong_line is None:
        return {
            "first_wrong_step": None,
            "error_type": None,
            "explanation_for_tutor": "All steps are correct.",
            "decided_by": "llm" if llm_checked else "sympy",
            "reference_answer": reference_answer,
        }

    error_type, explanation = _classify_error(extracted, wrong_line, reference_answer)
    return {
        "first_wrong_step": wrong_line,
        "error_type": error_type,
        "explanation_for_tutor": explanation,
        "decided_by": decided_by,
        "reference_answer": reference_answer,
    }
