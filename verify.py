"""Phase 2: find the first step where the student's reasoning broke.

SymPy decides whenever it can; the LLM is only asked about steps SymPy can't handle,
to classify the error, and to produce a hidden reference answer.
"""

import random
import re

import sympy
from sympy.core.parameters import evaluate

from llm import ask_json

ERROR_TYPES = ["sign_error", "wrong_formula", "arithmetic", "concept", "other"]

# sympify() runs eval() under the hood, and these strings come from a model reading a photo.
# Only allow maths characters: no quotes, no dunder names, no attribute access.
SAFE_EXPR = re.compile(r"^[\w\s+\-*/^().,\[\]=]*$")

# Letters SymPy would otherwise treat as built-ins (E = 2.718..., I = sqrt(-1), N() and S()).
LOCALS = {name: sympy.Symbol(name) for name in ["E", "I", "N", "S", "O", "Q", "beta", "gamma"]}


# ---------- LLM helpers (backend chosen by LLM_BACKEND in .env) ----------

def _steps_as_text(extracted):
    return "\n".join(f"Line {s['line_no']}: {s['written_text']}" for s in extracted["steps"])


def _ask_reference_and_judge(extracted):
    """One call for everything the LLM side needs before we know the wrong line.

    Free tiers are tight (Gemini ~20 requests/day, Groq 8k tokens/minute), so no call per step.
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
    return ask_json(prompt)


def _classify_error(extracted, line_no, previous_text, wrong_text, finding, reference_answer):
    # Giving the model only the two lines and SymPy's finding stops it inventing a story
    # (it once said a student "correctly calculated the sum as 90" when they wrote 36 + 64).
    finding_line = f"What SymPy found: {finding}" if finding else "SymPy could not check this line."
    previous_label = "The question" if line_no == 1 else f"Line {line_no - 1} (previous line)"
    prompt = f"""Question: {extracted['question']}
{previous_label}: {previous_text}
Line {line_no} (the first wrong line): {wrong_text}
{finding_line}
The correct final answer is {reference_answer}.

Describe ONLY what changed wrongly between those two lines. Do not comment on any other line,
and do not claim the student did something they did not write.
Classify the mistake as one of: {", ".join(ERROR_TYPES)}.
- arithmetic: a calculation slip with numbers, the method is right (7 x 8 = 54, 36 + 64 = 90).
- concept: a rule applied wrongly, e.g. not multiplying into every term of a bracket, not changing
  the sign when moving a term across "=", adding exponents wrongly or multiplying them, dividing
  instead of multiplying to undo a division.
- sign_error: only a + / - slip that is not a rule being misapplied (e.g. copying -3 as 3).
- wrong_formula: using the wrong formula or identity (cos θ instead of cos² θ, wrong AP formula).
- other: anything else.
Return ONLY JSON:
{{"error_type": "<one of the types>",
  "explanation_for_tutor": "<one or two sentences: what changed wrongly between the two lines and what it should have been>",
  "corrected_line": "<line {line_no} as it should have been written, plain text>"}}"""
    data = ask_json(prompt)
    error_type = data.get("error_type")
    if error_type not in ERROR_TYPES:
        error_type = "other"
    return error_type, str(data.get("explanation_for_tutor", "")), str(data.get("corrected_line", ""))


# ---------- SymPy side ----------

def _parse(text):
    """Turn a SymPy string into ("eq", [(lhs, rhs), ...]) or ("expr", value). None if it can't be parsed."""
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
        return ("expr", sympy.simplify(rhs)) if sympy.simplify(lhs - rhs) == 0 else ("false", (lhs, rhs))
    if all(isinstance(item, sympy.Equality) for item in items):
        return ("eq", [(sympy.simplify(item.lhs), sympy.simplify(item.rhs)) for item in items])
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


def _differences(eq_items):
    return [lhs - rhs for lhs, rhs in eq_items]


def _solutions(eq_items):
    diffs = _differences(eq_items)
    symbol = list(diffs[0].free_symbols)[0]
    found = set()
    for d in diffs:
        found |= set(sympy.solve(d, symbol))
    return found


def _is_continuation(prev, cur):
    """An equation right after an expression, e.g. a^(3+2) then Eq(a**(3+2), a**6)."""
    return prev[0] == "expr" and cur[0] == "eq" and len(cur[1]) == 1


def _next_anchor(anchor_text, cur_text):
    """What the next line should be compared with. After "= a^6", that's a^6, not the equation."""
    prev, cur = _parse(anchor_text), _parse(cur_text)
    if prev and cur and _is_continuation(prev, cur):
        return sympy.sstr(cur[1][0][1])
    return cur_text


def sympy_equivalent(prev_text, cur_text, allow_dropped_roots=True):
    """True / False if SymPy can decide whether cur follows from prev, None if it can't."""
    prev, cur = _parse(prev_text), _parse(cur_text)
    if prev is None or cur is None:
        return None
    try:
        if _is_continuation(prev, cur):
            # "= a^6" after "a^(3+2)": the student claims the new right side equals what came before.
            return _same_value(prev[1], cur[1][0][1])

        if prev[0] != cur[0] or prev[0] == "false":
            return None

        if prev[0] == "expr":
            if prev[1].free_symbols != cur[1].free_symbols:
                return None  # e.g. the student substituted given values; that needs context
            return _same_value(prev[1], cur[1])

        prev_syms = set().union(*(d.free_symbols for d in _differences(prev[1])))
        cur_syms = set().union(*(d.free_symbols for d in _differences(cur[1])))
        if prev_syms != cur_syms or len(prev_syms) != 1:
            return None  # only single-variable equations have a clear solution set
        before, after = _solutions(prev[1]), _solutions(cur[1])
        if allow_dropped_roots:
            # Dropping a root is allowed (c = 10 from c^2 = 100 in a length problem); gaining or changing one isn't.
            return bool(after) and after <= before
        return before == after
    except Exception:
        return None


def _show(value):
    return sympy.sstr(value).replace("**", "^")


def describe_difference(prev_text, cur_text):
    """What SymPy found between two lines, in words. None if SymPy can't say."""
    prev, cur = _parse(prev_text), _parse(cur_text)
    if cur and cur[0] == "false":
        lhs, rhs = cur[1]
        return f"{_show(lhs)} equals {_show(sympy.simplify(lhs))}, but the student wrote {_show(rhs)}."
    if prev is None or cur is None:
        return None
    try:
        if _is_continuation(prev, cur):
            return (f"The previous line equals {_show(prev[1])}, but this line says it equals "
                    f"{_show(cur[1][0][1])}.")
        if prev[0] == cur[0] == "expr":
            return f"The previous line equals {_show(prev[1])}, but this line equals {_show(cur[1])}."
        if prev[0] == cur[0] == "eq":
            symbol = list(_differences(prev[1])[0].free_symbols)[0]
            before = " or ".join(_show(s) for s in sorted(_solutions(prev[1]), key=sympy.default_sort_key))
            # Don't print the student's solved value: SymPy rewrites sqrt(90) as 3*sqrt(10),
            # which hides what they actually wrote. The LLM sees the line as written.
            return f"The previous line means {symbol} = {before}, but this line gives a different value."
    except Exception:
        pass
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
    previous_text = extracted["question"]
    previous_by_line = {}
    final_mismatch = False

    for step in steps:
        expr = step["sympy_expr"]
        previous_by_line[step["line_no"]] = (previous_text, anchor)
        previous_text = step["written_text"]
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
            anchor = _next_anchor(anchor, expr)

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
                final_mismatch = True

    if wrong_line is None:
        return {
            "first_wrong_step": None,
            "error_type": None,
            "explanation_for_tutor": "All steps are correct.",
            "decided_by": "llm" if llm_checked else "sympy",
            "reference_answer": reference_answer,
            "reference_sympy": ref.get("reference_sympy"),
        }

    previous_text, previous_anchor = previous_by_line[wrong_line]
    wrong_step = steps[wrong_line - 1]
    if final_mismatch:
        finding = "Every line follows from the one before, but this last line is not the correct answer."
    elif decided_by == "sympy":
        finding = describe_difference(previous_anchor, wrong_step["sympy_expr"])
    else:
        finding = None
    error_type, explanation, corrected_line = _classify_error(
        extracted, wrong_line, previous_text, wrong_step["written_text"], finding, reference_answer
    )
    return {
        "first_wrong_step": wrong_line,
        "error_type": error_type,
        "explanation_for_tutor": explanation,
        "decided_by": decided_by,
        "reference_answer": reference_answer,
        # Internal fields for the tutor, never shown to the student:
        "reference_sympy": ref.get("reference_sympy"),
        "corrected_line": corrected_line,  # for the leak check
        "previous_sympy": previous_anchor,  # a corrected reply must follow from this
    }
