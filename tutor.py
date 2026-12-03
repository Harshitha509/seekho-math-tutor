"""Phase 3: the hint-ladder tutor.

The whole conversation lives in one plain dict (state), so Streamlit can keep it in
session_state. SymPy checks the student's maths whenever it can; the LLM is called once
per student turn to classify the reply (if SymPy couldn't) and write the next message.
"""

import re

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from llm import LLMError, ask_json
from verify import LOCALS, SAFE_EXPR, _parse, sympy_equivalent

CLASSES = ["correct", "partial", "wrong", "dont_know"]
MAX_LEVEL = 3

LEVEL_GUIDE = {
    0: "Point at the line only: name the line number and the part to look at. Don't explain any rule.",
    1: "Ask ONE question about the maths idea behind the mistake. Don't use the student's numbers.",
    2: "Show a short worked example of the same idea with DIFFERENT numbers (never the student's own "
       "problem), then ask them to do their line the same way.",
    3: "Give a very targeted hint about the exact part of their line that is wrong, "
       "but don't write the corrected line or the answer.",
}
SMALLER_STEP = ("They are still stuck after the most detailed hint. Break the step into one even smaller "
                "question they can answer, e.g. about a single sign or a single operation.")

DONT_KNOW = ["don't know", "dont know", "do not know", "idk", "no idea", "not sure", "no clue",
             "pata nahi", "nahi pata", "पता नहीं", "नहीं पता", "मालूम नहीं"]

LANGUAGES = {"en": "simple English", "hi": "simple Hindi (Devanagari) that a Hinglish speaker finds easy; "
                                            "keep maths symbols and terms like 'equation' as they are"}

# Functions a student might type; any other word in a reply is treated as plain English.
MATH_WORDS = {"sqrt", "sin", "cos", "tan", "theta", "θ", "pi"}
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


# ---------- reading maths out of a reply ----------

def reply_to_sympy(text):
    """Pull the maths out of a free-text reply, e.g. "I think 3x = 15" -> "Eq(3*x, 15)". None if none."""
    text = (text.replace("×", "*").replace("−", "-").replace("÷", "/").replace("√", "sqrt")
                .replace("²", "^2"))
    tokens = re.findall(r"[A-Za-zθ]+|\d+(?:\.\d+)?|[=+\-*/^()]", text)

    # Split into runs of maths tokens; an ordinary word ("think", "should") ends a run.
    runs, current, has_words = [], [], False
    for tok in tokens:
        is_word = tok.isalpha() and len(tok) > 1 and tok.lower() not in MATH_WORDS
        if is_word:
            has_words = True
            runs.append(current)
            current = []
        else:
            current.append(tok)
    runs.append(current)

    # Prefer a run with "=", otherwise one with a number in it.
    runs = [r for r in runs if any(t[0].isdigit() for t in r)]
    if not runs:
        return None
    run = next((r for r in runs if "=" in r), max(runs, key=len))
    if "=" not in run and has_words:
        # "the 5 should become minus" is not the answer 5; leave sentences like that to the LLM.
        return None
    while run and run[0] in "=+*/^)":
        run = run[1:]
    while run and run[-1] in "=+-*/^(":
        run = run[:-1]

    sides = [s for s in " ".join(run).split("=") if s.strip()]
    if not sides or not all(SAFE_EXPR.match(s) for s in sides):
        return None
    try:
        parsed = [parse_expr(s, local_dict=dict(LOCALS), transformations=TRANSFORMS, evaluate=False)
                  for s in sides]
    except Exception:
        return None
    if len(parsed) == 1:
        return sympy.sstr(parsed[0])
    # "3x = 20 - 5 = 15": the claim that matters is first side = last side.
    return sympy.sstr(sympy.Eq(parsed[0], parsed[-1], evaluate=False))


def _is_solved_form(reply_sympy):
    """x = 5 counts as a final answer; 3x = 15 is right but not finished."""
    parsed = _parse(reply_sympy)
    if not parsed:
        return False
    if parsed[0] == "expr":
        return not parsed[1].free_symbols
    return all(isinstance(lhs, sympy.Symbol) and lhs not in rhs.free_symbols for lhs, rhs in parsed[1])


def _as_final_answer(reply_sympy, reference_sympy):
    """If the student just wrote "5" and the answer is x = 5, read it as x = 5."""
    reply, ref = _parse(reply_sympy), _parse(reference_sympy)
    if reply and ref and reply[0] == "expr" and ref[0] == "eq" and len(ref[1]) == 1:
        lhs = ref[1][0][0]
        if isinstance(lhs, sympy.Symbol):
            return sympy.sstr(sympy.Eq(lhs, reply[1], evaluate=False))
    return reply_sympy


def _normalise(text):
    return re.sub(r"\s+", "", str(text).lower()).replace("×", "*").replace("−", "-").replace("$", "")


def _check_with_sympy(state, reply_sympy):
    """Return (classification or None, note). None means SymPy couldn't decide."""
    if not reply_sympy:
        return None, None
    ref = state["check"].get("reference_sympy")

    if state["stage"] == "fix_line":
        verdict = sympy_equivalent(state["check"].get("previous_sympy"), reply_sympy)
        if verdict is None:
            return None, None
        if verdict is False:
            return "wrong", "SymPy: the reply does not follow from the previous line."
        # Right maths but just a copy of the previous line isn't a fix yet.
        if state["wrong_line"] > 1:
            previous = reply_to_sympy(state["steps"][state["wrong_line"] - 2]["written_text"])
            if previous and _normalise(previous) == _normalise(reply_sympy):
                return "partial", "SymPy: correct, but it only repeats the previous line."
        return "correct", "SymPy: the corrected line follows from the previous line."

    # Final answer stage.
    final = _as_final_answer(reply_sympy, ref)
    verdict = sympy_equivalent(ref, final, allow_dropped_roots=False) if ref else None
    if verdict is None:
        return None, None
    if verdict and _is_solved_form(final):
        return "correct", "SymPy: matches the reference answer."
    if verdict:
        return "partial", "SymPy: correct so far but not solved to the end."
    return "wrong", "SymPy: does not match the reference answer."


def _is_final_answer(state, reply_sympy):
    """True only if SymPy confirms the reply is the finished, correct final answer."""
    ref = state["check"].get("reference_sympy")
    if not reply_sympy or not ref:
        return False
    final = _as_final_answer(reply_sympy, ref)
    return bool(sympy_equivalent(ref, final, allow_dropped_roots=False)) and _is_solved_form(final)


# ---------- leak check ----------

def _secrets(state):
    """Strings a hint must never contain. Checked in code, not by another LLM call."""
    check = state["check"]
    secrets = [check.get("reference_answer", "")]
    if state["stage"] == "fix_line":
        secrets.append(check.get("corrected_line", ""))
    ref = _parse(check.get("reference_sympy"))
    if ref and ref[0] == "eq":
        for lhs, rhs in ref[1]:
            secrets += [f"{sympy.sstr(lhs)}={sympy.sstr(rhs)}", f"{sympy.sstr(lhs)} is {sympy.sstr(rhs)}"]
    elif ref and ref[0] == "expr":
        secrets.append(sympy.sstr(ref[1]))
    return [s for s in (_normalise(x) for x in secrets) if s]


def leaks(state, message):
    text = _normalise(message)
    # Things the student can already see on their page aren't secrets (e.g. the "5" in "3x + 5").
    visible = _normalise(state["question"] + " ".join(s["written_text"] for s in state["steps"]))
    for secret in _secrets(state):
        if secret in visible:
            continue
        if secret.replace(".", "").isdigit():
            # A bare number only leaks as a whole number, so "15" doesn't match "150".
            if re.search(rf"(?<![\d.]){re.escape(secret)}(?![\d.])", text):
                return True
        elif secret in text:
            return True
    return False


def _fallback_hint(state):
    n = state["wrong_line"]
    line = state["steps"][n - 1]["written_text"]
    if state["stage"] == "final_answer":
        return {"en": "Good, now keep going from your corrected line. What do you get at the end?",
                "hi": "बढ़िया, अब अपनी सही की हुई लाइन से आगे बढ़ो। आख़िर में क्या आता है?"}[state["language"]]
    return {"en": f'Look at line {n} again: "{line}". Compare it with the line before. What changed?',
            "hi": f'लाइन {n} को फिर से देखो: "{line}"। इसे पिछली लाइन से मिलाओ। क्या बदला?'}[state["language"]]


# ---------- the one LLM call per turn ----------

def _what_to_write(state, classification):
    level = state["hint_level"]
    up = min(level + 1, MAX_LEVEL)
    up_guide = SMALLER_STEP if level == MAX_LEVEL else f"Write a level {up} hint. {LEVEL_GUIDE[up]}"
    if state["stage"] == "fix_line":
        correct = ("Praise them in a few words, then ask them to carry on from their corrected line "
                   "and tell you the final answer.")
    else:
        correct = "They have the final answer. Praise them warmly in one or two sentences. No new question."
    rules = {
        "correct": correct,
        "partial": f"Say what is right so far, then give a fresh level {level} hint. {LEVEL_GUIDE[level]}",
        "wrong": f"Be kind. {up_guide}",
        "dont_know": f"Reassure them. {up_guide}",
    }
    if classification:
        return f'The reply is "{classification}". {rules[classification]}'
    lines = "\n".join(f"- {name}: {rule}" for name, rule in rules.items())
    return f"First classify the reply as one of {', '.join(CLASSES)}, then write:\n{lines}"


def _build_prompt(state, reply, classification, sympy_note, strict=False):
    check = state["check"]
    n = state["wrong_line"]
    working = "\n".join(f"Line {s['line_no']}: {s['written_text']}" for s in state["steps"])
    recent = "\n".join(f"{h['role'].title()}: {h['text']}" for h in state["history"][-6:]) or "(none yet)"

    if state["stage"] == "fix_line":
        stage = f"The student is fixing line {n}."
    else:
        stage = (f'The student has fixed line {n} as "{state["fixed_line"]}" and is now finishing the '
                 "problem. Hints are about the next step after that line.")

    if reply is None:
        task = f"This is your first message. Write a level 0 hint. {LEVEL_GUIDE[0]}"
    else:
        note = f"\n{sympy_note}" if sympy_note else ""
        task = f'The student just replied: "{reply}"{note}\n{_what_to_write(state, classification)}'

    strict_rule = ("\nYOUR LAST MESSAGE GAVE AWAY THE ANSWER. Do not write any corrected line, any "
                   "value of the unknown, or the final answer. Only ask or point.") if strict else ""

    return f"""You are a friendly maths teacher writing short notes in the margin of a Class 10 student's work.

Question: {state['question']}
Student's working:
{working}

The first wrong line is line {n}: "{state['steps'][n - 1]['written_text']}".
Private note (for you only): {check.get('explanation_for_tutor', '')}
SECRET correct answer, never write it: {check.get('reference_answer', '')}
SECRET corrected line, never write it: {check.get('corrected_line', '')}
{stage}

Conversation so far:
{recent}

{task}

Rules: 2-3 short sentences. Warm and encouraging, like a good teacher. Never write the corrected line,
the value of the unknown, or the final answer. Write the message in {LANGUAGES[state['language']]}.{strict_rule}
Return ONLY JSON: {{"classification": "<{'|'.join(CLASSES)} or null on the first message>", "message": "<your message>"}}"""


def _generate(state, reply, classification, sympy_note):
    """One LLM call; a second only if the message leaked. Returns (classification, message)."""
    for strict in (False, True):
        try:
            data = ask_json(_build_prompt(state, reply, classification, sympy_note, strict))
        except LLMError:
            break
        got = classification or data.get("classification")
        message = str(data.get("message", "")).strip()
        solved_now = got == "correct" and state["stage"] == "final_answer"
        # Once they've given the answer themselves, repeating it in praise isn't a leak.
        if message and (solved_now or not leaks(state, message)):
            return got, message
    return classification or "dont_know", _fallback_hint(state)


# ---------- public API ----------

def start_session(extracted, check, language="en"):
    """Create the state dict and the tutor's first message (stored in state["history"])."""
    state = {
        "question": extracted["question"],
        "steps": extracted["steps"],
        "check": check,
        "language": language if language in LANGUAGES else "en",
        "wrong_line": check.get("first_wrong_step"),
        "hint_level": 0,
        "attempts": 0,
        "history": [],
        "solved": False,
        "stage": "fix_line",  # then "final_answer"
        "fixed_line": None,
    }
    if state["wrong_line"] is None:
        state["solved"] = True
        message = {"en": "Every step is correct. Well done!",
                   "hi": "हर स्टेप सही है। बहुत बढ़िया!"}[state["language"]]
    else:
        _, message = _generate(state, None, None, None)
    state["history"].append({"role": "tutor", "text": message, "hint_level": 0})
    return state


def tutor_reply(state, student_text):
    """Handle one student message. Updates state in place and returns the tutor's message."""
    if state["solved"]:
        return state["history"][-1]["text"]
    state["attempts"] += 1

    reply_sympy = reply_to_sympy(student_text)
    if any(phrase in student_text.lower() for phrase in DONT_KNOW) and not reply_sympy:
        classification, note, decided_by = "dont_know", None, "rule"
    else:
        classification, note = _check_with_sympy(state, reply_sympy)
        decided_by = "sympy" if classification else "llm"
        if classification == "correct" and state["stage"] == "fix_line" and _is_final_answer(state, reply_sympy):
            # They jumped straight to the right final answer: that finishes the problem.
            state["stage"], state["fixed_line"] = "final_answer", student_text

    classification, message = _generate(state, student_text, classification, note)
    if classification not in CLASSES:
        classification = "wrong"
    if classification == "correct" and state["stage"] == "fix_line" and decided_by == "llm" and not reply_sympy:
        # Knowing the rule isn't the same as fixing the line: only maths SymPy checked can move them on.
        classification = "partial"
        classification, message = _generate(state, student_text, classification, None)
    state["history"].append({"role": "student", "text": student_text,
                             "classification": classification, "decided_by": decided_by})

    if classification == "correct":
        if state["stage"] == "fix_line":
            state["stage"], state["fixed_line"] = "final_answer", student_text
            state["hint_level"] = 0  # fresh ladder for the rest of the problem
        else:
            state["solved"] = True
    elif classification in ("wrong", "dont_know"):
        state["hint_level"] = min(state["hint_level"] + 1, MAX_LEVEL)

    state["history"].append({"role": "tutor", "text": message, "hint_level": state["hint_level"]})
    return message
