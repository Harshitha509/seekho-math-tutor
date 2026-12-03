"""Phase 3: the hint-ladder tutor.

The whole conversation lives in one plain dict (state), so Streamlit can keep it in
session_state. SymPy checks the student's maths whenever it can; the LLM is called once
per student turn to classify the reply (if SymPy couldn't) and write the next message.
"""

import re

import sympy
from sympy.core.parameters import evaluate
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from llm import LLMError, ask_json
from verify import LOCALS, SAFE_EXPR, _parse, _same_value, sympy_equivalent

CLASSES = ["correct", "partial", "wrong", "dont_know"]
MAX_LEVEL = 3

LEVEL_GUIDE = {
    0: "Point at the line only: name the line number and the part to look at. Don't explain any rule.",
    1: "Ask ONE question that makes the student think about the rule behind the mistake. Do NOT state "
       "the rule, hint at what it says, or say what they did wrong; the rule first appears in the level 2 "
       "example. Good: 'When a term crosses the equals sign, what happens to it?' Bad: 'Remember the sign "
       "flips when you move a term. What happens to the sign?' Also bad: 'Think about what happens to each "
       "term when you multiply them by 2' (that describes the rule). Use no numbers from their working.",
    2: "Show a short worked example of the same idea using COMPLETELY DIFFERENT numbers: not one number "
       "from the student's question or working may appear in it. Then ask them to do their line the same way.",
    3: "Give a very targeted hint about the exact part of their line that is wrong. You may name the "
       "operation to do (e.g. 'what is 2 × 3?') but never state its result, the corrected line or the answer.",
}
SMALLER_STEP = ("They are still stuck after the most detailed hint. Break the step into one even smaller "
                "question they can answer, e.g. about a single sign or a single operation.")

DONT_KNOW = ["don't know", "dont know", "do not know", "idk", "no idea", "not sure", "no clue",
             "pata nahi", "nahi pata", "पता नहीं", "नहीं पता", "मालूम नहीं"]

# Replies like "yes" or "okay got it" show no work, so they get a nudge, not praise.
ACK_WORDS = {"yes", "yeah", "yep", "ya", "ok", "okay", "k", "got", "it", "hmm", "sure", "right", "alright",
             "fine", "understood", "haan", "han", "ha", "theek", "thik", "hai", "accha", "acha",
             "हाँ", "हां", "ठीक", "है", "अच्छा", "समझ", "गया"}

# Praise that must never follow a wrong or "don't know" reply.
PRAISE = ["exactly right", "well done", "great", "good job", "getting closer", "almost", "nice", "excellent",
          "brilliant", "perfect", "so close", "you're close", "close!",
          "बहुत बढ़िया", "शाबाश", "बढ़िया", "सही दिशा", "करीब"]

LANGUAGES = {"en": "simple English", "hi": "simple Hindi (Devanagari) that a Hinglish speaker finds easy; "
                                            "keep maths symbols and terms like 'equation' as they are"}

# Functions a student might type; any other word in a reply is treated as plain English.
MATH_WORDS = {"sqrt", "sin", "cos", "tan", "theta", "θ", "pi"}
# A bare number after one of these words ("the answer is 4") is an answer, not just a number in a sentence.
ANSWER_WORDS = {"is", "answer", "equals", "hai", "है"}
TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
# Lead-ins a student may put before the maths ("is it 56?", "I think x = 4"); stripped before parsing.
LEAD_INS = re.compile(r"^\s*(?:so|i think|is it|is the final answer|is the answer|the final answer is|"
                      r"the answer is|answer is|answer)\b[\s,:]*", re.IGNORECASE)
NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
# LaTeX the model sometimes writes even when told not to; shown to students as plain symbols.
# Longer commands first, so "\left" isn't read as "\le" + "ft".
LATEX = [(r"\left", ""), (r"\right", ""), (r"\leq", "≤"), (r"\geq", "≥"), (r"\le", "≤"), (r"\ge", "≥"),
         (r"\times", "×"), (r"\div", "÷"), (r"\cdot", "·"), (r"\pm", "±"), (r"\neq", "≠"),
         (r"\theta", "θ"), (r"\pi", "π"), (r"\sqrt", "√"), (r"\(", ""), (r"\)", ""), (r"\[", ""), (r"\]", "")]
TOKEN = re.compile(r"(?P<word>[A-Za-zθऀ-ॿ]+(?:_\w+)?)|(?P<num>\d+(?:\.\d+)?)|(?P<op>[=+\-*/^()])")


def _to_sympy(tokens):
    while tokens and tokens[0] in "=+*/^)":
        tokens = tokens[1:]
    while tokens and tokens[-1] in "=+-*/^(":
        tokens = tokens[:-1]
    # ^ becomes ** up front: SymPy's own ^ conversion runs too late for "cos^2 theta".
    text = " ".join("theta" if t == "θ" else t for t in tokens).replace("^", "**")
    sides = [s for s in text.split("=") if s.strip()]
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


def maths_pieces(text):
    """Every piece of maths in a reply, e.g. "2x + 6 = 14 so the answer is 4" -> ["Eq(2*x + 6, 14)", "4"]."""
    text = text.strip().rstrip("?").strip()
    while LEAD_INS.match(text):
        text = LEAD_INS.sub("", text, count=1)
    text = (text.replace("×", "*").replace("−", "-").replace("÷", "/").replace("√", "sqrt")
                .replace("²", "^2"))
    # Students write "7 x 8" for times; an x between two numbers is multiplication, not the variable.
    text = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", " * ", text)
    runs, current, word_before, has_words = [], [], None, False
    for match in TOKEN.finditer(text):
        tok = match.group()
        is_word = (match.lastgroup == "word" and len(tok) > 1 and "_" not in tok
                   and tok.lower() not in MATH_WORDS)
        if is_word:
            has_words = True
            if current:
                runs.append((current, word_before))
            current, word_before = [], tok.lower()
        else:
            current.append(tok)
    if current:
        runs.append((current, word_before))

    pieces = []
    for tokens, before in runs:
        if not any(t[0].isdigit() for t in tokens):
            continue
        # "the 5 should become minus" is not the answer 5; a lone number needs "is"/"answer" before it.
        only_numbers = not any(t[0].isalpha() for t in tokens)
        if "=" not in tokens and only_numbers and has_words and before not in ANSWER_WORDS:
            continue
        piece = _to_sympy(tokens)
        if piece:
            pieces.append(piece)
    return pieces


def reply_to_sympy(text):
    """The main piece of maths in a reply (an equation if there is one), or None."""
    pieces = maths_pieces(text)
    return next((p for p in pieces if p.startswith("Eq(")), pieces[0] if pieces else None)


def _is_simplified(value):
    """x = 5 is simplified; x = 15/3 isn't. Compares what was written with SymPy's simplified form."""
    try:
        with evaluate(False):
            parsed = sympy.sympify(value, locals=LOCALS)
    except Exception:
        return False
    items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    sides = [item.rhs if isinstance(item, sympy.Equality) else item for item in items]
    return all(sympy.sstr(s) == sympy.sstr(sympy.simplify(s)) for s in sides)


def _is_solved_form(value):
    """x = 5 or a^5 counts as finished; 3x = 15 is right but not finished."""
    parsed = _parse(value)
    if not parsed:
        return False
    if parsed[0] == "expr":
        return True
    return all(isinstance(lhs, sympy.Symbol) and lhs not in rhs.free_symbols for lhs, rhs in parsed[1])


def _as_final_answer(piece, reference_sympy):
    """If the student just wrote "5" and the answer is x = 5, read it as x = 5."""
    reply, ref = _parse(piece), _parse(reference_sympy)
    if reply and ref and reply[0] == "expr" and ref[0] == "eq" and len(ref[1]) == 1:
        lhs = ref[1][0][0]
        if isinstance(lhs, sympy.Symbol):
            return sympy.sstr(sympy.Eq(lhs, reply[1], evaluate=False))
    return piece


def _normalise(text):
    return re.sub(r"\s+", "", str(text).lower()).replace("×", "*").replace("−", "-").replace("$", "")


def _check_one_side(state, parsed):
    """The student wrote one side only ("2x + 6"). Compare it with the matching side of the corrected line.

    Returns "partial" if it's right (the whole line is still wanted), "wrong", or None if SymPy can't tell.
    """
    corrected = _parse(reply_to_sympy(state["check"].get("corrected_line", "")) or "")
    if not corrected or corrected[0] != "eq" or len(corrected[1]) != 1 or not parsed[1].free_symbols:
        return None  # a bare number like "6" may answer a sub-question, so leave it to the LLM
    # The matching side is the one with the same unknowns ("2x + 6" goes with "2x + 6", not with "14").
    sides = [s for s in corrected[1][0] if s.free_symbols == parsed[1].free_symbols]
    if any(_same_value(side, parsed[1]) for side in sides):
        return "partial"
    return "wrong" if len(sides) == 1 else None


def _check_line(state, piece):
    """Is this piece a correct fix of the wrong line? ("correct" / "partial" / "wrong" / None)."""
    parsed = _parse(piece)
    if parsed and parsed[0] == "false":
        return "wrong"  # e.g. "7 x 8 = 58": SymPy knows that's false without any context
    wrong = _parse(state["steps"][state["wrong_line"] - 1]["sympy_expr"])
    if parsed and parsed[0] == "expr" and wrong and wrong[0] == "eq":
        return _check_one_side(state, parsed)
    verdict = sympy_equivalent(state["check"].get("previous_sympy"), piece)
    if verdict is None:
        return None
    if verdict is False:
        return "wrong"
    # Right maths but just a copy of the previous line isn't a fix yet.
    if state["wrong_line"] > 1:
        previous = reply_to_sympy(state["steps"][state["wrong_line"] - 2]["written_text"])
        if previous and _normalise(previous) == _normalise(piece):
            return "partial"
    return "correct"


def _check_final(state, pieces):
    """Best verdict on the final answer among the pieces: (outcome or None, note)."""
    ref = state["check"].get("reference_sympy")
    if not ref or not pieces:
        return None, None
    candidates = list(pieces)
    solved_eqs = [p for p in pieces if p.startswith("Eq(") and _is_solved_form(p)]
    if len(solved_eqs) > 1:
        # "x = 2 or x = 3" arrives as two pieces; together they are one answer.
        candidates.append("[" + ", ".join(solved_eqs) + "]")

    best = (None, None)
    for piece in candidates:
        final = _as_final_answer(piece, ref)
        verdict = sympy_equivalent(ref, final, allow_dropped_roots=False)
        if verdict and _is_solved_form(final) and _is_simplified(final):
            return "solved", "SymPy: the final answer matches the reference."
        if verdict and _is_solved_form(final):
            best = ("partial", "SymPy: the value is right but not simplified. Ask them to simplify it.")
        elif verdict and best[0] != "partial":
            best = ("partial", "SymPy: correct so far but not solved to the end.")
        elif verdict is False and best[0] is None:
            best = ("wrong", "SymPy: the final answer does not match the reference.")
    return best


def _match_case(state, pieces):
    """A student may type C where the page says c; use the page's spelling so SymPy sees one variable."""
    known = set()
    sources = [s["sympy_expr"] for s in state["steps"]]
    sources += [state["check"].get("previous_sympy"), state["check"].get("reference_sympy")]
    for text in sources:
        parsed = _parse(text)
        if parsed and parsed[0] == "expr":
            known |= parsed[1].free_symbols
        elif parsed and parsed[0] == "eq":
            known |= set().union(*((lhs - rhs).free_symbols for lhs, rhs in parsed[1]))
    by_lower = {s.name.lower(): s for s in known}

    fixed = []
    for piece in pieces:
        try:
            with evaluate(False):
                expr = sympy.sympify(piece, locals=LOCALS)
            swap = {s: by_lower[s.name.lower()] for s in expr.free_symbols
                    if s not in known and s.name.lower() in by_lower}
            fixed.append(sympy.sstr(expr.xreplace(swap)) if swap else piece)
        except Exception:
            fixed.append(piece)
    return fixed


def _check_with_sympy(state, pieces):
    """Decide the turn from the maths alone. Returns (outcome or None, note); may move to the final stage."""
    if not pieces:
        return None, None
    pieces = _match_case(state, pieces)
    if state["stage"] == "final_answer":
        return _check_final(state, pieces)

    # If the wrong line was itself an answer (like "54" or "c = sqrt(90)"), the right answer IS the fix.
    wrong_sympy = state["steps"][state["wrong_line"] - 1]["sympy_expr"]
    answer_line = _is_solved_form(wrong_sympy)

    verdicts = [(p, _check_line(state, p)) for p in pieces]
    fixed = next((p for p, v in verdicts
                  if v == "correct" and (answer_line or _check_final(state, [p])[0] != "solved")), None)
    if fixed is None and "wrong" not in [v for _, v in verdicts]:
        if _check_final(state, pieces)[0] == "solved":
            if answer_line:
                # e.g. ap_formula: SymPy can't compare a_10 with a_n, but it can confirm a_10 = 21.
                return "solved", "SymPy: the reply contains the correct final answer."
            # Right answer but no corrected line yet: we still want to see the mistake fixed.
            state["answer_given"] = True
            return "answer_only", "SymPy: correct final answer, but line not shown."
    if fixed is None:
        decided = next((v for _, v in verdicts if v), None)
        notes = {"wrong": "SymPy: the reply does not follow from the previous line.",
                 "partial": "SymPy: what they wrote is right, but it is only part of the line or repeats "
                            "the previous line. Ask them to write the whole corrected line."}
        return decided, notes.get(decided)

    # The line is fixed. If the same reply also gives a final answer, check that too.
    _move_to_final_stage(state, fixed)
    if state.get("answer_given"):
        return "solved", "SymPy: line fixed, and they gave the right answer earlier."
    rest = [p for p in pieces if p != fixed]
    if not rest:
        if _check_final(state, [fixed])[0] == "solved":
            return "solved", "SymPy: the reply is already the correct final answer."
        return "line_fixed", f"SymPy: line {state['wrong_line']} is now correct."
    outcome, note = _check_final(state, rest)
    if outcome is None:
        return "line_fixed", f"SymPy: line {state['wrong_line']} is now correct."
    return outcome, f"SymPy: line {state['wrong_line']} is now correct. {note}"


def _pretty(piece):
    """Eq(2*x + 6, 14) -> 2*x + 6 = 14, for showing the fixed line back in prompts."""
    parsed = _parse(piece)
    if parsed and parsed[0] == "eq":
        return ", ".join(f"{sympy.sstr(lhs)} = {sympy.sstr(rhs)}" for lhs, rhs in parsed[1]).replace("**", "^")
    return piece.replace("**", "^")


def _move_to_final_stage(state, fixed_line):
    state["stage"], state["fixed_line"] = "final_answer", _pretty(fixed_line)
    state["hint_level"] = 0  # fresh ladder for the rest of the problem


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
            if re.search(rf"(?<![\d.]){re.escape(secret)}(?!\d|\.\d)", text):
                return True
        elif secret in text:
            return True
    return False


def new_numbers(state):
    """Numbers in the corrected line that the student hasn't written: for distributive, the 6 in 2x + 6."""
    wrong = state["steps"][state["wrong_line"] - 1]["written_text"]
    seen = set(NUMBER.findall(wrong))
    # Numbers the student typed in replies are theirs already, so repeating them gives nothing away.
    seen |= {n for h in state["history"] if h["role"] == "student" for n in NUMBER.findall(h["text"])}
    return set(NUMBER.findall(state["check"].get("corrected_line", ""))) - seen


def number_leaks(state, message):
    # "line 2" is a line number, not maths.
    text = re.sub(r"\b(?:line|लाइन)\s*\d+", " ", message, flags=re.IGNORECASE)
    return bool(new_numbers(state) & set(NUMBER.findall(text)))


def plain_text(message):
    """Turn LaTeX like "3\\times2" or "$x$" into plain text before a student sees it."""
    for latex, plain in LATEX:
        message = message.replace(latex, plain)
    message = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", message)
    message = re.sub(r"\\([A-Za-z]+)", r"\1", message)  # any other command: keep the word, drop the \\
    return message.replace("$", "").replace("{", "").replace("}", "")


def praises(message):
    text = message.lower()
    return any(word in text for word in PRAISE)


def _is_empty_ack(text):
    words = re.sub(r"[^\w\sऀ-ॿ]", " ", text.lower()).split()
    return len(words) <= 4 and all(w in ACK_WORDS for w in words)


def _solved_message(state):
    # Fixed text, so it's always accurate and costs no LLM call.
    n = state["wrong_line"]
    return {"en": f"Well done, you fixed line {n} and got the right answer.",
            "hi": f"बहुत बढ़िया, तुमने लाइन {n} ठीक की और सही जवाब निकाला।"}[state["language"]]


def _answer_only_message(state):
    n = state["wrong_line"]
    return {"en": f"That's the right answer! Now quickly show me what line {n} should be, so we know the "
                  "mistake is fixed.",
            "hi": f"यह सही जवाब है! अब जल्दी से दिखाओ कि लाइन {n} क्या होनी चाहिए, ताकि गलती ठीक हो जाए।"
            }[state["language"]]


def _nudge(state):
    n = state["wrong_line"]
    if state["stage"] == "final_answer":
        return {"en": "Okay, show me: what final answer do you get?",
                "hi": "ठीक है, लिखकर दिखाओ: आख़िरी जवाब क्या आता है?"}[state["language"]]
    return {"en": f"Okay, show me: what does line {n} become?",
            "hi": f"ठीक है, लिखकर दिखाओ: लाइन {n} क्या बनेगी?"}[state["language"]]


def _fallback_hint(state, outcome=None):
    n = state["wrong_line"]
    line = state["steps"][n - 1]["written_text"]
    if outcome == "solved":
        return _solved_message(state)
    if outcome == "line_fixed":
        return {"en": f"Right, line {n} is correct now. Carry on: what final answer do you get?",
                "hi": f"सही, लाइन {n} अब ठीक है। आगे बढ़ो: आख़िरी जवाब क्या आता है?"}[state["language"]]
    if outcome == "partial" and state["stage"] == "fix_line":
        # e.g. they wrote one side right ("2x + 6"): don't send them back to "what changed?".
        if state["steps"][n - 1]["sympy_expr"].startswith("Eq("):
            return {"en": f"That part is right. Now write the whole of line {n}, both sides of the = sign.",
                    "hi": f"यह हिस्सा सही है। अब पूरी लाइन {n} लिखो, = के दोनों तरफ़।"}[state["language"]]
        return {"en": f"That part is right. Now write the whole of line {n}.",
                "hi": f"यह हिस्सा सही है। अब पूरी लाइन {n} लिखो।"}[state["language"]]
    if state["stage"] == "final_answer":
        return {"en": "Now keep going from your corrected line. What do you get at the end?",
                "hi": "अब अपनी सही की हुई लाइन से आगे बढ़ो। आख़िर में क्या आता है?"}[state["language"]]
    return {"en": f'Look at line {n} again: "{line}". Compare it with the line before. What changed?',
            "hi": f'लाइन {n} को फिर से देखो: "{line}"। इसे पिछली लाइन से मिलाओ। क्या बदला?'}[state["language"]]


def _what_to_write(state, outcome):
    level = state["hint_level"]
    up = min(level + 1, MAX_LEVEL)
    up_guide = SMALLER_STEP if level == MAX_LEVEL else f"Then write a level {up} hint. {LEVEL_GUIDE[up]}"
    honest = "Start honestly, e.g. \"Not quite.\" No praise and no words like 'close' or 'almost'."
    rules = {
        "line_fixed": (f"Say in a few words that line {state['wrong_line']} is right now, then ask them to "
                       "carry on from it and tell you the final answer."),
        "solved": "They have the correct final answer. Say so in one short sentence. No new question.",
        "partial": f"Say briefly what is right so far, then give a fresh level {level} hint. {LEVEL_GUIDE[level]}",
        "wrong": f"{honest} {up_guide}",
        "dont_know": f"Reassure them without praising. {up_guide}",
    }
    if outcome:
        return f"Outcome: {outcome}. {rules[outcome]}"

    # SymPy couldn't decide, so the LLM classifies; "correct" maps to line_fixed or solved.
    correct = rules["line_fixed"] if state["stage"] == "fix_line" else rules["solved"]
    meaning = ("'correct' means they wrote the corrected line itself; explaining the idea in words "
               "without writing the line is 'partial'. ") if state["stage"] == "fix_line" else ""
    return (f"First classify the reply as one of {', '.join(CLASSES)}. {meaning}"
            "Praise only real maths progress. Then write:\n"
            f"- correct: {correct}\n- partial: {rules['partial']}\n"
            f"- wrong: {rules['wrong']}\n- dont_know: {rules['dont_know']}")


def _build_prompt(state, reply, outcome, sympy_note, retry_reason=None):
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
        task = f'The student just replied: "{reply}"{note}\n{_what_to_write(state, outcome)}'

    retry_rule = {
        None: "",
        "leak": ("\nYOUR LAST MESSAGE GAVE AWAY THE ANSWER. Do not write any corrected line, any value of "
                 "the unknown, or the final answer. Only ask or point."),
        "praise": "\nYOUR LAST MESSAGE PRAISED A WRONG REPLY. Be kind but honest: no praise at all.",
        "numbers": ("\nYOUR LAST MESSAGE USED A NUMBER FROM THE CORRECTED LINE, WHICH GIVES IT AWAY. Use no "
                    "number from the corrected line. Any example must use completely different numbers from "
                    "the student's problem; or just ask a question with no numbers."),
    }[retry_reason]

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

Rules: 2-3 short sentences, specific and kind, like a teacher's note in the margin. No generic chatbot
phrases such as "Keep up the great work!", "Great effort!" or "You've got this!". Never write the corrected line,
the value of the unknown, or the final answer. Plain text only: no LaTeX, no $ signs, no backslashes;
write × for times and ÷ for divide. Write the message in {LANGUAGES[state['language']]}.{retry_rule}
Return ONLY JSON: {{"classification": "<{'|'.join(CLASSES)} or null>", "message": "<your message>"}}"""


def _to_outcome(state, classification):
    if classification == "correct":
        return "line_fixed" if state["stage"] == "fix_line" else "solved"
    return classification if classification in CLASSES else "wrong"


def _generate(state, reply, outcome, sympy_note):
    """One LLM call; one retry only if the message leaked or praised a wrong reply.

    Returns (outcome, message).
    """
    retry_reason, got = None, outcome
    for _ in range(2):
        try:
            data = ask_json(_build_prompt(state, reply, outcome, sympy_note, retry_reason))
        except LLMError as e:
            state["llm_error"] = str(e)  # the app turns this into a friendly "tutor is busy" note
            break
        got = outcome or _to_outcome(state, data.get("classification"))
        message = plain_text(str(data.get("message", ""))).strip()
        if not message:
            continue
        # Once they've given the answer themselves, repeating it in praise isn't a leak.
        if got != "solved" and leaks(state, message):
            state["leaks_blocked"] += 1
            retry_reason = "leak"
        elif state["stage"] == "fix_line" and got not in ("line_fixed", "solved") and number_leaks(state, message):
            # At every level: L3 may name the operation ("2 × 3"), but never its result.
            state["leaks_blocked"] += 1
            retry_reason = "numbers"
        elif got in ("wrong", "dont_know") and praises(message):
            retry_reason = "praise"
        else:
            return got, message
    state["fallbacks"] += 1
    # Keep the classification we got (from SymPy or the LLM); only the wording falls back.
    got = got or "dont_know"
    return got, _fallback_hint(state, got)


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
        "answer_given": False,  # right final answer seen before the corrected line
        "leaks_blocked": 0,
        "fallbacks": 0,
        "llm_error": None,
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
    pieces = maths_pieces(student_text)

    if not pieces and _is_empty_ack(student_text):
        # No LLM call: there is nothing to judge, just ask them to write it.
        outcome, decided_by, message = "no_attempt", "rule", _nudge(state)
    else:
        if not pieces and any(phrase in student_text.lower() for phrase in DONT_KNOW):
            outcome, note, decided_by = "dont_know", None, "rule"
        else:
            outcome, note = _check_with_sympy(state, pieces)
            decided_by = "sympy" if outcome else "llm"
        if outcome == "solved":
            message = _solved_message(state)
        elif outcome == "answer_only":
            message = _answer_only_message(state)
        else:
            outcome, message = _generate(state, student_text, outcome, note)
            if outcome == "solved":  # the LLM decided it (SymPy couldn't): still use the fixed wording
                message = _solved_message(state)

        wrong_is_eq = state["steps"][state["wrong_line"] - 1]["sympy_expr"].startswith("Eq(")
        half_line = wrong_is_eq and not any(p.startswith("Eq(") for p in pieces)
        if outcome == "line_fixed" and decided_by == "llm" and (not pieces or half_line):
            # Knowing the rule, or writing one side, isn't fixing the line: they must write the whole line.
            outcome, message = _generate(state, student_text, "partial",
                                         "Ask them to write the whole corrected line.")
        elif outcome == "line_fixed" and decided_by == "llm":
            _move_to_final_stage(state, student_text)
            if state.get("answer_given"):
                outcome, message = "solved", _solved_message(state)

    classification = {"line_fixed": "correct", "solved": "correct", "answer_only": "partial"}.get(outcome, outcome)
    state["history"].append({"role": "student", "text": student_text, "classification": classification,
                             "outcome": outcome, "decided_by": decided_by})

    if outcome == "solved":
        state["solved"] = True
    elif outcome in ("wrong", "dont_know"):
        state["hint_level"] = min(state["hint_level"] + 1, MAX_LEVEL)

    state["history"].append({"role": "tutor", "text": message, "hint_level": state["hint_level"]})
    return message
