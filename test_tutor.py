"""Run two scripted students through the tutor on every sample image.

Usage: python test_tutor.py [image names...]   (no names = every image)

Uses the extraction cache written by test_verify.py, so images are not re-read.
Full transcripts go to test_output/tutor_transcripts.txt; a summary table is printed.
"""

import os
import sys
import time

from extract import cache_key, load_cache
from llm import USAGE_LOG
from tutor import leaks, praises, start_session, tutor_reply
from verify import check_steps

OUTPUT_FILE = os.path.join("test_output", "tutor_transcripts.txt")
PAUSE_SECONDS = 2  # spread calls out a little; llm.py's retry handles any 429 that still happens

# Per image: a quick student (corrected line + final answer in one go, after the first hint)
# and a confused one: wrong -> don't know -> "yes" -> partial idea -> corrected line -> final answer.
SCRIPTS = {
    "ap_formula.jpeg": {
        "quick": "a_10 = 3 + (10 - 1) x 2 so the answer is 21",
        "confused": ["a_10 = 3 + (11 x 2)", "I don't know", "yes",
                     "I think I should use n - 1 instead of n", "a_10 = 3 + (9 x 2)", "a_10 = 21"]},
    "arith.jpeg": {
        "quick": "7 x 8 = 56 so the answer is 56",
        "confused": ["7 x 8 = 58", "I don't know", "yes", "I think I counted the eights wrong",
                     "7 x 8 = 56", "56"]},
    "distributive.jpeg": {
        "quick": "2x + 6 = 14 so the final answer is 4",
        "confused": ["2x + 5 = 14", "I don't know", "yes", "the 2 has to multiply the 3 as well",
                     "2x + 6 = 14", "x = 4"]},
    "exponent_error.jpeg": {
        "quick": "a^5, so the answer is a^5",
        "confused": ["a^(3 x 2)", "I don't know", "yes", "when we multiply we add the powers",
                     "a^5", "a^5"]},
    "fraction_error.jpeg": {
        "quick": "x = 4 x 2 so the answer is 8",
        "confused": ["x = 4 - 2", "I don't know", "yes", "I should multiply instead of divide",
                     "x = 4 x 2", "x = 8"]},
    "linear_move.jpeg": {
        "quick": "3x = 20 - 5 so x = 5",
        "confused": ["3x = 25 - 5", "I don't know", "yes", "the +5 should change sign when it moves across",
                     "3x = 15", "x = 5"]},
    "percentage.jpeg": {
        "quick": "(20 x 150)/100 = 30 so the answer is 30",
        "confused": ["(20 x 150)/100 = 35", "I don't know", "yes", "I think I divided by 100 wrongly",
                     "(20 x 150)/100 = 30", "30"]},
    "pythagoras.jpeg": {
        "quick": "C = sqrt(100) so the answer is C = 10",
        "confused": ["C = sqrt(82)", "I don't know", "yes", "36 + 64 is not 90", "C = sqrt(100)", "C = 10"]},
    "quad_sign.jpeg": {
        "quick": "(x - 2)(x - 3) = 0 so x = 2 or x = 3",
        "confused": ["(x - 1)(x - 6) = 0", "I don't know", "yes", "the signs inside the brackets should be minus",
                     "(x - 2)(x - 3) = 0", "x = 2 or x = 3"]},
    "trig.jpeg": {
        "quick": "cos^2 θ so the answer is cos^2 θ",
        "confused": ["1 - cos^2 θ", "I don't know", "yes", "I think I forgot a square", "cos^2 θ", "cos^2 θ"]},
}
# What the confused student's replies should be classified as, in order.
CONFUSED_EXPECTED = ["wrong", "dont_know", "no_attempt", "partial", "correct", "correct"]


def load_cached(name):
    """Only ever use the cache here: these tests must not spend vision-model tokens."""
    path = os.path.join("samples", name)
    return load_cache().get(cache_key(path))


def tokens_since(start):
    return sum(u["total"] for u in USAGE_LOG[start:])


def run_student(extracted, check, replies, log, turn_tokens):
    state = start_session(extracted, check, "en")
    log.append(f"  [L0] Tutor: {state['history'][-1]['text']}")
    for reply in replies:
        if state["solved"]:
            break
        time.sleep(PAUSE_SECONDS)
        start = len(USAGE_LOG)
        message = tutor_reply(state, reply)
        if len(USAGE_LOG) > start:  # "yes" and similar replies make no call
            turn_tokens.append(tokens_since(start))
        student = state["history"][-2]
        log.append(f"         Student: {reply}")
        log.append(f"         -> {student['outcome']} (by {student['decided_by']})")
        log.append(f"  [L{state['hint_level']}] Tutor: {message}")
    return state


def find_oddities(state, expected=None):
    odd = []
    history = state["history"]
    students = [h for h in history if h["role"] == "student"]
    for i, h in enumerate(history):
        if h["role"] != "student":
            continue
        tutor_msg = history[i + 1]["text"]
        if h["outcome"] in ("wrong", "dont_know", "no_attempt") and praises(tutor_msg):
            odd.append(f"praised a {h['outcome']} reply")
        if h["outcome"] != "solved" and leaks(state, tutor_msg):
            odd.append("hint leaked")
    if expected:
        got = [h["classification"] for h in students]
        for n, (want, have) in enumerate(zip(expected, got), start=1):
            if want != have:
                odd.append(f"reply {n}: {have} (expected {want})")
    if state["fallbacks"]:
        odd.append(f"{state['fallbacks']} fallback hint(s)")
    return odd


def main():
    names = sys.argv[1:] or sorted(SCRIPTS) + ["correct.jpeg"]
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    log, rows = [], []
    verify_tokens, turn_tokens = [], []

    for name in sorted(names):
        print(f"... {name}", flush=True)
        log += ["=" * 78, name, "=" * 78]
        try:
            extracted = load_cached(name)
            if extracted is None:
                raise RuntimeError("no cached extraction for this image")
            start = len(USAGE_LOG)
            check = check_steps(extracted)
            verify_tokens.append(tokens_since(start))
            if "error" in check:
                raise RuntimeError(check["error"])

            if name not in SCRIPTS:  # a correct solution: no ladder should start
                state = start_session(extracted, check, "en")
                log.append(f"  Tutor: {state['history'][-1]['text']}")
                ok = state["solved"] and len(state["history"]) == 1 and check["first_wrong_step"] is None
                rows.append((name, "n/a", "n/a", 0, "no", "" if ok else "started a hint ladder on a correct solution"))
                continue

            log.append("-- quick student")
            quick = run_student(extracted, check, [SCRIPTS[name]["quick"]], log, turn_tokens)
            log.append("-- confused student")
            confused = run_student(extracted, check, SCRIPTS[name]["confused"], log, turn_tokens)

            max_level = max(h["hint_level"] for s in (quick, confused) for h in s["history"] if h["role"] == "tutor")
            leaked = "yes" if quick["leaks_blocked"] or confused["leaks_blocked"] else "no"
            odd = find_oddities(quick) + find_oddities(confused, CONFUSED_EXPECTED)
            rows.append((name, "yes" if quick["solved"] else "NO", "yes" if confused["solved"] else "NO",
                         max_level, leaked, "; ".join(odd)))
        except Exception as e:
            # One broken image shouldn't stop the run.
            log.append(f"  ERROR: {type(e).__name__}: {e}")
            rows.append((name, "-", "-", "-", "-", f"ERROR: {e}"))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")

    header = ("image", "quick done", "confused done", "max level", "leak blocked", "anything odd")
    widths = [20, 10, 13, 9, 12, 0]
    print("\n" + " | ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("-" * 100)
    for row in rows:
        print(" | ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f"\nTranscripts: {OUTPUT_FILE}")

    # Token use, to plan how many demo runs fit in the daily budget.
    if USAGE_LOG:
        print("\nToken use (Groq only):")
        if verify_tokens:
            print(f"  check_steps (2 calls): {verify_tokens}")
        if turn_tokens:
            print(f"  per tutor turn: {turn_tokens}  (average {sum(turn_tokens) // len(turn_tokens)})")
        print(f"  total this run: {sum(u['total'] for u in USAGE_LOG)} tokens in {len(USAGE_LOG)} calls")


if __name__ == "__main__":
    main()
