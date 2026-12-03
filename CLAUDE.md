# Project: AI Maths Tutor (Seekho Stage 1 assignment)

## Goal
A Class 10 student uploads a photo of a maths question + their handwritten attempt.
The app finds the FIRST step where their reasoning broke and guides them to fix it
with escalating hints. It must NEVER reveal the final answer or full solution.

## Stack
- Python 3.11, Streamlit UI
- Gemini (Google AI Studio) vision model for reading handwriting; key from .env via python-dotenv
- SymPy for checking whether consecutive steps are mathematically equivalent
- No database, no auth, no frontend framework

## Architecture
1. extract.py   – image → JSON {question, steps:[{line_no, written_text, sympy_expr|null}]}
2. Confirmation – show transcription to student, let them edit before analysis
3. verify.py    – SymPy checks step i vs i+1; first non-equivalent step = error.
                  If a step can't be parsed, fall back to LLM judgment and mark it as such.
                  Also produce a hidden reference solution (never shown to student).
4. tutor.py     – hint ladder state machine:
                  L0 point at the line, L1 conceptual question, L2 similar example with
                  DIFFERENT numbers, L3 targeted hint. Classify each student reply as
                  correct / partial / wrong / dont_know and escalate or advance.
                  Every hint passes a leak check: reject if it contains the final answer.
5. app.py       – Streamlit UI tying it together

## Rules
- NEVER commit .env or any API key. Check `git status` before every commit.
- At the end of every phase: run the code, make sure it works, then
  `git add -A && git commit -m "<clear message>" && git push`.
- Keep code simple and readable; I must explain every line in an interview.
- Add short comments explaining WHY, not what.
- Do not copy code from existing tutor projects. Credit any library in README.
- After each phase, give me a 5-line summary of what you built and any design decision I should understand.