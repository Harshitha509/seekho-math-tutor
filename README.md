# Seekho Maths Tutor

A Class 10 student uploads a photo of a maths question and their handwritten attempt. The app finds the first line where their thinking broke and guides them to fix it with hints, without giving away the answer.

Demo video: https://drive.google.com/drive/folders/1fzjUM1ruiKHWnPRi0Ga7sQsXT9z6I--m?usp=drive_link

## How it works

```
 photo of question + working
            |
            v
 extract.py   vision model reads the photo into lines of text + SymPy expressions
            |
            v
 app.py       student checks the transcription and fixes any misread line
            |
            v
 verify.py    SymPy compares each line with the one before it; first change = wrong line
              (the LLM only judges lines SymPy can't parse)
            |
            v
 tutor.py     hint ladder L0 -> L3; every reply is checked with SymPy,
              every hint goes through a leak check before it is shown
```

![Confirm screen](docs/confirm.png)
*The student checks what was read before anything is marked wrong.*

![Tutor chat](docs/tutor_chat.png)
*The tutor points at line 2 and climbs the hint ladder; the Teacher view shows what's happening inside.*

## Key design decisions

**SymPy decides the wrong line wherever it can.** Each line is compared with the previous one (expressions by simplifying the difference plus random numeric checks, equations by comparing solution sets). The LLM is only asked about lines SymPy can't parse, and every result records which of the two decided it (`decided_by`). In the latest full `test_verify.py` run, SymPy decided 10 of the 11 samples and the LLM decided 1 (`ap_formula.jpeg`).

**The student confirms the transcription.** Handwriting recognition makes mistakes. Showing the transcription first, with every line editable, means an OCR misread isn't blamed on the student. Edited lines get new SymPy expressions in one text-only call.

**Hint ladder, never the answer.**

| Level | What the tutor does |
|---|---|
| L0 | Points at the wrong line |
| L1 | Asks a question about the idea behind it |
| L2 | Shows a worked example with different numbers |
| L3 | Gives a targeted hint about the specific slip |

After L3 the tutor asks a smaller question instead of giving more away.

Student replies are checked with SymPy first:

- A full line is compared with the line before the mistake.
- If the student writes only one side (for example `2x + 6`), SymPy compares it with the matching side of the corrected line. If it's right, the tutor asks for the whole line.
- A correct final answer on its own gets "Now show me what line N should be".
- The LLM only classifies a reply when SymPy can't decide, such as a bare number answering a sub-question or a sentence with no maths. Even then, words or half a line never count as the fixed line: the student is moved on only when they write a whole line. If SymPy can't compare that line (for example, an unusual form), the LLM's judgement is used. The Teacher view shows which one decided each reply.

**The leak check is in code, not another LLM call.** Before a hint is shown, it is checked for:

- the reference answer and the corrected line, including forms like "x = 5" and "x is 5";
- while the student is fixing the line, any number that is in the corrected line but not in what the student wrote (for `2x + 3 = 14` → `2x + 6 = 14`, that's 6). L3 may name the operation ("what is 2 × 3?") but not its result.

A failed check means one retry with a stricter instruction, then a fixed safe hint. This is cheaper than a second model call and behaves the same every time. LaTeX the model writes (such as `3\times2`) is turned into plain text before it is shown.

**Staying within free-tier limits.** Groq's free tier limits each model separately, so reading the photo and the text work (checking and tutoring) use two different models. Photo transcriptions are cached by a hash of the original file, so a sample is never sent twice. Images are shrunk to at most 1280 px (JPEG, quality 85) before sending.

Measured on `linear_move.jpeg` with gpt-oss-120b:

| Call | Tokens |
|---|---|
| Checking the steps (2 calls) | 1,232 |
| First hint | 479 |
| One tutor turn | 557 |

So a session with about 6 replies costs roughly 5,300 text tokens.

**Teacher view.** Opening the app with `?teacher=1` adds a sidebar panel with the wrong line, error type, `decided_by`, hint level, how each reply was classified, and the last real error (students only see "The tutor is busy"). It never shows the answer or the corrected line. It is hidden from students.

![Solved](docs/solved.png)
*Half a line is checked by SymPy and marked partial; the full line plus answer solves it.*

**Hindi hints.** Hints can be switched to Hindi from the sidebar, since Seekho teaches in learners' own languages.

![Hindi hints](docs/hindi.png)

**Photos with no maths.** If the photo has no question or no working, the app says so ("I couldn't find a maths question and working in this photo...") instead of inventing an error.

![No maths found](docs/no_math.png)

## Bugs found through testing

- The LLM marked a verbal explanation ("the +5 should change sign") as a fix. Now words alone never count: the student has to write the line, and SymPy checks it wherever it can.
- A correct final answer given in the same message as the fixed line was ignored. Now both are checked in one turn.
- A hint said "For example, 3×2 becomes 6, not 8", using the student's own numbers and giving away the 6. Now hints are checked for numbers from the corrected line that the student hasn't written.
- "it will be 2x + 6" was marked as a fix by the LLM, because SymPy couldn't compare one side with a whole equation. Now SymPy checks one side against the matching side of the corrected line, and the student is asked for the whole line.
- A failed upload made the page re-read the same file forever (578 vision calls in 20 seconds in a stubbed test). Now each upload is read once, with a "Try again" button.

## Models I tried

| Model | Result |
|---|---|
| Gemini (Google AI Studio) | Read handwriting well, but the free quota (about 20 requests a day) ran out in one test run. |
| Qwen2.5-VL 3b, local via Ollama | Works and is fully open source, but slow on a laptop CPU: 154.5 s per image on average over the 11 samples (`compare.py`). Too weak for reliable tutoring. |
| **Groq: qwen/qwen3.8-27b + openai/gpt-oss-120b** | Chosen. Qwen reads the photo, gpt-oss-120b does the checking and tutoring. Both are open-weights, fast and on a free tier. |

Groq currently offers only one vision model, so there is no fallback if it is unavailable. The Gemini and Ollama backends are still in the code and can be chosen with `LLM_BACKEND` in `.env`.

## Results

**Finding the wrong line:** 11/11 on my samples. All 10 wrong lines were found, and `correct.jpeg` was not flagged.

**Tutor tests:** `test_tutor.py` runs two scripted students on each sample. A quick student sends the fixed line and the answer in one message. A confused student goes through a wrong reply, "I don't know", "yes", a partial idea, the fixed line and the answer.

- Full run on all samples: the confused student solved every one of the 10 problems. The quick student solved 8 of 10. The two failures were parsing bugs in reading the student's reply: `a_10` and an uppercase `C`. Both were fixed and the two samples re-run, and both students then solved them.
- No ladder was started on `correct.jpeg`.
- Known imperfections from those runs: on `arith.jpeg` one partial reply was classified as "don't know", and a few turns used the fixed fallback hint.
- The tutor has changed since that full run (stricter L1 hints, and a correct answer on its own now asks for the fixed line). Those later changes were re-tested on `linear_move`, `distributive` and `arith` only, to save tokens.

## Setup

You need Python 3.11 or newer and a free Groq API key.

**Windows (PowerShell)**
```
git clone https://github.com/Harshitha509/seekho-math-tutor.git
cd seekho-math-tutor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

**Mac / Linux**
```
git clone https://github.com/Harshitha509/seekho-math-tutor.git
cd seekho-math-tutor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then get a free API key at [console.groq.com](https://console.groq.com), put it in `.env` as `GROQ_API_KEY=...`, and run:

```
streamlit run app.py
```

Use the sample dropdown to try it without uploading. Open `localhost:8501/?teacher=1` to see the Teacher view.

## Tests

| File | What it checks | Uses API tokens? |
|---|---|---|
| `test_verify.py` | Transcription + wrong-line detection on every sample, scored against `samples/expected.txt` | Text tokens; vision only for images not already cached |
| `test_tutor.py` | Two scripted students per sample: classification, leaks, praise for wrong replies, whether they solve it | Text tokens; transcriptions come from the cache only |
| `test_app.py` | The whole Streamlit app end to end (upload, confirm, check, chat to solved, Teacher view hides the answer) | Text tokens; sample image from the cache |
| `test_upload.py` | Upload flow: one message and no loop on failure, "Try again", no-maths message, images shrunk, real error in Teacher view | None (vision call is stubbed) |

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `extract.py` | Photo to question + lines + SymPy expressions; cache; image shrinking |
| `verify.py` | Finds the first wrong line (SymPy first, LLM fallback) and the hidden reference answer |
| `tutor.py` | Hint ladder, reply checking, leak and praise checks |
| `llm.py` | One function, `ask_json`, for Groq, Gemini and Ollama, with retries |
| `tutor_cli.py` | Chat with the tutor in the terminal |
| `compare.py` | Runs every backend on every sample and times them |
| `test_*.py` | Tests (see above) |
| `samples/` | 11 sample photos and `expected.txt` |
| `.streamlit/config.toml` | Hides Streamlit's toolbar menu and Deploy button |
| `.env.example` | Settings to copy into `.env` |

## Limitations

- Handwriting OCR can misread. It was tested on 11 samples in my own handwriting only.
- Only the first mistake is tutored. A second, independent mistake isn't pointed out separately.
- SymPy covers algebra-style steps. Geometry, word problems and proofs fall back to the LLM.
- Hints are written by an LLM, so the levels aren't perfectly strict: a lower level occasionally hints at the rule. The answer itself is blocked by a code-level leak check, which catches common wordings only.
- It depends on Groq's free-tier limits. At the limit, the app shows "The tutor is busy".
- Hindi hints can have small grammar slips.
- It runs locally and is not deployed.

## What I'd do with more time

- Test with real students' notebooks.
- Run the open-source model on a GPU server, so the app doesn't depend on a third-party free tier.
- A stronger leak check.
- Support for more than one mistake, and for geometry and word problems.

## Credits

- [SymPy](https://www.sympy.org) for checking the maths
- [Streamlit](https://streamlit.io) for the app
- [Pillow](https://python-pillow.org) for shrinking images
- [pandas](https://pandas.pydata.org) for the tables in the app
- [python-dotenv](https://github.com/theskumar/python-dotenv) for loading `.env`
- [Groq](https://groq.com) for hosting the models
- [Qwen](https://github.com/QwenLM) (Alibaba Cloud) vision models, through Groq and [Ollama](https://ollama.com)
- [gpt-oss](https://github.com/openai/gpt-oss) (OpenAI, open-weights) for checking and tutoring
- The [OpenAI Python client](https://github.com/openai/openai-python), used for Groq's OpenAI-compatible API
- [google-genai](https://github.com/googleapis/python-genai) for the Gemini backend

Built with help from Claude Code (AI coding assistant). Design decisions, testing and model choices are my own.
