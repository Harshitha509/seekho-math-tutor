"""Phase 4: Streamlit app. Run with:  streamlit run app.py"""

import hashlib
import logging
import os
import re
import tempfile

import pandas as pd
import streamlit as st

from extract import extract_steps, rebuild_sympy
from tutor import start_session, tutor_reply
from verify import check_steps

SAMPLES_DIR = "samples"
TEXT = {
    "en": {
        "title": "Seekho Maths Tutor",
        "intro": "Upload your working. I'll help you find where it went wrong, without giving away the answer.",
        "upload": "Upload a photo", "or_sample": "...or try a sample", "use_sample": "Use this sample",
        "reading": "Reading your work...", "checking": "Checking your steps...", "thinking": "Thinking...",
        "check_title": "Is this what you wrote?",
        "check_help": "Fix any line I read wrongly, then press the button.",
        "question": "Question", "line": "Line", "written": "What you wrote",
        "confirm": "This is what I wrote", "all_correct": "Every step is correct. Well done! 🎉",
        "your_steps": "Your working", "reply": "Type your answer or question...",
        "solved": "You solved it! Press 'Start over' to try another question.",
        "busy": "The tutor is busy right now. Please try again in a minute.",
        "failed": "Sorry, something went wrong. Please try again.",
        "no_maths": ("I couldn't find a maths question and working in this photo. "
                     "Try a clearer photo of your notebook page."),
        "try_again": "Try again",
    },
    "hi": {
        "title": "Seekho गणित ट्यूटर",
        "intro": "अपना हल अपलोड करो। मैं जवाब बताए बिना यह ढूँढने में मदद करूँगा कि गलती कहाँ हुई।",
        "upload": "फ़ोटो अपलोड करो", "or_sample": "...या कोई सैंपल चुनो", "use_sample": "यह सैंपल लो",
        "reading": "तुम्हारा हल पढ़ रहा हूँ...", "checking": "स्टेप्स जाँच रहा हूँ...", "thinking": "सोच रहा हूँ...",
        "check_title": "क्या तुमने यही लिखा था?",
        "check_help": "जो लाइन गलत पढ़ी गई हो उसे ठीक करो, फिर बटन दबाओ।",
        "question": "सवाल", "line": "लाइन", "written": "तुमने क्या लिखा",
        "confirm": "मैंने यही लिखा था", "all_correct": "हर स्टेप सही है। बहुत बढ़िया! 🎉",
        "your_steps": "तुम्हारा हल", "reply": "अपना जवाब या सवाल लिखो...",
        "solved": "तुमने हल कर लिया! दूसरा सवाल करने के लिए 'Start over' दबाओ।",
        "busy": "ट्यूटर अभी व्यस्त है। एक मिनट बाद फिर कोशिश करो।",
        "failed": "माफ़ करना, कुछ गड़बड़ हो गई। फिर से कोशिश करो।",
        "no_maths": "इस फ़ोटो में मुझे गणित का सवाल और हल नहीं मिला। अपनी कॉपी के पन्ने की साफ़ फ़ोटो लो।",
        "try_again": "फिर से कोशिश करो",
    },
}


# Labels students write before a line: "QUESTION :", "Step 2 =>", "Answer =".
LABEL = re.compile(r"^\s*(?:question|step\s*\d+|answer|ans)\b\s*(?:=>|->|:|=|-)?\s*", re.IGNORECASE)


def without_label(text):
    return LABEL.sub("", text, count=1) or text


log = logging.getLogger("seekho")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def friendly_error(error_text, t):
    # Students only see a friendly line; the real error goes to the terminal and the teacher view,
    # so a quota limit can be told apart from a real bug.
    log.warning("model call failed: %s", error_text)
    st.session_state.last_error = str(error_text)[:500]
    busy_signs = ("429", "503", "quota", "rate", "busy", "unavailable", "timeout")
    return t["busy"] if any(s in str(error_text).lower() for s in busy_signs) else t["failed"]


def start_over():
    for key in list(st.session_state.keys()):
        if key != "lang_choice":
            del st.session_state[key]


def save_upload(uploaded):
    # extract_steps takes a file path, so write the upload to a temp file.
    suffix = os.path.splitext(uploaded.name)[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded.getvalue())
        return f.name


def read_image(path, t):
    """Read the photo once. Returns True on success; on failure remembers why, and never reruns."""
    st.session_state.pop("read_problem", None)
    st.session_state.pop("retry_path", None)
    with st.spinner(t["reading"]):
        extracted = extract_steps(path)
    if "error" in extracted:
        st.session_state.read_problem = friendly_error(extracted["error"], t)
        st.session_state.retry_path = path  # a busy API may work next time, so offer a retry
        return False
    if not extracted["question"] or not extracted["steps"]:
        # Retrying gives the same answer for the same photo, so no retry button here.
        st.session_state.read_problem = t["no_maths"]
        return False
    st.session_state.image_path = path
    st.session_state.extracted = extracted
    return True


def choose_image(t):
    # A key lets "Start over" clear the upload too.
    uploaded = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"], key="uploader")
    if uploaded is not None:
        # The file stays in the uploader on every rerun, so remember which one we've already read.
        file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("upload_hash") != file_hash:
            st.session_state.upload_hash = file_hash
            if read_image(save_upload(uploaded), t):
                st.rerun()

    samples = sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
    choice = col1.selectbox(t["or_sample"], samples)
    if col2.button(t["use_sample"], key="use_sample"):
        if read_image(os.path.join(SAMPLES_DIR, choice), t):
            st.rerun()

    if st.session_state.get("read_problem"):
        st.warning(st.session_state.read_problem)
        if st.session_state.get("retry_path") and st.button(t["try_again"], key="try_again"):
            if read_image(st.session_state.retry_path, t):
                st.rerun()


def confirm_transcription(t):
    extracted = st.session_state.extracted
    st.subheader(t["check_title"])
    st.caption(t["check_help"])

    col_img, col_text = st.columns(2)
    col_img.image(st.session_state.image_path, width="stretch")
    with col_text:
        question = st.text_input(t["question"], extracted["question"])
        table = pd.DataFrame({t["line"]: [s["line_no"] for s in extracted["steps"]],
                              t["written"]: [s["written_text"] for s in extracted["steps"]]})
        edited = st.data_editor(table, hide_index=True, num_rows="fixed", width="stretch",
                                disabled=[t["line"]], key="lines_editor")

    if st.button(t["confirm"], type="primary", key="confirm"):
        steps = [dict(s) for s in extracted["steps"]]
        changed = []
        for step, new_text in zip(steps, edited[t["written"]]):
            if str(new_text).strip() != step["written_text"]:
                step["written_text"] = str(new_text).strip()
                changed.append(step["line_no"])
        if changed:
            # Only the edited lines need new SymPy, and they're done in one call.
            with st.spinner(t["checking"]):
                result = rebuild_sympy(steps, changed)
            if "error" in result:
                st.session_state.error = friendly_error(result["error"], t)
                return
            steps = result["steps"]
        st.session_state.extracted = {"question": question.strip(), "steps": steps}
        st.session_state.confirmed = True
        st.rerun()


def run_check(t):
    with st.spinner(t["checking"]):
        check = check_steps(st.session_state.extracted)
    if "error" in check:
        st.session_state.error = friendly_error(check["error"], t)
        st.session_state.confirmed = False
        return
    st.session_state.check = check
    if check["first_wrong_step"] is not None:
        with st.spinner(t["thinking"]):
            st.session_state.tutor = start_session(st.session_state.extracted, check, st.session_state.lang)


def show_steps(t):
    extracted, check = st.session_state.extracted, st.session_state.check
    st.subheader(t["your_steps"])
    st.markdown(f"**{t['question']}:** {without_label(extracted['question'])}")
    lines = []
    for step in extracted["steps"]:
        # Escape Markdown so "2*x*3" shows as written instead of turning into italics.
        written = without_label(step["written_text"]).replace("*", r"\*").replace("_", r"\_").replace("$", r"\$")
        text = f"{t['line']} {step['line_no']}: {written}"
        # Gently highlighting the wrong line is the L0 hint, so it's fine to show.
        lines.append(f":orange-background[{text}]" if step["line_no"] == check["first_wrong_step"] else text)
    st.markdown("  \n".join(lines))


def chat(t):
    state = st.session_state.tutor
    state["language"] = st.session_state.lang  # the sidebar toggle applies from the next hint

    for entry in state["history"]:
        with st.chat_message("assistant" if entry["role"] == "tutor" else "user"):
            st.write(entry["text"])

    if state["solved"]:
        st.success(t["solved"])
        return

    reply = st.chat_input(t["reply"])
    if reply:
        fallbacks_before = state["fallbacks"]
        try:
            with st.spinner(t["thinking"]):
                tutor_reply(state, reply)
        except Exception as e:
            st.session_state.error = friendly_error(e, t)
        if state.get("llm_error") and state["fallbacks"] > fallbacks_before:
            # The tutor still answered with a safe fixed hint, but say why it's short.
            st.session_state.error = friendly_error(state["llm_error"], t)
        st.rerun()


def sidebar():
    with st.sidebar:
        choice = st.radio("Language / भाषा", ["English", "हिंदी"], key="lang_choice", horizontal=True)
        st.session_state.lang = "hi" if choice == "हिंदी" else "en"
        st.button("Start over", on_click=start_over, width="stretch")


def teacher_view():
    # Hidden from students; open the app with ?teacher=1 to see how it decided.
    if st.query_params.get("teacher") != "1":
        return
    with st.sidebar:
        with st.expander("Teacher view", expanded=False):
            if st.session_state.get("last_error"):
                st.write(f"**Last error:** {st.session_state.last_error}")
            check = st.session_state.get("check")
            state = st.session_state.get("tutor")
            if not check:
                st.caption("Nothing checked yet.")
                return
            # Deliberately no reference_answer or corrected_line here: the student can open this too.
            st.write(f"**Wrong line:** {check['first_wrong_step']}")
            st.write(f"**Error type:** {check['error_type']}")
            st.write(f"**Decided by:** {check['decided_by']}")
            if state:
                st.write(f"**Hint level:** {state['hint_level']}  ·  **Stage:** {state['stage']}")
                replies = [h for h in state["history"] if h["role"] == "student"]
                if replies:
                    st.dataframe(pd.DataFrame({
                        "reply": [h["text"] for h in replies],
                        "classified": [h["classification"] for h in replies],
                        "by": [h["decided_by"] for h in replies],
                    }), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Seekho Maths Tutor", page_icon="✏️", layout="wide")
    sidebar()
    page(TEXT[st.session_state.lang])
    teacher_view()


def page(t):
    st.title(t["title"])
    st.caption(t["intro"])

    if st.session_state.get("error"):
        st.warning(st.session_state.pop("error"))

    if "extracted" not in st.session_state:
        choose_image(t)
    elif not st.session_state.get("confirmed"):
        confirm_transcription(t)
    else:
        if "check" not in st.session_state:
            run_check(t)
            st.rerun()
        if st.session_state.check["first_wrong_step"] is None:
            show_steps(t)
            st.success(t["all_correct"])
            return
        col_steps, col_chat = st.columns([2, 3])
        with col_steps:
            st.image(st.session_state.image_path, width="stretch")
            show_steps(t)
        with col_chat:
            chat(t)


main()
