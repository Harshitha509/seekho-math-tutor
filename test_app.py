"""End-to-end test of app.py with Streamlit's AppTest (real model calls).

Run:  python test_app.py [sample image]      (default: linear_move.jpeg)
"""

import sys

from streamlit.testing.v1 import AppTest

TIMEOUT = 900  # generous: a local Ollama model takes minutes to read an image


def texts(at):
    return [m.markdown[0].value for m in at.chat_message if m.markdown]


def main():
    sample = sys.argv[1] if len(sys.argv) > 1 else "linear_move.jpeg"
    at = AppTest.from_file("app.py", default_timeout=TIMEOUT)
    at.query_params["teacher"] = "1"  # show the Teacher view so we can check it hides secrets
    at.run()
    assert not at.exception, at.exception

    # 1. Pick a sample and read it.
    at.selectbox[0].set_value(sample)
    at.button(key="use_sample").click().run()
    assert not at.exception, at.exception
    assert "extracted" in at.session_state, [w.value for w in at.warning]
    print("Transcribed:", [s["written_text"] for s in at.session_state.extracted["steps"]])

    # 2. Confirm the transcription as it is.
    at.button(key="confirm").click().run()
    assert not at.exception, at.exception
    check = at.session_state.check
    print(f"Wrong line: {check['first_wrong_step']} ({check['error_type']}, {check['decided_by']})")

    if check["first_wrong_step"] is None:
        assert any("correct" in s.value.lower() for s in at.success), "expected a congratulations message"
        print("No mistakes: congratulated, no chat.")
        return

    # 3. The tutor's first hint is on screen; Teacher view must not leak secrets.
    print("Tutor:", texts(at)[-1])
    sidebar_text = " ".join(str(e.value) for e in at.sidebar.markdown)
    assert check["reference_answer"] not in sidebar_text and check["corrected_line"] not in sidebar_text

    # 4. Chat: a wrong reply, then the right line and answer.
    for reply in ["I don't know", "3x = 20 - 5 so x = 5" if sample == "linear_move.jpeg" else "I'm not sure"]:
        at.chat_input[0].set_value(reply).run()
        assert not at.exception, at.exception
        state = at.session_state.tutor
        print(f"You: {reply}\n  -> {state['history'][-2]['classification']}, level {state['hint_level']}")
        print("Tutor:", texts(at)[-1])

    if sample == "linear_move.jpeg":
        assert at.session_state.tutor["solved"], "expected the quick answer to finish the problem"
        assert at.success, "expected the solved message"
    if at.warning:
        print("Warnings shown:", [w.value for w in at.warning])
    print("OK")


if __name__ == "__main__":
    main()
