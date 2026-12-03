"""Chat with the tutor in the terminal, to test conversations before there's a UI.

Usage: python tutor_cli.py [--hi] [--debug]
  --hi     hints in Hindi
  --debug  show the hidden check result and the hint level / classification each turn
"""

import os
import sys

from extract import extract_steps
from tutor import start_session, tutor_reply
from verify import check_steps

SAMPLES_DIR = "samples"


def pick_image():
    images = sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    for i, name in enumerate(images, start=1):
        print(f"  {i}. {name}")
    choice = input("Pick an image number: ").strip()
    return os.path.join(SAMPLES_DIR, images[int(choice) - 1])


def main():
    debug = "--debug" in sys.argv
    language = "hi" if "--hi" in sys.argv else "en"

    path = pick_image()
    print("Reading your work...")
    extracted = extract_steps(path)
    if "error" in extracted:
        print("Could not read the image:", extracted["error"])
        return
    if not extracted["question"] or not extracted["steps"]:
        print("I couldn't find a maths question and working in this photo.")
        return

    print("\nQuestion:", extracted["question"])
    for step in extracted["steps"]:
        print(f"  Line {step['line_no']}: {step['written_text']}")

    check = check_steps(extracted)
    if "error" in check:
        print("Could not check the work:", check["error"])
        return
    if debug:
        print(f"\n[debug] wrong line {check['first_wrong_step']}, {check['error_type']}, "
              f"decided by {check['decided_by']}; answer {check['reference_answer']}")

    state = start_session(extracted, check, language)
    print("\nTutor:", state["history"][-1]["text"])

    while not state["solved"]:
        reply = input("\nYou: ").strip()
        if reply.lower() in ("quit", "exit"):
            break
        message = tutor_reply(state, reply)
        if debug:
            student = state["history"][-2]
            print(f"[debug] {student['classification']} (by {student['decided_by']}), "
                  f"now hint level {state['hint_level']}, stage {state['stage']}")
        print("Tutor:", message)


if __name__ == "__main__":
    main()
