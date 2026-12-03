"""Run extract + verify (backend from LLM_BACKEND in .env) on every sample and score against samples/expected.txt.

Usage: python test_verify.py [image names...]   (no names = every image)

expected.txt format, one image per line:
    quad_sign.jpeg: 2
    correct.jpeg: none
"""

import os
import sys

from extract import extract_steps
from llm import default_backend
from verify import check_steps

SAMPLES_DIR = "samples"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def load_expected(path):
    expected = {}
    if not os.path.isfile(path):
        return expected
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" not in line or line.strip().startswith("#"):
                continue
            name, value = line.split(":", 1)
            value = value.strip().lower()
            expected[name.strip()] = None if value in ("none", "null", "") else int(value)
    return expected


def main():
    expected_path = os.path.join(SAMPLES_DIR, "expected.txt")
    expected = load_expected(expected_path)
    images = sys.argv[1:] or sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith(IMAGE_EXTS))

    print("Backend:", default_backend())
    correct = scored = 0
    for name in images:
        print("=" * 70)
        print(name)
        # extract_steps caches by image hash, so re-runs don't re-read images.
        extracted = extract_steps(os.path.join(SAMPLES_DIR, name))
        if "error" in extracted:
            print("  extract error:", extracted["error"])
            continue
        for step in extracted["steps"]:
            print(f"  {step['line_no']}. {step['written_text']:<30} sympy: {step['sympy_expr']}")

        result = check_steps(extracted)
        if "error" in result:
            print("  verify error:", result["error"])
            continue
        print(f"  -> wrong line: {result['first_wrong_step']}, type: {result['error_type']}, "
              f"decided_by: {result['decided_by']}")
        print(f"     note: {result['explanation_for_tutor']}")

        if name in expected:
            scored += 1
            ok = result["first_wrong_step"] == expected[name]
            correct += ok
            print(f"     expected: {expected[name]}  {'OK' if ok else 'MISMATCH'}")

    print("=" * 70)
    if scored:
        print(f"Score: {correct}/{scored} correct")
    else:
        print(f"No expected answers found in {expected_path}, so no score.")


if __name__ == "__main__":
    main()
