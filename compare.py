"""Run every extraction backend on each image in samples/ and print them side by side."""

import os
import time

from extract import extract_steps

SAMPLES_DIR = "samples"
BACKENDS = ["groq", "ollama", "gemini"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png")
COL = 40
WIDTH = COL * len(BACKENDS) + 3 * (len(BACKENDS) - 1)


def as_lines(result):
    if "error" in result:
        return ["ERROR: " + result["error"]]
    lines = ["Q: " + result["question"]]
    for step in result["steps"]:
        lines.append(f"{step['line_no']}. {step['written_text']}")
        lines.append(f"   sympy: {step['sympy_expr']}")
    return lines


def wrap(text, width):
    # Split long lines so the two columns stay aligned.
    return [text[i:i + width] for i in range(0, len(text), width)] or [""]


def main():
    images = sorted(f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith(IMAGE_EXTS))
    totals = {b: 0.0 for b in BACKENDS}

    for name in images:
        path = os.path.join(SAMPLES_DIR, name)
        columns, times = [], {}
        for backend in BACKENDS:
            start = time.perf_counter()
            result = extract_steps(path, backend, use_cache=False)
            times[backend] = time.perf_counter() - start
            totals[backend] += times[backend]
            columns.append([part for line in as_lines(result) for part in wrap(line, COL)])

        print("=" * WIDTH)
        print(name)
        print(" | ".join(f"{b} ({times[b]:.1f}s)".ljust(COL) for b in BACKENDS))
        print("-" * WIDTH)
        height = max(len(c) for c in columns)
        for row in range(height):
            cells = [c[row] if row < len(c) else "" for c in columns]
            print(" | ".join(cell.ljust(COL) for cell in cells))

    print("=" * WIDTH)
    for b in BACKENDS:
        avg = totals[b] / len(images) if images else 0
        print(f"{b}: total {totals[b]:.1f}s, average {avg:.1f}s per image")


if __name__ == "__main__":
    main()
