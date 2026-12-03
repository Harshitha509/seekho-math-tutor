"""Offline test of the upload flow: the vision call is stubbed, so no tokens are spent.

Run:  python test_upload.py

Checks that a failed read shows one message and doesn't loop, that "Try again" retries,
that the real error appears in the teacher view, that a photo with no maths gets the right
message, and that images are shrunk before sending.
"""

import io
import json
import os

from PIL import Image
from streamlit.testing.v1 import AppTest

import extract
import llm

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
calls = []  # (width, height, format) of every image the stub was sent
reply = {"mode": "rate_limit"}


class FakeRateLimit(Exception):
    status_code = 429

    class response:
        headers = {"retry-after": "600"}  # long wait, so llm.py gives up at once instead of sleeping


def vision_stub(prompt, image_path):
    with Image.open(image_path) as img:
        calls.append((img.width, img.height, img.format))
    if reply["mode"] == "rate_limit":
        raise FakeRateLimit("rate limited (stub)")
    if reply["mode"] == "no_maths":
        return json.dumps({"question": "", "steps": []})
    return json.dumps({"question": "Solve 2x = 6", "steps": [
        {"line_no": 1, "written_text": "2x = 6", "sympy_expr": "Eq(2*x, 6)"},
        {"line_no": 2, "written_text": "x = 4", "sympy_expr": "Eq(x, 4)"}]})


def random_png(seed):
    # A noisy, non-maths "screenshot", bigger than the 1280 px limit.
    buf = io.BytesIO()
    Image.effect_noise((1600 + seed, 1200), 80).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def warnings(at):
    return [w.value for w in at.warning]


def main():
    llm.CALLERS["groq"] = vision_stub
    extract._save_to_cache = lambda key, result: None  # keep test images out of the real cache

    # (a) Rate limit: one message, no loop, and Try again retries only when clicked.
    at = AppTest.from_file(APP, default_timeout=30)
    at.query_params["teacher"] = "1"
    at.run()
    assert not any("Upload" in m.value and "→" in m.value for m in at.markdown), "step indicator still shown"
    at.file_uploader[0].upload("screenshot.png", random_png(1), "image/png")
    at.run()
    assert len(calls) == 1, f"expected 1 vision call, got {len(calls)}"
    assert len(warnings(at)) == 1 and "busy" in warnings(at)[0], warnings(at)
    print(f"(a) failed read: 1 call, message: {warnings(at)[0]!r}")
    teacher = [m.value for m in at.sidebar.markdown if "Last error" in m.value]
    assert teacher and "rate limited (stub)" in teacher[0], "real error missing from teacher view"
    print(f"    teacher view: {teacher[0][:90]}...")

    at.run()  # an unrelated rerun must not read the photo again
    assert len(calls) == 1, f"photo was read again on rerun ({len(calls)} calls)"
    print("    rerun: still 1 call, no loop")

    at.button(key="try_again").click().run()
    assert len(calls) == 2 and len(warnings(at)) == 1, (len(calls), warnings(at))
    print("    Try again (still busy): 2 calls, still one message")

    reply["mode"] = "ok"
    at.button(key="try_again").click().run()
    assert len(calls) == 3 and "extracted" in at.session_state and not warnings(at)
    print("    Try again (API back): read OK, moved on to 'Check what I read'")

    # (b) No maths in the photo: the no-maths message, no retry button, no verify or tutor.
    reply["mode"] = "no_maths"
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.file_uploader[0].upload("random.png", random_png(2), "image/png")
    at.run()
    at.run()
    assert len(calls) == 4, f"expected 1 more call, got {len(calls) - 3}"
    assert len(warnings(at)) == 1 and "couldn't find a maths question" in warnings(at)[0]
    assert not [b for b in at.button if b.key == "try_again"], "no-maths photos shouldn't offer a retry"
    assert "check" not in at.session_state and "tutor" not in at.session_state
    print(f"(b) no maths: 1 call, message: {warnings(at)[0]!r}, no retry button, no verify")

    # (c) Every image sent was shrunk to a JPEG of at most 1280 px.
    assert all(max(w, h) <= 1280 and fmt == "JPEG" for w, h, fmt in calls), calls
    print(f"(c) images sent: {sorted(set(calls))} (originals were 1601x1200 and 1602x1200 PNG)")
    print("OK")


if __name__ == "__main__":
    main()
