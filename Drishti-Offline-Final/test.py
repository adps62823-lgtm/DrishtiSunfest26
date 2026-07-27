"""
Moondream 0.5B - standalone laptop test (same code will run unchanged on Pi 5)
================================================================================
This is a quick, isolated test - not yet wired into drishti_local.py - so you
can measure REAL numbers on your own hardware before committing to a rebuild.

Setup:
    pip install moondream==0.0.6 pillow opencv-python

    Then download the 0.5B int8 model (~593MB) - NOT via transformers, this is
    Moondream's own file format:
      1. Open this in your browser (or use curl below):
         https://huggingface.co/vikhyatk/moondream2/resolve/9dddae84d54db4ac56fe37817aeaeb502ed083e2/moondream-0_5b-int8.mf.gz?download=true
      2. It downloads as a .gz - extract it (7-Zip, or `gzip -d` on Linux/Mac)
         to get "moondream-0_5b-int8.mf"
      3. Place that .mf file in this same folder

    curl alternative (run in this folder):
      curl -L -o moondream-0_5b-int8.mf.gz "https://huggingface.co/vikhyatk/moondream2/resolve/9dddae84d54db4ac56fe37817aeaeb502ed083e2/moondream-0_5b-int8.mf.gz?download=true"
      Then extract the .gz to get the .mf file (7-Zip on Windows, or `gzip -d` on Mac/Linux).

Run:
    python moondream_test.py
"""

import os
import time
import cv2
from PIL import Image
import moondream as md

MODEL_PATH = "moondream-0_5b-int8.mf"

# Moondream's own docs/tutorials recommend feeding it images at 512x512 or
# smaller - larger images have been reported to take 30-45s to encode instead
# of under 10s, since the model reportedly downsamples internally anyway.
TARGET_SIZE = (512, 512)


def capture_and_resize():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not access webcam.")
    for _ in range(5):  # warm up
        cam.read()
    ok, frame = cam.read()
    cam.release()
    if not ok:
        raise RuntimeError("Failed to capture frame.")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    image = image.resize(TARGET_SIZE)
    return image


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: {MODEL_PATH} not found. See the setup instructions in this file's docstring.")
        return

    print("Loading model...")
    t0 = time.time()
    model = md.vl(model=MODEL_PATH)
    t1 = time.time()
    print(f"[Model load time: {t1 - t0:.2f}s]  (one-time cost per session)\n")

    print("Capturing frame from webcam...")
    image = capture_and_resize()

    t2 = time.time()
    encoded_image = model.encode_image(image)
    t3 = time.time()
    print(f"[Image encode time: {t3 - t2:.2f}s]  (paid once per image, before any questions)\n")

    # Test 1: short/constrained answer (matches the official benchmark's
    # "answer only yes or no" style question, for a clean baseline number)
    t4 = time.time()
    short_answer = model.query(encoded_image, "Answer only yes or no. Is there a person in this image?")["answer"]
    t5 = time.time()
    print(f"[Short-answer query time: {t5 - t4:.2f}s]")
    print(f"  Answer: {short_answer}\n")

    # Test 2: a real 6-7 sentence description - this is your actual target use
    # case, so this number matters far more than the yes/no one above.
    t6 = time.time()
    long_answer = model.query(
        encoded_image,
        "Describe this scene for a blind person in detail: what objects and people "
        "are present, their approximate positions, and anything that looks like a "
        "hazard. Use 6-7 full sentences.",
    )["answer"]
    t7 = time.time()
    print(f"[Long-description query time: {t7 - t6:.2f}s]")
    print(f"  Answer: {long_answer}\n")

    total_first_image = (t3 - t2) + (t7 - t6)
    print(f"[TOTAL for one image, long description, model already loaded: {total_first_image:.2f}s]")
    print("(This total - encode + long answer - is the number to compare against your 7-10s target.)")


if __name__ == "__main__":
    main()