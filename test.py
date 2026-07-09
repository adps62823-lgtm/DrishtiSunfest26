"""
DRISHTI v2 - FULLY LOCAL prototype (no cloud APIs, no internet after setup)
============================================================================
Everything runs on your machine:

  Webcam frame --> SmolVLM-256M (local)   --> spoken description
  Microphone   --> faster-whisper (local) --> voice command routing
  Text output  --> Piper TTS (local)      --> natural-sounding speech
  Face ID      --> YuNet + SFace (local)  --> "who is this" recognition

This is deliberately the smallest capable model at each stage, chosen
because your laptop is assumed no more powerful than the target Pi 5 8GB.
Expect scene descriptions to take several seconds on CPU, and be shorter/
plainer than the cloud version's output - that's the real trade-off of
running fully offline on modest hardware.

First run downloads model weights + the Piper voice (~1-1.5GB total,
one-time, needs internet). Every run after that works completely offline.

Setup:
    pip install -r requirements_local.txt
    python -m piper.download_voices en_US-lessac-medium   # one-time, ~60MB
    Also download the two face model files - see face_id.py's docstring.
    python drishti_local.py

Controls:
    Press a single key - no Enter required.
    d = describe scene (short)   l = describe scene (long/elaborate)
    r = read text   e = enroll a face   w = who is this
    v = voice command   q = quit
"""

import os
import sys
import time
import threading
import tempfile
import wave
import cv2
import torch

torch.set_num_threads(os.cpu_count())  # use all logical cores for CPU inference
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from faster_whisper import WhisperModel
from piper import PiperVoice
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write as write_wav, read as read_wav
import face_id

# ---------- Keypress backend (instant, no Enter) ----------
# msvcrt is built into Python on Windows - no extra pip install needed.
# On Mac/Linux we fall back to a termios/tty based reader so the same
# code still works if you ever run this off the Pi 5 / a non-Windows box.
if os.name == "nt":
    import msvcrt

    def get_key(timeout=0.1):
        """Return a single lowercase char if a key was pressed within
        `timeout` seconds, otherwise return None. Non-blocking."""
        end = time.time() + timeout
        while time.time() < end:
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                try:
                    return ch.decode("utf-8", errors="ignore").lower()
                except Exception:
                    return None
            time.sleep(0.01)
        return None
else:
    import termios
    import tty
    import select

    def get_key(timeout=0.1):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            rlist, _, _ = select.select([sys.stdin], [], [], timeout)
            if rlist:
                return sys.stdin.read(1).lower()
            return None
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


# ---------- Config ----------
VLM_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"   # smallest VLM; swap to
                                                         # "HuggingFaceTB/SmolVLM-500M-Instruct"
                                                         # for better quality if your laptop handles it
WHISPER_MODEL_SIZE = "tiny.en"                          # smallest/fastest STT model
DEVICE = "cpu"                                          # assume no GPU, matches Pi 5

# Piper voice: run this once before first use (downloads ~60MB to this folder):
#   python -m piper.download_voices en_US-lessac-medium
PIPER_VOICE_PATH = "en_US-lessac-medium.onnx"

# ---------- Lazy-loaded models (load once, reuse) ----------
_vlm_processor = None
_vlm_model = None
_whisper_model = None
_piper_voice = None


def get_vlm():
    global _vlm_processor, _vlm_model
    if _vlm_model is None:
        print("[Loading vision model - one-time load, ~10-30s on CPU...]")
        # Single patch, no splitting - cuts vision encoder work substantially
        # vs. multi-patch settings. Trade-off: slightly worse on small text/detail.
        _vlm_processor = AutoProcessor.from_pretrained(
            VLM_MODEL_ID,
            size={"longest_edge": 512},
            max_image_size={"longest_edge": 512},
        )
        _vlm_model = AutoModelForVision2Seq.from_pretrained(
            VLM_MODEL_ID, torch_dtype=torch.float32
        ).to(DEVICE)
        _vlm_model.eval()
    return _vlm_processor, _vlm_model


def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        print("[Loading speech-to-text model...]")
        _whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device=DEVICE, compute_type="int8")
    return _whisper_model


def get_piper():
    global _piper_voice
    if _piper_voice is None:
        if not os.path.exists(PIPER_VOICE_PATH):
            raise FileNotFoundError(
                f"Piper voice not found at {PIPER_VOICE_PATH}. Run this once first:\n"
                f"  python -m piper.download_voices en_US-lessac-medium"
            )
        print("[Loading Piper voice...]")
        _piper_voice = PiperVoice.load(PIPER_VOICE_PATH)
    return _piper_voice


# ---------- Speak (fully offline, natural neural voice, streamed) ----------
def speak(text: str, _t0: float = None):
    print(f"[DRISHTI says]: {text}")
    voice = get_piper()

    # Piper can yield raw PCM chunks as it synthesizes, instead of forcing us
    # to wait for the full utterance, write it to a WAV file, then read that
    # file back before playback starts. Streaming straight to the output
    # device removes both the wait-for-completion and the disk round trip -
    # this is the "late" gap you were seeing after the inference-time print.
    try:
        samplerate = voice.config.sample_rate
        stream = sd.OutputStream(samplerate=samplerate, channels=1, dtype="int16")
        stream.start()
        start = time.time()
        first_chunk = True
        for audio_bytes in voice.synthesize_stream_raw(text):
            if first_chunk:
                now = time.time()
                print(f"[TTS time-to-first-audio: {now - start:.2f}s]")
                if _t0 is not None:
                    print(f"[END-TO-END keypress -> first audio: {now - _t0:.2f}s]")
                first_chunk = False
            chunk = np.frombuffer(audio_bytes, dtype=np.int16)
            stream.write(chunk)
        stream.stop()
        stream.close()
    except AttributeError:
        # Fallback for older piper-tts versions without synthesize_stream_raw -
        # behaves like before (whole-file synth, then play).
        wav_path = os.path.join(tempfile.gettempdir(), "drishti_speech.wav")
        with wave.open(wav_path, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)
        samplerate, data = read_wav(wav_path)
        sd.play(data, samplerate)
        sd.wait()


# ---------- Persistent webcam, drained continuously in the background ----------
# VideoCapture buffers a few frames internally at the driver level. If you
# only call read() once per action (as the old version did), that buffer
# quietly fills with stale frames between key presses - so the frame you get
# back is whatever was queued *before* the scene changed, not the current one.
# This background thread keeps reading in a tight loop and always overwrites
# a single "latest frame" slot, so the buffer never gets a chance to back up.
class _CameraStream:
    def __init__(self):
        print("[Opening webcam - one-time, may take a moment...]")
        t0 = time.time()
        self.cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not self.cam.isOpened():
            raise RuntimeError("Could not access webcam. Check camera permissions/index.")
        for _ in range(5):  # warm up the sensor
            self.cam.read()
        self._lock = threading.Lock()
        self._latest_frame = None
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        while self._latest_frame is None:  # wait for the first real frame
            time.sleep(0.01)
        print(f"[Webcam ready in {time.time() - t0:.2f}s]")

    def _reader_loop(self):
        while self._running:
            ok, frame = self.cam.read()
            if ok:
                with self._lock:
                    self._latest_frame = frame

    def get_latest_frame(self):
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cam.release()


_camera = None


def get_camera():
    global _camera
    if _camera is None:
        _camera = _CameraStream()
    return _camera


# ---------- Capture a frame from the webcam ----------
def capture_frame(save_path="frame.jpg"):
    t0 = time.time()
    cam = get_camera()
    frame = cam.get_latest_frame()  # instant - just returns whatever the background thread last wrote
    t1 = time.time()
    if frame is None:
        raise RuntimeError("No frame available yet.")
    cv2.imwrite(save_path, frame)
    t2 = time.time()
    print(f"[Timing] camera grab: {t1 - t0:.3f}s | jpg write: {t2 - t1:.2f}s")
    return save_path


# ---------- Local vision description ----------
def describe_scene(image_path: str, mode: str = "describe"):
    processor, model = get_vlm()

    t0 = time.time()
    image = Image.open(image_path).convert("RGB")

    if mode == "read":
        question = "Read any text visible in this image. If there is no text, say so."
        max_new_tokens = 40
    elif mode == "long":
        question = (
            "Describe this scene for a blind person in detail: what objects and people "
            "are present, their approximate positions (left, right, center, near, far), "
            "and anything that looks like a hazard or is worth paying attention to. "
            "Use a few full sentences."
        )
        max_new_tokens = 120  # more tokens = more detail, but the main cost driver below
    else:
        question = "Describe what is directly in front of the camera in one short sentence."
        max_new_tokens = 40

    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": question}],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)

    t1 = time.time()
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(DEVICE)
    t2 = time.time()

    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    t3 = time.time()

    text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
    # Strip the echoed prompt, keep only the model's answer
    if "Assistant:" in text:
        text = text.split("Assistant:")[-1].strip()
    t4 = time.time()

    print(
        f"[Timing] load+prompt: {t1 - t0:.2f}s | preprocess: {t2 - t1:.2f}s | "
        f"generate: {t3 - t2:.2f}s | decode: {t4 - t3:.2f}s | total: {t4 - t0:.2f}s"
    )
    return text


# ---------- Local speech-to-text ----------
def record_and_transcribe(seconds=4, samplerate=16000):
    print(f"[Listening for {seconds}s... speak your command now]")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()
    wav_path = os.path.join(tempfile.gettempdir(), "drishti_command.wav")
    write_wav(wav_path, samplerate, audio)

    model = get_whisper()
    start = time.time()
    segments, _ = model.transcribe(wav_path, language="en")
    text = " ".join(s.text for s in segments).strip().lower()
    elapsed = time.time() - start
    print(f"[STT inference time: {elapsed:.2f}s]  Heard: \"{text}\"")
    return text


# ---------- Action dispatch ----------
def handle_key(choice: str) -> bool:
    """Runs the action for a pressed key. Returns False to stop the main loop."""
    key_pressed_at = time.time()

    if choice == "q":
        speak("Shutting down.")
        if _camera is not None:
            _camera.release()
        return False

    elif choice == "d":
        img = capture_frame()
        speak(describe_scene(img, mode="describe"), _t0=key_pressed_at)

    elif choice == "l":
        img = capture_frame()
        speak(describe_scene(img, mode="long"), _t0=key_pressed_at)

    elif choice == "r":
        img = capture_frame()
        speak(describe_scene(img, mode="read"), _t0=key_pressed_at)

    elif choice == "e":
        # Drops out of instant-keypress mode just for this one line - get_key()
        # already restores normal terminal settings between polls (see the
        # `finally` block above), so a regular blocking input() here is safe
        # and doesn't fight with the keypress listener.
        name = input("Name for this person: ").strip()
        if not name:
            print("No name entered, cancelled.")
            return True
        speak(f"Look at the camera. Enrolling {name}.")
        img = capture_frame()
        t0 = time.time()
        ok = face_id.enroll_face(img, name)
        print(f"[Timing] face enrollment: {time.time() - t0:.2f}s")
        speak(f"{name} enrolled." if ok else "I couldn't find a clear face, try again.", _t0=key_pressed_at)

    elif choice == "w":
        img = capture_frame()
        t0 = time.time()
        result = face_id.recognize_faces(img)
        print(f"[Timing] face recognition: {time.time() - t0:.2f}s")
        speak(result, _t0=key_pressed_at)

    elif choice == "v":
        command = record_and_transcribe()
        if "read" in command or "text" in command:
            img = capture_frame()
            speak(describe_scene(img, mode="read"), _t0=key_pressed_at)
        elif "who" in command or "person" in command or "recognize" in command:
            img = capture_frame()
            speak(face_id.recognize_faces(img), _t0=key_pressed_at)
        elif "detail" in command or "long" in command:
            img = capture_frame()
            speak(describe_scene(img, mode="long"), _t0=key_pressed_at)
        elif "describe" in command or "around" in command or "surrounding" in command:
            img = capture_frame()
            speak(describe_scene(img, mode="describe"), _t0=key_pressed_at)
        else:
            speak("Sorry, I didn't understand that command.")

    return True


# ---------- Main loop ----------
def main():
    print("Loading models (first run downloads weights - needs internet once)...")
    get_vlm()
    get_whisper()
    get_piper()
    get_camera()  # open the webcam once now, not on the first keypress
    speak("Drishti local prototype ready.")
    print("\nAlways-on key listener active - just press a key, no Enter needed.")
    print("Commands: [d] short describe  [l] long describe  [r] read text")
    print("          [e] enroll a face   [w] who is this    [v] voice command  [q] quit\n")

    running = True
    while running:
        key = get_key(timeout=0.1)  # polls every 100ms, keeps the loop responsive
        if key is None:
            continue

        if key in ("d", "r", "l", "e", "w", "v", "q"):
            running = handle_key(key)
        elif key.strip():  # ignore blank/whitespace noise from the terminal
            print(f"Unknown key '{key}'. Use d, r, l, e, w, v, or q.")


if __name__ == "__main__":
    main()