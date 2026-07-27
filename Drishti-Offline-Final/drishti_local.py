"""
DRISHTI v2 - FULLY LOCAL prototype (no cloud APIs, no internet after setup)
============================================================================
Everything runs on your machine:

  Webcam frame --> SmolVLM-256M (local)  --> spoken description
  Microphone   --> Vosk (local, grammar-constrained) --> intent recognition,
                                                          routes directly to
                                                          the matching task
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
    Download vosk-model-small-en-us-0.15 from https://alphacephei.com/vosk/models,
    unzip it, and place the unzipped folder in this project directory.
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
import contextlib
import tempfile
import wave
import cv2
import torch

torch.set_num_threads(max(1, os.cpu_count() - 1))  # leave 1 core free for the
                                                     # camera reader thread - using
                                                     # every core here can starve it
                                                     # during inference, causing it to
                                                     # serve a stale cached frame
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
from vosk import Model as VoskModel, KaldiRecognizer
from piper import PiperVoice
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import read as read_wav
import face_id
import json as _json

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
DEVICE = "cpu"                                          # assume no GPU, matches Pi 5

# Vosk: fully open-source (Apache 2.0), no account needed. Download the small
# English model (~40MB) from https://alphacephei.com/vosk/models, unzip it,
# and point this at the unzipped folder name.
VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"

# Fixed command phrases, grouped by the intent they trigger. Vosk is
# constrained (via a JSON grammar) to only recognize these phrases - this is
# what gives it Rhino-like reliability without needing an account/AccessKey.
# Add more phrasings per intent any time; no retraining needed, Vosk just
# matches against whichever phrase in the list is closest to what it heard.
VOICE_COMMANDS = {
    "describeScene": [
        "describe the scene",
        "what is in front of me",
        "what do you see",
        "describe my surroundings",
    ],
    "describeSceneLong": [
        "give me a detailed description",
        "describe the scene in detail",
        "tell me more about my surroundings",
        "long description",
    ],
    "readText": [
        "read this text",
        "read the text",
        "what does this say",
        "read this for me",
    ],
    "whoIsThis": [
        "who is this",
        "who is that person",
        "who is in front of me",
        "recognize this person",
    ],
    "stop": [
        "stop",
        "shut down",
        "quit",
    ],
}

# Piper voice: run this once before first use (downloads ~60MB to this folder):
#   python -m piper.download_voices en_US-lessac-medium
PIPER_VOICE_PATH = "en_US-lessac-medium.onnx"

# ---------- Lazy-loaded models (load once, reuse) ----------
_vlm_processor = None
_vlm_model = None
_vosk_model = None
_vosk_grammar_json = None
_phrase_to_intent = None
_piper_voice = None


def get_vlm():
    global _vlm_processor, _vlm_model
    if _vlm_model is None:
        print("[Loading vision model - one-time load, ~10-30s on CPU...]")
        # Try the local cache first (no network call at all - this is what
        # fixes "needs internet on startup" once the model is downloaded).
        # Only reach for the network if it turns out nothing is cached yet,
        # i.e. this is genuinely the first run.
        try:
            _vlm_processor = AutoProcessor.from_pretrained(
                VLM_MODEL_ID,
                size={"longest_edge": 512},
                max_image_size={"longest_edge": 512},
                local_files_only=True,
            )
            _vlm_model = AutoModelForVision2Seq.from_pretrained(
                VLM_MODEL_ID, torch_dtype=torch.float32, local_files_only=True
            ).to(DEVICE)
        except OSError:
            print("[Model not cached yet - downloading now, needs internet this one time...]")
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


def _build_vosk_grammar():
    """Flattens VOICE_COMMANDS into the JSON grammar list Vosk expects, plus a
    reverse lookup from exact phrase -> intent name for dispatch after
    recognition."""
    global _phrase_to_intent
    phrases = []
    _phrase_to_intent = {}
    for intent, phrase_list in VOICE_COMMANDS.items():
        for phrase in phrase_list:
            phrases.append(phrase)
            _phrase_to_intent[phrase] = intent
    phrases.append("[unk]")  # lets Vosk reject audio that matches nothing well
    return _json.dumps(phrases)


def get_vosk():
    global _vosk_model, _vosk_grammar_json
    if _vosk_model is None:
        if not os.path.exists(VOSK_MODEL_PATH):
            raise FileNotFoundError(
                f"Vosk model folder not found at '{VOSK_MODEL_PATH}'.\n"
                f"Download vosk-model-small-en-us-0.15 (~40MB) from "
                f"https://alphacephei.com/vosk/models, unzip it, and place "
                f"the unzipped folder in this project directory."
            )
        print("[Loading Vosk speech recognition model...]")
        _vosk_model = VoskModel(VOSK_MODEL_PATH)
        _vosk_grammar_json = _build_vosk_grammar()
    return _vosk_model, _vosk_grammar_json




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
        self._latest_frame_time = None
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
                    self._latest_frame_time = time.time()

    def get_latest_frame(self):
        """Returns (frame, age_seconds). age_seconds tells you how long ago
        the background thread actually captured this frame - if it's more
        than a fraction of a second, the reader thread got starved (e.g. by
        heavy CPU use elsewhere) and this frame may not reflect the current
        scene."""
        with self._lock:
            if self._latest_frame is None:
                return None, None
            age = time.time() - self._latest_frame_time
            return self._latest_frame.copy(), age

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


# Set to False once you've confirmed captures are correct, to skip the extra
# disk write. While debugging "wrong description" issues, keep this True -
# it saves a permanent copy of exactly what was captured, so you can open it
# and visually confirm what the model actually saw.
DEBUG_SAVE_LAST_FRAME = True
DEBUG_FRAME_PATH = "debug_last_frame.jpg"


# ---------- Capture a frame from the webcam (auto-cleaned temp file) ----------
@contextlib.contextmanager
def captured_frame():
    """Grabs the latest frame, writes it to a uniquely-named temp file (same
    approach speak() uses for Piper's temp audio), yields the path, and
    deletes the file afterward no matter what happens in between - success,
    a VLM error, whatever. No more reusing/overwriting a single frame.jpg on
    disk, so there's no risk of one capture reading a half-written file left
    over from a previous one."""
    t0 = time.time()
    cam = get_camera()
    frame, age = cam.get_latest_frame()  # instant - just returns whatever the background thread last wrote
    t1 = time.time()
    if frame is None:
        raise RuntimeError("No frame available yet.")
    if age is not None and age > 0.5:
        print(f"[WARNING] Captured frame is {age:.2f}s old - camera reader thread may be "
              f"starved (e.g. by heavy CPU use during the previous action). This frame "
              f"may not reflect the current scene.")

    if DEBUG_SAVE_LAST_FRAME:
        # Permanent, always-overwritten copy - NOT cleaned up - so you can
        # open debug_last_frame.jpg after any action and see exactly what
        # was captured, to check it matches your actual room/scene.
        cv2.imwrite(DEBUG_FRAME_PATH, frame)

    fd, path = tempfile.mkstemp(suffix=".jpg", prefix="drishti_frame_")
    os.close(fd)
    cv2.imwrite(path, frame)
    t2 = time.time()
    print(f"[Timing] camera grab: {t1 - t0:.3f}s | jpg write: {t2 - t1:.2f}s")
    if DEBUG_SAVE_LAST_FRAME:
        print(f"[Debug] last frame saved to {DEBUG_FRAME_PATH} - open it to check what was captured")

    try:
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass  # already gone or never fully created - safe to ignore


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


# ---------- Local speech-to-intent (Vosk, grammar-constrained) ----------
def listen_for_intent(seconds=4, samplerate=16000):
    """Records a short clip, constrains Vosk to only match VOICE_COMMANDS
    phrases, and returns the matched intent name (or None if nothing in the
    grammar matched closely enough)."""
    model, grammar_json = get_vosk()
    recognizer = KaldiRecognizer(model, samplerate, grammar_json)

    print(f"[Listening for {seconds}s... speak your command now]")
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="int16")
    sd.wait()

    start = time.time()
    # Vosk wants raw PCM bytes fed in chunks; feed the whole clip at once.
    recognizer.AcceptWaveform(audio.tobytes())
    result = _json.loads(recognizer.FinalResult())
    heard_text = result.get("text", "").strip()
    elapsed = time.time() - start

    intent = _phrase_to_intent.get(heard_text)
    print(f"[Vosk intent time: {elapsed:.2f}s]  Heard: \"{heard_text}\"  Intent: {intent}")
    return intent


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
        with captured_frame() as img:
            speak(describe_scene(img, mode="describe"), _t0=key_pressed_at)

    elif choice == "l":
        with captured_frame() as img:
            speak(describe_scene(img, mode="long"), _t0=key_pressed_at)

    elif choice == "r":
        with captured_frame() as img:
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
        with captured_frame() as img:
            t0 = time.time()
            ok = face_id.enroll_face(img, name)
            print(f"[Timing] face enrollment: {time.time() - t0:.2f}s")
        speak(f"{name} enrolled." if ok else "I couldn't find a clear face, try again.", _t0=key_pressed_at)

    elif choice == "w":
        with captured_frame() as img:
            t0 = time.time()
            result = face_id.recognize_faces(img)
            print(f"[Timing] face recognition: {time.time() - t0:.2f}s")
        speak(result, _t0=key_pressed_at)

    elif choice == "v":
        intent = listen_for_intent()
        if intent == "readText":
            with captured_frame() as img:
                speak(describe_scene(img, mode="read"), _t0=key_pressed_at)
        elif intent == "whoIsThis":
            with captured_frame() as img:
                speak(face_id.recognize_faces(img), _t0=key_pressed_at)
        elif intent == "describeSceneLong":
            with captured_frame() as img:
                speak(describe_scene(img, mode="long"), _t0=key_pressed_at)
        elif intent == "describeScene":
            with captured_frame() as img:
                speak(describe_scene(img, mode="describe"), _t0=key_pressed_at)
        elif intent == "stop":
            speak("Shutting down.")
            if _camera is not None:
                _camera.release()
            return False
        else:
            speak("Sorry, I didn't understand that command.")

    return True


# ---------- Main loop ----------
def main():
    print("Loading models (first run downloads weights - needs internet once)...")
    get_vlm()
    get_vosk()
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