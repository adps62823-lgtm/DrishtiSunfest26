"""
DRISHTI v2 - FULLY LOCAL prototype (no cloud APIs, no internet after setup)
============================================================================
Everything runs on your machine:

  Webcam frame --> SmolVLM-256M (local)   --> spoken description
  Microphone   --> faster-whisper (local) --> voice command routing
  Text output  --> Piper TTS (local)      --> natural-sounding speech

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
    python drishti_local.py
"""

import os
import time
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
from scipy.io.wavfile import write as write_wav, read as read_wav
import face_id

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


# ---------- Speak (fully offline, natural neural voice) ----------
def speak(text: str):
    print(f"[DRISHTI says]: {text}")
    voice = get_piper()
    wav_path = os.path.join(tempfile.gettempdir(), "drishti_speech.wav")
    with wave.open(wav_path, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)

    samplerate, data = read_wav(wav_path)
    sd.play(data, samplerate)
    sd.wait()


# ---------- Capture a frame from the webcam ----------
def capture_frame(save_path="frame.jpg"):
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("Could not access webcam. Check camera permissions/index.")
    for _ in range(5):  # warm up the sensor
        cam.read()
    ok, frame = cam.read()
    cam.release()
    if not ok:
        raise RuntimeError("Failed to capture frame.")
    cv2.imwrite(save_path, frame)
    return save_path


# ---------- Local vision description ----------
def describe_scene(image_path: str, mode: str = "describe"):
    processor, model = get_vlm()
    image = Image.open(image_path).convert("RGB")

    if mode == "read":
        question = "Read any text visible in this image. If there is no text, say so."
        max_tokens = 60
    elif mode == "describe_long":
        question = (
            "Describe what is directly in front of the camera in 2-3 short "
            "spoken sentences. Mention people, objects, and anything relevant "
            "to moving safely."
        )
        max_tokens = 90
    else:  # "describe" - fast, short version
        question = "Describe what is directly in front of the camera in one short sentence."
        max_tokens = 40

    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": question}],
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[image], return_tensors="pt").to(DEVICE)

    start = time.time()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    elapsed = time.time() - start

    text = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
    # Strip the echoed prompt, keep only the model's answer
    if "Assistant:" in text:
        text = text.split("Assistant:")[-1].strip()
    print(f"[Vision inference time: {elapsed:.2f}s]")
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


# ---------- Main loop ----------
def main():
    print("Loading models (first run downloads weights - needs internet once)...")
    get_vlm()
    get_whisper()
    get_piper()
    speak("Drishti local prototype ready.")
    print("\nCommands: [d] describe scene (fast)  [l] describe scene (detailed)  [r] read text")
    print("          [e] enroll a face             [w] who is this               [v] voice command")
    print("          [q] quit\n")

    while True:
        choice = input("> ").strip().lower()

        if choice == "q":
            speak("Shutting down.")
            break

        elif choice == "d":
            img = capture_frame()
            speak(describe_scene(img, mode="describe"))

        elif choice == "l":
            img = capture_frame()
            speak(describe_scene(img, mode="describe_long"))

        elif choice == "r":
            img = capture_frame()
            speak(describe_scene(img, mode="read"))

        elif choice == "e":
            name = input("Name for this person: ").strip()
            if not name:
                print("No name entered, cancelled.")
                continue
            speak(f"Look at the camera. Enrolling {name}.")
            img = capture_frame()
            ok = face_id.enroll_face(img, name)
            speak(f"{name} enrolled." if ok else "I couldn't find a clear face, try again.")

        elif choice == "w":
            img = capture_frame()
            speak(face_id.recognize_faces(img))

        elif choice == "v":
            command = record_and_transcribe()
            if "read" in command or "text" in command:
                img = capture_frame()
                speak(describe_scene(img, mode="read"))
            elif "who" in command or "person" in command or "recognize" in command:
                img = capture_frame()
                speak(face_id.recognize_faces(img))
            elif "detail" in command or "long" in command:
                img = capture_frame()
                speak(describe_scene(img, mode="describe_long"))
            elif "describe" in command or "around" in command or "surrounding" in command:
                img = capture_frame()
                speak(describe_scene(img, mode="describe"))
            else:
                speak("Sorry, I didn't understand that command.")

        else:
            print("Unknown input. Use d, r, v, or q.")


if __name__ == "__main__":
    main()