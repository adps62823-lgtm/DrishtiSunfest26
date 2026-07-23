# --- FAST BOOT GREETING ---
# Plays audio immediately before heavy libraries (OpenCV, sounddevice, Gemini) finish loading.
import os as _os
import subprocess as _subprocess

_GREETING_AUDIO = "greeting.wav"
if _os.path.exists(_GREETING_AUDIO):
    _subprocess.Popen(["aplay", "-q", _GREETING_AUDIO])
else:
    print(f"[No {_GREETING_AUDIO} found - run generate_greeting.py once to create it]")

# --- HEAVY IMPORTS ---
import asyncio
import os
import queue
import shutil
import threading
import time

import cv2
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from scipy.io.wavfile import read as read_wav

# --- CONFIGURATION ---
load_dotenv()  # Reads GEMINI_API_KEY from a .env file in this folder

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

VOICE = "en-US-GuyNeural"
LOADING_SOUND_PATH = "loading.wav"  # Optional - set to None to disable
TEMP_AUDIO = "speech.mp3"           # Used by fallback non-streaming path

# Camera settings (Optimized for Raspberry Pi 3B CPU headroom)
CAMERA_INDEX = 0
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240

# Microphone device index - run check_audio.py if system default doesn't pick up
MIC_DEVICE_INDEX = 1

# Streaming TTS audio settings
TTS_SAMPLE_RATE = 24000
TTS_CHANNELS = 1
FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None
FFPLAY_AVAILABLE = shutil.which("ffplay") is not None

# --- INSTRUCTIONS & PROMPTS ---
SYSTEM_INSTRUCTION = (
    "You are a supportive, natural, and witty friend for a visually impaired person. "
    "Use the camera image as your eyes. Answer questions like a companion would. "
    "Be concise but friendly, and maybe on user's demand, a bit humorous."
)

HELP_TEXT = (
    "Here's how to use me. Say 'get up' to wake me. Once I'm awake, just ask "
    "me anything about what's around you, like 'what's in front of me' or "
    "'read this text', and I'll describe it using the camera. Say 'sleep' "
    "any time to pause me, and 'get up' again to wake me back up. Say "
    "'shutdown' to turn me off completely. You can say 'help' any time to "
    "hear these instructions again."
)

# --- GLOBAL STATES ---
is_active = False
is_processing = False
is_running = True
current_frame = None  # Latest camera frame, kept fresh by camera_thread

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY not set. Create a .env file in this folder with:\n"
        "  GEMINI_API_KEY=your_key_here\n"
        "Get a free key at https://aistudio.google.com/app/apikey"
    )

client = genai.Client(api_key=GEMINI_API_KEY)
recognizer = sr.Recognizer()

_mic_calibrated = False


def calibrate_mic():
    global _mic_calibrated
    try:
        with sr.Microphone(device_index=MIC_DEVICE_INDEX) as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
        _mic_calibrated = True
    except Exception as e:
        print(f"Mic calibration error: {e}")
        print("Run check_audio.py in this folder to list available microphones "
              "and set MIC_DEVICE_INDEX accordingly.")


if not FFMPEG_AVAILABLE:
    print("WARNING: ffmpeg not found on PATH. Install it with:")
    print("  sudo apt install -y ffmpeg")
    print("TTS will not work correctly without it.")


# --- THREAD 1: CAMERA STREAM ---
def camera_thread():
    global current_frame, is_running
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera at index {CAMERA_INDEX}. "
              f"Check it's connected and try `ls /dev/video*` over SSH.")
        is_running = False
        return

    while is_running:
        ret, frame = cap.read()
        if ret:
            current_frame = frame
        else:
            print("Camera read error - stopping camera thread.")
            break
    cap.release()


# --- THREAD 2: LOADING SOUND ---
def loading_sound_thread():
    global is_processing, is_running
    if not LOADING_SOUND_PATH or not os.path.exists(LOADING_SOUND_PATH):
        return  # Optional feature

    try:
        samplerate, data = read_wav(LOADING_SOUND_PATH)
    except Exception as e:
        print(f"Could not load loading sound ({LOADING_SOUND_PATH}): {e}")
        return

    if data.ndim > 1:
        data = data[:, 0]  # Use first channel if stereo

    try:
        stream = sd.OutputStream(samplerate=samplerate, channels=1, dtype=data.dtype)
        stream.start()
    except Exception as e:
        print(f"Could not open audio output for loading sound: {e}")
        return

    try:
        while is_running:
            if is_processing:
                stream.write(data)
            else:
                time.sleep(0.05)
    finally:
        stream.stop()
        stream.close()


# --- STREAMING TTS PLAYBACK ---
def _playback_worker(pcm_queue: queue.Queue):
    stream = sd.RawOutputStream(
        samplerate=TTS_SAMPLE_RATE, channels=TTS_CHANNELS, dtype="int16"
    )
    stream.start()
    try:
        while True:
            chunk = pcm_queue.get()
            if chunk is None:  # Sentinel to signal end of utterance
                break
            stream.write(chunk)
    finally:
        stream.stop()
        stream.close()


async def _speak_streaming(text: str):
    import edge_tts

    pcm_queue: queue.Queue = queue.Queue()
    playback_thread = threading.Thread(target=_playback_worker, args=(pcm_queue,), daemon=True)
    playback_thread.start()

    ffmpeg_proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-loglevel", "quiet",
        "-probesize", "32k",
        "-analyzeduration", "0",
        "-i", "pipe:0",
        "-f", "s16le",
        "-acodec", "pcm_s16le",
        "-ar", str(TTS_SAMPLE_RATE),
        "-ac", str(TTS_CHANNELS),
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    communicate = edge_tts.Communicate(text, VOICE)

    async def feed_ffmpeg():
        try:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    ffmpeg_proc.stdin.write(chunk["data"])
                    await ffmpeg_proc.stdin.drain()
        finally:
            if ffmpeg_proc.stdin and not ffmpeg_proc.stdin.is_closing():
                ffmpeg_proc.stdin.close()

    async def drain_ffmpeg_to_queue():
        while True:
            pcm_chunk = await ffmpeg_proc.stdout.read(4096)
            if not pcm_chunk:
                break
            pcm_queue.put(pcm_chunk)

    await asyncio.gather(feed_ffmpeg(), drain_ffmpeg_to_queue())
    await ffmpeg_proc.wait()

    pcm_queue.put(None)
    await asyncio.to_thread(playback_thread.join)


async def _speak_fallback(text: str):
    import edge_tts

    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(TEMP_AUDIO)

        if FFPLAY_AVAILABLE:
            proc = await asyncio.create_subprocess_exec(
                "ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", TEMP_AUDIO
            )
            await proc.wait()
        else:
            print(f"[No audio player available - saved speech to {TEMP_AUDIO}]")
    except Exception as e:
        print(f"Fallback TTS Error: {e}")


async def speak(text):
    global is_processing
    is_processing = False
    if not text:
        return
    print(f"Friend: {text}")

    if FFMPEG_AVAILABLE:
        try:
            await _speak_streaming(text)
            return
        except Exception as e:
            print(f"Streaming TTS Error: {e} - falling back to non-streaming playback.")

    await _speak_fallback(text)


def listen_stt():
    if not _mic_calibrated:
        calibrate_mic()
    try:
        with sr.Microphone(device_index=MIC_DEVICE_INDEX) as source:
            print("[Listening...]")
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
        print("[Processing speech...]")
        return recognizer.recognize_google(audio).lower()
    except sr.WaitTimeoutError:
        print("[No speech detected]")
        return ""
    except sr.UnknownValueError:
        print("[Speech unrecognized]")
        return ""
    except sr.RequestError as e:
        print(f"[Speech service request error: {e}]")
        return ""
    except Exception as e:
        print(f"[Unexpected STT error: {e}]")
        return ""


# --- MAIN BRAIN LOOP ---
async def brain_loop():
    global is_active, is_processing, is_running, current_frame

    while is_running:
        if is_processing:
            await asyncio.sleep(0.05)
            continue

        command = await asyncio.to_thread(listen_stt)

        if command:
            print(f"You: {command}")

            if "shutdown" in command:
                await speak("Shutting down. Goodbye!")
                is_running = False
                break
            elif "get up" in command and not is_active:
                is_active = True
                await speak("I'm awake! I'm ready to help you see.")
            elif "sleep" in command and is_active:
                await speak("Alright, talk to you later.")
                is_active = False
            elif "help" in command or "instructions" in command:
                await speak(HELP_TEXT)
            elif is_active:
                if current_frame is None:
                    await speak("I can't see anything right now - camera isn't ready.")
                    continue

                is_processing = True
                snap_frame = current_frame.copy()
                img_rgb = cv2.cvtColor(snap_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)

                try:
                    response = await asyncio.to_thread(
                        client.models.generate_content,
                        model=GEMINI_MODEL,
                        contents=[command, pil_img],
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION
                        ),
                    )
                    await speak(response.text)
                except Exception as e:
                    is_processing = False
                    print(f"Gemini Error: {e}")
                    await speak("Sorry, I had trouble understanding that.")


# --- MAIN RUNTIME ---
async def main():
    global current_frame, is_running

    threading.Thread(target=camera_thread, daemon=True).start()
    threading.Thread(target=loading_sound_thread, daemon=True).start()

    print("Waiting for camera...")
    wait_start = time.time()
    while current_frame is None and is_running:
        if time.time() - wait_start > 10:
            print("Camera didn't start within 10s - check connection.")
            return
        await asyncio.sleep(0.1)

    if not is_running:
        return

    # Spoken greeting and tutorial on boot
    await speak("I'm fully ready now. " + HELP_TEXT)

    try:
        await brain_loop()
    except KeyboardInterrupt:
        print("\nInterrupted - shutting down.")

    is_running = False
    if os.path.exists(TEMP_AUDIO):
        try:
            os.remove(TEMP_AUDIO)
        except Exception:
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
