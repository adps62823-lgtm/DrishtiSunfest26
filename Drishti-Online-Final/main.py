import asyncio
import cv2
import google.generativeai as genai
import edge_tts
import pygame
import os
import queue
import shutil
import speech_recognition as sr
import sounddevice as sd
import threading
import time
from PIL import Image

# --- CONFIGURATION ---
GEMINI_API_KEY = "........"  # <-- INSERT YOUR GEMINI API KEY HERE
VOICE = "en-US-GuyNeural"
LOADING_SOUND_PATH = "loading.wav"  # optional, can be None
TEMP_AUDIO = "speech.mp3"   # only used by the fallback (non-streaming) path

# Streaming TTS audio settings
TTS_SAMPLE_RATE = 24000   # ffmpeg resamples to this regardless of source rate
TTS_CHANNELS = 1
FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None

# --- GLOBAL STATES ---
is_active = False
is_processing = False
is_running = True
current_frame = None    # Will hold the latest camera frame

# --- INITIALIZE ---
genai.configure(api_key=GEMINI_API_KEY)
MODEL_ID = 'models/gemini-flash-latest'

SYSTEM_INSTRUCTION = (
    "You are a supportive, natural, and witty friend for a visually impaired person. "
    "Use the camera image as your eyes. Answer questions like a companion would. "
    "Be concise but friendly, and maybe on user's demand, a bit humorous."
)

model = genai.GenerativeModel(model_name=MODEL_ID, system_instruction=SYSTEM_INSTRUCTION)

pygame.mixer.init()
recognizer = sr.Recognizer()

_mic_calibrated = False


def calibrate_mic():
    global _mic_calibrated
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
        _mic_calibrated = True
    except Exception as e:
        print(f"Mic calibration error: {e}")


if not FFMPEG_AVAILABLE:
    print("WARNING: ffmpeg not found on PATH. Falling back to non-streaming TTS "
          "(slower, waits for the full clip to render before playing).")


# --- THREAD 1: CAMERA STREAM (Prevents Lag) ---
def camera_thread():
    global current_frame, is_running
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while is_running:
        ret, frame = cap.read()
        if ret:
            current_frame = frame
        else:
            print("Camera Error")
            break
    cap.release()


# --- THREAD 2: LOADING SOUND ---
def loading_sound_thread():
    global is_processing, is_running
    pygame.mixer.set_num_channels(5)
    loading_channel = pygame.mixer.Channel(1)
    try:
        sound = pygame.mixer.Sound(LOADING_SOUND_PATH)
    except Exception:
        return

    while is_running:
        if is_processing:
            if not loading_channel.get_busy():
                loading_channel.play(sound)
        else:
            loading_channel.stop()
        time.sleep(0.1)


# --- STREAMING TTS PLAYBACK ---
# A dedicated thread owns the actual sounddevice output stream. The async
# side just pushes raw PCM byte chunks into a thread-safe queue as they
# arrive from ffmpeg, so a slow/blocking audio write never stalls the
# event loop (and therefore never stalls the camera display loop).
def _playback_worker(pcm_queue: "queue.Queue"):
    stream = sd.RawOutputStream(
        samplerate=TTS_SAMPLE_RATE, channels=TTS_CHANNELS, dtype='int16'
    )
    stream.start()
    try:
        while True:
            chunk = pcm_queue.get()
            if chunk is None:  # sentinel = end of this utterance
                break
            stream.write(chunk)
    finally:
        stream.stop()
        stream.close()


async def _speak_streaming(text: str):
    """Streams edge-tts audio through ffmpeg (mp3 -> PCM) straight to the
    speakers, so playback starts as soon as the first chunk is decoded
    instead of waiting for the whole utterance to render to disk."""
    pcm_queue: "queue.Queue" = queue.Queue()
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

    pcm_queue.put(None)  # signal playback thread to stop
    await asyncio.to_thread(playback_thread.join)


async def _speak_fallback(text: str):
    """Old behaviour: render the full clip to disk, then play it. Used only
    if ffmpeg is missing or the streaming path throws."""
    try:
        communicate = edge_tts.Communicate(text, VOICE)
        await communicate.save(TEMP_AUDIO)
        pygame.mixer.music.load(TEMP_AUDIO)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            await asyncio.sleep(0.1)
        pygame.mixer.music.unload()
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
            print(f"Streaming TTS Error: {e} — falling back to non-streaming playback.")

    await _speak_fallback(text)


def listen_stt():
    """Blocking STT call - always run this via asyncio.to_thread."""
    if not _mic_calibrated:
        calibrate_mic()
    with sr.Microphone() as source:
        try:
            audio = recognizer.listen(source, timeout=1, phrase_time_limit=4)
            return recognizer.recognize_google(audio).lower()
        except Exception:
            return ""


# --- TASK 1: DISPLAY LOOP (runs independently, no blocking calls here) ---
async def display_loop():
    global is_running, current_frame
    while is_running:
        if current_frame is not None:
            display_frame = cv2.flip(current_frame, 1)
            cv2.imshow("Drishti Vision", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            is_running = False
            break

        await asyncio.sleep(0.001)


# --- TASK 2: BRAIN LOOP (STT + Gemini, all slow/blocking work lives here) ---
async def brain_loop():
    global is_active, is_processing, is_running, current_frame

    while is_running:
        if pygame.mixer.music.get_busy() or is_processing:
            await asyncio.sleep(0.05)
            continue

        command = await asyncio.to_thread(listen_stt)

        if command:
            print(f"You: {command}")
            if "get up" in command and not is_active:
                is_active = True
                await speak("I'm awake! I'm ready to help you see.")
            elif "sleep" in command and is_active:
                await speak("Alright, talk to you later.")
                is_active = False
            elif is_active:
                is_processing = True
                snap_frame = current_frame.copy()
                img_rgb = cv2.cvtColor(snap_frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)

                try:
                    response = await asyncio.to_thread(
                        model.generate_content, [command, pil_img]
                    )
                    await speak(response.text)
                except Exception as e:
                    is_processing = False
                    print(f"Gemini Error: {e}")


# --- MAIN RUNTIME ---
async def main():
    global current_frame, is_running

    threading.Thread(target=camera_thread, daemon=True).start()
    threading.Thread(target=loading_sound_thread, daemon=True).start()

    while current_frame is None:
        await asyncio.sleep(0.1)

    await speak("Vision system initialized. I'm resting. Say 'get up' to start.")

    await asyncio.gather(display_loop(), brain_loop())

    await speak("Goodbye friend!")
    cv2.destroyAllWindows()
    if os.path.exists(TEMP_AUDIO):
        try:
            os.remove(TEMP_AUDIO)
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(main())