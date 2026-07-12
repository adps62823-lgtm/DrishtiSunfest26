# DRISHTI v2 — Fully Local Prototype (No Cloud, No API Keys)

Everything runs on your machine. No internet needed after the one-time
model download. No API keys, no accounts, no rate limits.

## What's running where

| Task | Model | Size | Cost |
|---|---|---|---|
| Scene description / read text | SmolVLM-256M-Instruct | ~500MB | Free, open-source (Apache 2.0) |
| Speech recognition (fixed commands) | Vosk `small-en-us-0.15` | ~40MB | Free, open-source (Apache 2.0) |
| Text-to-speech | Piper (`en_US-lessac-medium` voice) | ~60MB | Free, open-source (GPL-3.0) |
| Face recognition | OpenCV YuNet + SFace | ~37MB | Free, open-source (Apache 2.0) |

Total download: roughly 1-1.5GB the first time (mostly PyTorch itself, not
the models). After that, zero internet dependency.

One licensing note worth knowing for a competition submission: Piper's
maintained fork (`piper1-gpl`) is GPL-3.0, not the old MIT license. This
matters if you ever distribute the DRISHTI *software* commercially — GPL
requires derivative works you distribute to also be open-sourced under
GPL. It does not affect using it privately for your project or demoing it
at the competition; only matters if/when you ship binaries to customers.
Worth a one-line mention in your deck if a judge asks about licensing.

## Setup

```
pip install -r requirements_local.txt
python -m piper.download_voices en_US-lessac-medium
```

Then download the Vosk model manually (not on pip, ~40MB):
1. Go to https://alphacephei.com/vosk/models
2. Download `vosk-model-small-en-us-0.15.zip`
3. Unzip it and place the resulting `vosk-model-small-en-us-0.15` folder
   directly in this project directory (same folder as `drishti_local.py`)

```
python drishti_local.py
```

The voice/model downloads are one-time steps — after that everything is
cached locally and the whole pipeline runs with no internet at all. First
run of the vision model will also take a minute or two longer while it
downloads and caches to `~/.cache/huggingface`.

**No GPU required, none used.** Every model here (SmolVLM, Vosk,
Piper) runs on CPU by design — `DEVICE = "cpu"` is set explicitly in the
script, and `requirements_local.txt` points pip at the CPU-only PyTorch
build so you don't accidentally download ~2GB of unused CUDA libraries. If
`pip install` still pulls a huge torch wheel, double check you're not on a
proxy/mirror that ignores the `--extra-index-url` line — you can also
install the CPU wheel directly first with
`pip install torch --index-url https://download.pytorch.org/whl/cpu`
before running the rest of `requirements_local.txt`.

### Troubleshooting: `resolution_max_side cannot be larger than max_image_size`

This is a version-mismatch bug: the preprocessor config on the model's
Hugging Face page has been updated since `transformers==4.46.0` was
released, and the older code misreads the newer defaults. Fixed two ways
here: `requirements_local.txt` now pins a newer `transformers==4.49.0`,
and the script explicitly sets consistent `size`/`max_image_size` values
when loading the processor so it can't happen again regardless of what
the hub config says later. If you installed before this fix, just
`pip install -U transformers==4.49.0` and re-run.

### Troubleshooting: `operator torchvision::nms does not exist`

This means `torch` and `torchvision` are mismatched versions (not a
hardware or GPU issue). Fix by reinstalling both pinned to matching
versions:

```
pip uninstall torch torchvision -y
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

`requirements_local.txt` now pins both together so a fresh install won't
hit this, but if you installed before this fix, run the two commands
above once.

## Voice commands (Vosk, grammar-constrained) — no account needed

Voice input uses Vosk, constrained to a fixed list of command phrases
instead of general free-text transcription. This is the same idea as
Rhino's speech-to-intent, but fully open-source (Apache 2.0) with no
AccessKey, no console, and no student/commercial licensing restrictions —
just download the model file and go.

**How it works:** rather than transcribing anything you say and then
guessing at keywords in the result (fragile, especially paired with a
small VLM that can't clean up messy input), Vosk is told up front the
exact list of phrases it's allowed to match against (a "grammar"). It
picks whichever phrase in that list is closest to what it heard, so
recognition is far more reliable for a small fixed command set — the
trade-off is you can't say arbitrary open-ended things, only the trained
phrases.

**The phrase list lives directly in code** — `VOICE_COMMANDS` near the top
of `drishti_local.py`:

```python
VOICE_COMMANDS = {
    "describeScene": ["describe the scene", "what is in front of me", ...],
    "describeSceneLong": ["give me a detailed description", ...],
    "readText": ["read this text", "read the text", ...],
    "whoIsThis": ["who is this", "who is that person", ...],
    "stop": ["stop", "shut down", "quit"],
}
```

Add or edit phrases per intent any time — no retraining, no external
console, no re-download. Just add a string to the right list and re-run.

After setup, press `v`, wait for "Listening for a command...", and say one
of the trained phrases within 4 seconds — Vosk matches it and routes
straight to the task, printing what it heard and which intent it matched
for debugging.



This is the actual local-compute test, so be ready for:

- **Scene descriptions will be shorter and plainer** than the cloud Groq
  version. SmolVLM-256M is the smallest publicly available vision-language
  model that exists — that's the whole point (it's designed to run on
  constrained devices, including a Pi), but it trades away nuance for size.
- **Expect several seconds per description on CPU** — this is the real,
  measured number your final architecture decision should be based on, not
  a guess. The script prints `[Timing] ... total: ...` for every call —
  that's your actual latency budget on hardware this weak.
- If it's too slow or the descriptions are too basic to be useful, change
  `VLM_MODEL_ID` to `"HuggingFaceTB/SmolVLM-500M-Instruct"` (still small,
  noticeably better quality, roughly 2x slower) and compare.
- Piper's `medium` quality voices are a good speed/naturalness balance on
  weak CPUs. If synthesis feels slow, there are smaller `low` quality
  voices (e.g. `en_US-lessac-low`); if your laptop handles it fine and you
  want even better quality, try a `high` voice instead.

## Face recognition (new)

A separate, lightweight feature using OpenCV's own model zoo — not the VLM,
so it doesn't inherit any of its slowness. Uses YuNet (face detector,
~338KB) and SFace (face embedding, ~37MB), both built for real-time CPU use.

**One-time setup** (these two files aren't on pip, download manually):
1. `face_detection_yunet_2023mar.onnx` from
   https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
2. `face_recognition_sface_2021dec.onnx` from
   https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
3. Place both files in this same project folder.

**Usage:**
- `e` — enroll a new person (asks for a name, then captures their face)
- `w` — "who is this" — recognizes any enrolled face(s) in view
- Voice command: say "who is this" / "who is that person" in `v` mode

Enrolled faces are stored in `known_faces.json` in this folder — just a
name mapped to a numeric embedding, not the photo itself. Delete the file
to reset.

**Expect this to be fast** — a genuinely useful contrast to show judges
next to the VLM's latency, since face recognition on this class of
hardware is a solved, real-time problem in a way general scene description
currently isn't.

## Why this matters for your decision

Run both `drishti_prototype.py` (cloud/Groq) and `drishti_local.py` (this
one) back to back with the same scene in front of the camera. Compare:

1. Description quality (richer vs. more basic)
2. Actual latency (Groq's server-side speed vs. your CPU's real speed)
3. What breaks with no internet (only this local version keeps working)

That comparison — with real numbers from your own machine — is exactly
the kind of evidence that makes a strong case to competition judges for
whichever architecture you end up choosing (or a hybrid: local as offline
fallback, cloud when connectivity is available, which is a legitimate and
common real-world design).