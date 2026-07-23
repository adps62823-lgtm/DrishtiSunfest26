"""
Face recognition module for DRISHTI - lightweight, CPU-fast, no GPU needed.

Uses OpenCV's official model zoo (Apache 2.0 licensed):
  - YuNet: face detector, ~338KB, built for real-time use
  - SFace: face embedding model, ~37MB, built for edge devices

Both are part of standard opencv-python (>=4.5.4) - no opencv-contrib needed.

SETUP: nothing to do manually - the two .onnx files auto-download into this
project folder the first time get_face_models() runs (needs internet once).
Every call after that just checks the files exist (a cheap os.path.exists,
no measurable cost) and skips straight to loading - no re-download, no
network touched. If auto-download ever fails (e.g. GitHub changes how it
serves LFS files), download manually from
https://github.com/opencv/opencv_zoo and place both files in this folder.
"""

import os
import json
import urllib.request
import numpy as np
import cv2

FACE_DET_MODEL = "face_detection_yunet_2023mar.onnx"
FACE_REC_MODEL = "face_recognition_sface_2021dec.onnx"
KNOWN_FACES_DB = "known_faces.json"

# Published thresholds from the SFace model card (LFW benchmark).
# Cosine similarity: higher = more similar, match if score >= threshold.
COSINE_MATCH_THRESHOLD = 0.363

# GitHub stores these two files via Git LFS. A plain raw.githubusercontent.com
# link silently returns a small text pointer, not the real binary - this uses
# the correct LFS media endpoint instead, with a minimum-size check as a safety net.
_MODEL_SOURCES = {
    FACE_DET_MODEL: (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        100_000,  # expected ~232KB, real file should clear 100KB easily
    ),
    FACE_REC_MODEL: (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
        "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        10_000_000,  # expected ~37MB, real file should clear 10MB easily
    ),
}


def _ensure_face_models_downloaded():
    for filename, (url, min_size) in _MODEL_SOURCES.items():
        if os.path.exists(filename):
            continue  # already present - zero extra cost, no network touched
        print(f"[Downloading {filename} (one-time, needs internet)...]")
        try:
            urllib.request.urlretrieve(url, filename)
        except Exception as e:
            raise RuntimeError(
                f"Could not auto-download {filename}: {e}\n"
                f"Download it manually from https://github.com/opencv/opencv_zoo "
                f"and place it in this project folder."
            )
        if os.path.getsize(filename) < min_size:
            os.remove(filename)
            raise RuntimeError(
                f"Auto-download of {filename} failed (got a placeholder, not the real file). "
                f"Download it manually from https://github.com/opencv/opencv_zoo "
                f"(the folder's 'Download raw file' button resolves this correctly) "
                f"and place it in this project folder."
            )
        print(f"[{filename} downloaded successfully.]")


_face_detector = None
_face_recognizer = None


def get_face_models():
    global _face_detector, _face_recognizer
    if _face_detector is None:
        _ensure_face_models_downloaded()
        _face_detector = cv2.FaceDetectorYN.create(
            FACE_DET_MODEL, "", (320, 320), score_threshold=0.9, nms_threshold=0.3, top_k=5000
        )
        _face_recognizer = cv2.FaceRecognizerSF.create(FACE_REC_MODEL, "")
    return _face_detector, _face_recognizer


def _load_known_faces():
    if os.path.exists(KNOWN_FACES_DB):
        with open(KNOWN_FACES_DB, "r") as f:
            data = json.load(f)
        return {name: np.array(vec, dtype=np.float32).reshape(1, -1) for name, vec in data.items()}
    return {}


def _save_known_faces(known):
    data = {name: vec.flatten().tolist() for name, vec in known.items()}
    with open(KNOWN_FACES_DB, "w") as f:
        json.dump(data, f)


def _detect_faces(detector, img):
    detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = detector.detect(img)
    return faces  # None, or Nx15 array (box + landmarks + score)


def enroll_face(image_path: str, name: str) -> bool:
    """Detects the largest face in the image and stores its embedding under `name`."""
    detector, recognizer = get_face_models()
    img = cv2.imread(image_path)
    faces = _detect_faces(detector, img)
    if faces is None or len(faces) == 0:
        return False

    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)  # largest face first
    aligned = recognizer.alignCrop(img, faces[0])
    embedding = recognizer.feature(aligned)

    known = _load_known_faces()
    known[name] = embedding
    _save_known_faces(known)
    return True


def recognize_faces(image_path: str) -> str:
    """Returns a short spoken-friendly sentence describing who is in the frame."""
    detector, recognizer = get_face_models()
    known = _load_known_faces()
    img = cv2.imread(image_path)
    faces = _detect_faces(detector, img)

    if faces is None or len(faces) == 0:
        return "I don't see any face right now."

    if not known:
        return f"I see {len(faces)} face{'s' if len(faces) > 1 else ''}, but no one is enrolled yet."

    results = []
    for face in faces:
        aligned = recognizer.alignCrop(img, face)
        embedding = recognizer.feature(aligned)

        best_name, best_score = None, -1.0
        for name, known_emb in known.items():
            score = recognizer.match(embedding, known_emb, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_name, best_score = name, score

        if best_score >= COSINE_MATCH_THRESHOLD:
            results.append(best_name)
        else:
            results.append("someone I don't recognize")

    if len(results) == 1:
        return f"This looks like {results[0]}."
    return "I see " + ", ".join(results) + "."