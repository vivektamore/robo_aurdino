"""Local face registration and recognition for EMMA AI Humanoid Robot.

Phase 5 (Task 2): Registers consented people using samples from the laptop's
built-in camera, stores face data strictly locally in `vision/known_faces/`,
and matches detected faces against registered profiles with a configurable
confidence threshold.

Privacy & Safety:
- All face samples and embeddings remain strictly on this local computer.
- Explicit user consent is required before capturing or saving face data.
- Recognition depends on lighting, camera angle, and the configured threshold
  and is never guaranteed to be 100% accurate.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

import cv2
import numpy as np

from config.settings import load_settings

DEFAULT_KNOWN_FACES_DIR = Path(__file__).resolve().parent / "known_faces"
PROFILES_FILENAME = "profiles.json"
SAMPLES_FILENAME = "samples.npy"

DEFAULT_NUM_SAMPLES = 5
MAX_CAPTURE_ATTEMPTS = 150
EMBEDDING_PATCH_SIZE = 16
EMBEDDING_DIM = EMBEDDING_PATCH_SIZE * EMBEDDING_PATCH_SIZE + (4 * 4 * 16)

FaceBox = Tuple[int, int, int, int]


class FaceRecognitionError(Exception):
    """Base exception for local face registration and recognition errors."""


class ConsentRequiredError(FaceRecognitionError):
    """Raised when registration is attempted without explicit user consent."""


class DuplicateProfileError(FaceRecognitionError):
    """Raised when attempting to register a person who is already registered."""


def _now_iso() -> str:
    """Return a local ISO-8601 timestamp."""
    return datetime.now().isoformat(timespec="seconds")


def _normalize_name(name: str) -> str:
    """Normalize a person's name for display and duplicate checks."""
    return " ".join(name.strip().split())


def verify_consent(
    name: str,
    consent_given: Optional[bool] = None,
    input_fn: Callable[[str], str] = input,
) -> bool:
    """Ensure explicit consent is granted before capturing or saving face data."""
    if consent_given is True:
        return True
    if consent_given is False:
        raise ConsentRequiredError(
            "Registration cancelled: explicit consent is required before saving face data."
        )

    prompt = (
        f"Consent check: Does '{name}' agree to have face samples captured "
        "and stored locally on this computer? (yes/no): "
    )
    try:
        answer = input_fn(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt) as exc:
        raise ConsentRequiredError(
            "Registration cancelled: consent was not confirmed."
        ) from exc

    if answer in {"y", "yes"}:
        return True

    raise ConsentRequiredError(
        "Registration cancelled: explicit consent ('yes') was not provided."
    )


def _crop_face_gray(
    image: Any,
    face_box: Optional[FaceBox] = None,
    trim_margin: bool = True,
) -> Optional[np.ndarray]:
    """Safely extract an inner-cropped grayscale face patch."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None

    img_h, img_w = image.shape[:2]
    if img_h == 0 or img_w == 0:
        return None

    if face_box is not None:
        x, y, w, h = face_box
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(img_w, int(x) + int(w))
        y2 = min(img_h, int(y) + int(h))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
    else:
        crop = image

    # Trim 10% outer edge uniformly to focus on eyes/nose/mouth and reduce jitter.
    if trim_margin:
        ch, cw = crop.shape[:2]
        if ch >= 20 and cw >= 20:
            mx = int(cw * 0.10)
            my = int(ch * 0.10)
            crop = crop[my : ch - my, mx : cw - mx]

    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    elif crop.ndim == 2:
        gray = crop
    else:
        return None

    if gray.shape[0] < 8 or gray.shape[1] < 8:
        return None
    return gray


def extract_face_embedding(
    image: Any,
    face_box: Optional[FaceBox] = None,
    trim_margin: bool = True,
) -> Optional[np.ndarray]:
    """Compute a normalized local feature vector from a BGR/grayscale face image."""
    gray = _crop_face_gray(image, face_box=face_box, trim_margin=trim_margin)
    if gray is None:
        return None

    # 1. Smooth & local-CLAHE lighting-normalize structural patch.
    normalized_face = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    normalized_face = cv2.GaussianBlur(normalized_face, (3, 3), 0)
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        normalized_face = clahe.apply(normalized_face)
    except Exception:
        normalized_face = cv2.equalizeHist(normalized_face)

    # Coarse 8x8 mean-centered layout (64 dims): tolerant to slight alignment shifts.
    patch_coarse = cv2.resize(normalized_face, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    coarse_vec = patch_coarse.flatten()
    coarse_vec = coarse_vec - float(coarse_vec.mean())
    coarse_norm = float(np.linalg.norm(coarse_vec))
    if coarse_norm <= 1e-6:
        return None
    coarse_vec = coarse_vec / coarse_norm

    # Fine 16x16 mean-centered layout (256 dims).
    patch = cv2.resize(
        normalized_face,
        (EMBEDDING_PATCH_SIZE, EMBEDDING_PATCH_SIZE),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    patch_vec = patch.flatten()
    patch_vec = patch_vec - float(patch_vec.mean())
    patch_norm = float(np.linalg.norm(patch_vec))
    if patch_norm <= 1e-6:
        return None
    patch_vec = patch_vec / patch_norm

    # Local 4x4 Sobel edge-orientation histograms (128 dims): lighting-invariant facial structure.
    gx = cv2.Sobel(normalized_face, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(normalized_face, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog_parts: List[np.ndarray] = []
    cell_size = 16  # 64 / 4
    for row in range(4):
        for col in range(4):
            cell_mag = mag[
                row * cell_size : (row + 1) * cell_size,
                col * cell_size : (col + 1) * cell_size,
            ]
            cell_ang = ang[
                row * cell_size : (row + 1) * cell_size,
                col * cell_size : (col + 1) * cell_size,
            ] % 180.0
            hog_hist, _ = np.histogram(cell_ang, bins=8, range=(0.0, 180.0), weights=cell_mag)
            hog_parts.append(hog_hist.astype(np.float32))
    hog_vec = np.concatenate(hog_parts)
    hog_norm = float(np.linalg.norm(hog_vec))
    if hog_norm > 1e-6:
        hog_vec = hog_vec / hog_norm

    # Spatial 4x4 grid intensity histograms (64 dims): 64 + 256 + 128 + 64 = 512 dims total.
    hist_parts: List[np.ndarray] = []
    for row in range(4):
        for col in range(4):
            cell = normalized_face[
                row * cell_size : (row + 1) * cell_size,
                col * cell_size : (col + 1) * cell_size,
            ]
            hist, _ = np.histogram(cell, bins=4, range=(0, 256))
            hist_parts.append(hist.astype(np.float32))

    hist_vec = np.concatenate(hist_parts)
    hist_norm = float(np.linalg.norm(hist_vec))
    if hist_norm > 1e-6:
        hist_vec = hist_vec / hist_norm

    # Blend edge geometry with multi-scale layout for pose/lighting tolerance.
    combined = np.concatenate(
        [coarse_vec * 0.25, patch_vec * 0.15, hog_vec * 0.45, hist_vec * 0.15]
    ).astype(np.float32)
    total_norm = float(np.linalg.norm(combined))
    if total_norm <= 1e-6:
        return None
    return combined / total_norm


def _cosine_similarity(vec_a: np.ndarray, matrix_b: np.ndarray) -> float:
    """Return the highest cosine similarity between `vec_a` and rows of `matrix_b`."""
    if matrix_b.ndim != 2 or matrix_b.shape[0] == 0 or matrix_b.shape[1] != vec_a.shape[0]:
        return 0.0
    scores = matrix_b @ vec_a
    best = float(np.max(scores))
    return max(0.0, min(1.0, best))


def capture_face_samples(
    num_samples: int = DEFAULT_NUM_SAMPLES,
    camera_index: int = 0,
    max_attempts: int = MAX_CAPTURE_ATTEMPTS,
    show_preview: bool = True,
    capture_interval: float = 0.6,
    auto_capture: bool = False,
    out_crops: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """Capture multiple single-face embeddings from the built-in laptop camera.

    Reuses `vision.emma_vision` camera open/release and Haar Cascade detection.
    When `show_preview=True` and `auto_capture=False` (default), opens a live
    window and waits for the user to click the window or press SPACE for each
    sample (or press Q to cancel). Pass `auto_capture=True` to capture
    automatically every `capture_interval` seconds when one face is detected.
    """
    from vision.emma_vision import (
        CameraInUseError,
        detect_faces,
        load_face_detector,
        start_camera,
        stop_camera,
    )

    if num_samples <= 0:
        raise ValueError("num_samples must be at least 1.")

    detector = load_face_detector()
    capture = start_camera(camera_index=camera_index)
    captured_embeddings: List[np.ndarray] = []
    window_name = "EMMA Face Registration (Click/SPACE=Capture, Q=Cancel)"
    mouse_state = {"clicked": False}

    def _on_mouse(event: int, _x: int, _y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_state["clicked"] = True

    try:
        if show_preview:
            for _ in range(5):
                capture.read()
            try:
                cv2.namedWindow(window_name)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                cv2.setMouseCallback(window_name, _on_mouse)
            except Exception:
                pass

        attempts = 0
        last_capture_time = 0.0
        flash_until = 0.0
        while len(captured_embeddings) < num_samples:
            if not show_preview:
                attempts += 1
                if attempts > max_attempts:
                    break

            ok, frame = capture.read()
            if not ok or frame is None:
                raise CameraInUseError(
                    "Lost video stream while capturing face registration samples."
                )

            faces = detect_faces(frame, detector)
            manual_trigger = False

            if show_preview:
                preview_frame = frame.copy()
                for (fx, fy, fw, fh) in faces:
                    box_color = (0, 255, 0) if len(faces) == 1 else (0, 200, 255)
                    cv2.rectangle(preview_frame, (fx, fy), (fx + fw, fy + fh), box_color, 2)

                status_msg = f"Captured samples: {len(captured_embeddings)}/{num_samples}"
                if time.monotonic() < flash_until:
                    hint_msg = "Captured! Turn head slightly for next sample"
                elif len(faces) == 1:
                    hint_msg = (
                        "Auto-capturing..."
                        if auto_capture
                        else "Face ready! CLICK window or press SPACE"
                    )
                elif len(faces) > 1:
                    hint_msg = "Multiple faces visible - show only 1 face"
                else:
                    hint_msg = "No face detected - look at camera in good light"

                cv2.putText(
                    preview_frame, status_msg, (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.putText(
                    preview_frame, hint_msg, (12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    preview_frame, "Press Q to cancel", (12, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA,
                )
                cv2.imshow(window_name, preview_frame)

                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q")):
                    raise FaceRecognitionError("Face registration cancelled by user.")
                if mouse_state["clicked"] or key in (ord(" "), ord("c"), ord("C"), 13):
                    manual_trigger = True
                    mouse_state["clicked"] = False

                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        raise FaceRecognitionError("Face registration window closed by user.")
                except FaceRecognitionError:
                    raise
                except Exception:
                    pass

            if len(faces) != 1:
                continue

            now = time.monotonic()
            if show_preview:
                if auto_capture:
                    if not manual_trigger and (now - last_capture_time) < capture_interval:
                        continue
                else:
                    if not manual_trigger:
                        continue

            embedding = extract_face_embedding(frame, faces[0])
            if embedding is not None:
                captured_embeddings.append(embedding)
                last_capture_time = now
                flash_until = now + 0.6
                if out_crops is not None:
                    crop = _crop_face_gray(frame, faces[0])
                    if crop is not None:
                        out_crops.append(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA))
    finally:
        stop_camera(capture, destroy_windows=show_preview)

    if len(captured_embeddings) < num_samples:
        raise FaceRecognitionError(
            f"Captured only {len(captured_embeddings)} of {num_samples} clear face samples. "
            "Ensure one face is centered, well-lit, and facing the built-in camera."
        )

    return captured_embeddings


class FaceRecognizer:
    """Manages local face registration, storage, and recognition."""

    def __init__(
        self,
        known_faces_dir: Optional[Path] = None,
        threshold: Optional[float] = None,
    ) -> None:
        settings = load_settings()
        self.known_faces_dir = (
            Path(known_faces_dir)
            if known_faces_dir is not None
            else DEFAULT_KNOWN_FACES_DIR
        )
        raw_threshold = (
            threshold if threshold is not None else settings.face_recognition_threshold
        )
        self.threshold = max(0.0, min(1.0, float(raw_threshold)))
        self._profiles_path = self.known_faces_dir / PROFILES_FILENAME
        self._cached_mtime: Optional[float] = None
        self._cached_profiles: List[Tuple[Dict[str, Any], np.ndarray]] = []

    def _load_registry(self) -> Dict[str, Any]:
        """Safely read `profiles.json`, recovering from missing or corrupted files."""
        if not self._profiles_path.exists():
            return {"profiles": []}

        try:
            raw_text = self._profiles_path.read_text(encoding="utf-8")
        except OSError:
            return {"profiles": []}

        if not raw_text.strip():
            return {"profiles": []}

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return {"profiles": []}

        if not isinstance(parsed, dict) or not isinstance(parsed.get("profiles"), list):
            return {"profiles": []}

        clean_profiles: List[Dict[str, Any]] = []
        for item in parsed["profiles"]:
            if not isinstance(item, dict):
                continue
            profile_id = str(item.get("profile_id", "")).strip()
            name = _normalize_name(str(item.get("name", "")))
            if not profile_id or not name:
                continue
            clean_profiles.append(
                {
                    "profile_id": profile_id,
                    "name": name,
                    "consent_given": bool(item.get("consent_given", False)),
                    "created_at": str(item.get("created_at", "")).strip() or _now_iso(),
                    "sample_count": int(item.get("sample_count", 0))
                    if isinstance(item.get("sample_count", 0), int)
                    else 0,
                }
            )

        return {"profiles": clean_profiles}

    def _write_registry(self, registry: Dict[str, Any]) -> None:
        """Persist `profiles.json` atomically inside `vision/known_faces/`."""
        self.known_faces_dir.mkdir(parents=True, exist_ok=True)
        temp_path = self._profiles_path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(registry, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temp_path, self._profiles_path)
        self._cached_mtime = None

    def _load_profile_samples(self, profile_id: str) -> Optional[np.ndarray]:
        """Load local `.npy` embeddings for one profile, upgrading saved crops if needed."""
        profile_dir = self.known_faces_dir / profile_id
        sample_path = profile_dir / SAMPLES_FILENAME
        marker_v2 = profile_dir / ".emb_v2"
        marker_v3 = profile_dir / ".emb_v3"

        # If saved crop PNGs exist from an earlier embedding formula, refresh in-memory/disk cleanly.
        if sample_path.exists() and (not marker_v3.exists() or not marker_v2.exists()):
            crop_paths = sorted(profile_dir.glob("sample_*.png"))
            if crop_paths:
                rebuilt: List[np.ndarray] = []
                for crop_file in crop_paths:
                    img = cv2.imread(str(crop_file), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        emb = extract_face_embedding(img, trim_margin=False)
                        if emb is not None:
                            rebuilt.append(emb)
                if rebuilt:
                    arr = np.stack(rebuilt).astype(np.float32)
                    try:
                        np.save(sample_path, arr, allow_pickle=False)
                        marker_v2.write_text("v2", encoding="utf-8")
                        marker_v3.write_text("v3", encoding="utf-8")
                    except OSError:
                        pass
                    return arr

        if not sample_path.exists():
            return None

        try:
            arr = np.load(sample_path, allow_pickle=False)
        except Exception:
            return None

        if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[0] == 0:
            return None
        if arr.shape[1] != EMBEDDING_DIM:
            return None
        if not np.all(np.isfinite(arr)):
            return None

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        valid_mask = norms.flatten() > 1e-6
        if not np.any(valid_mask):
            return None
        arr = arr[valid_mask] / norms[valid_mask]
        return arr.astype(np.float32)

    def _get_loaded_profiles(self) -> List[Tuple[Dict[str, Any], np.ndarray]]:
        """Return cached (profile_meta, samples_matrix) pairs, reloading on file change."""
        if not self._profiles_path.exists():
            self._cached_mtime = None
            self._cached_profiles = []
            return []

        try:
            mtime = self._profiles_path.stat().st_mtime
        except OSError:
            return []

        if self._cached_mtime == mtime:
            return self._cached_profiles

        registry = self._load_registry()
        loaded: List[Tuple[Dict[str, Any], np.ndarray]] = []
        for meta in registry["profiles"]:
            samples = self._load_profile_samples(meta["profile_id"])
            if samples is not None:
                loaded.append((meta, samples))

        self._cached_mtime = mtime
        self._cached_profiles = loaded
        return loaded

    def list_registered_faces(self) -> List[Dict[str, Any]]:
        """List all locally registered face profiles."""
        registry = self._load_registry()
        return list(registry["profiles"])

    def _match_embedding(self, embedding: np.ndarray) -> Dict[str, Any]:
        """Compare a single face embedding against all registered local profiles."""
        profiles = self._get_loaded_profiles()
        if not profiles:
            return {
                "name": "Unknown",
                "profile_id": None,
                "confidence": 0.0,
                "matched": False,
            }

        best_score = 0.0
        best_meta: Optional[Dict[str, Any]] = None
        for meta, sample_matrix in profiles:
            score = _cosine_similarity(embedding, sample_matrix)
            if score > best_score:
                best_score = score
                best_meta = meta

        if best_meta is not None and best_score >= self.threshold:
            return {
                "name": best_meta["name"],
                "profile_id": best_meta["profile_id"],
                "confidence": round(best_score, 4),
                "matched": True,
            }

        return {
            "name": "Unknown",
            "profile_id": None,
            "confidence": round(best_score, 4),
            "matched": False,
        }

    def recognize_face(
        self,
        image: Any,
        face_box: Optional[FaceBox] = None,
    ) -> Dict[str, Any]:
        """Match a face image/crop against registered local profiles."""
        embedding = extract_face_embedding(image, face_box=face_box)
        if embedding is None:
            return {
                "name": "Unknown",
                "profile_id": None,
                "confidence": 0.0,
                "matched": False,
            }

        best_result = self._match_embedding(embedding)
        if best_result["matched"] or not isinstance(image, np.ndarray):
            return best_result

        # Also check a horizontally flipped face crop when yaw/mirror orientation lowers similarity.
        if face_box is None:
            flip_crop = cv2.flip(image, 1)
            flip_emb = extract_face_embedding(flip_crop, face_box=None)
            if flip_emb is not None:
                flip_res = self._match_embedding(flip_emb)
                if flip_res["confidence"] > best_result["confidence"]:
                    best_result = flip_res
            return best_result

        # Compensate for Haar bounding-box scale/position jitter by checking slightly
        # padded/tighter and slightly shifted boxes when the primary crop falls short.
        x, y, w, h = face_box
        img_h, img_w = image.shape[:2]
        candidates: List[FaceBox] = []
        for pad_ratio in (-0.06, 0.06, -0.10, 0.10):
            dx = int(round(w * pad_ratio))
            dy = int(round(h * pad_ratio))
            candidates.append((x - dx, y - dy, w + 2 * dx, h + 2 * dy))
        shift_x = max(2, int(round(w * 0.05)))
        shift_y = max(2, int(round(h * 0.05)))
        for sx, sy in ((-shift_x, 0), (shift_x, 0), (0, -shift_y), (0, shift_y)):
            candidates.append((x + sx, y + sy, w, h))

        nx0 = max(0, x)
        ny0 = max(0, y)
        nw0 = min(img_w - nx0, w)
        nh0 = min(img_h - ny0, h)
        if nw0 >= 12 and nh0 >= 12:
            primary_crop = image[ny0 : ny0 + nh0, nx0 : nx0 + nw0]
            flip_emb = extract_face_embedding(cv2.flip(primary_crop, 1), face_box=None)
            if flip_emb is not None:
                flip_res = self._match_embedding(flip_emb)
                if flip_res["confidence"] > best_result["confidence"]:
                    best_result = flip_res
                if best_result["matched"]:
                    return best_result

        for cx, cy, cw, ch in candidates:
            nx = max(0, cx)
            ny = max(0, cy)
            nw = min(img_w - nx, cw)
            nh = min(img_h - ny, ch)
            if nw < 12 or nh < 12:
                continue
            alt_emb = extract_face_embedding(image, face_box=(nx, ny, nw, nh))
            if alt_emb is None:
                continue
            alt_res = self._match_embedding(alt_emb)
            if alt_res["confidence"] > best_result["confidence"]:
                best_result = alt_res
            if best_result["matched"]:
                break

        return best_result

    def recognize_faces_in_frame(
        self,
        frame: Any,
        face_boxes: Sequence[FaceBox],
    ) -> List[Dict[str, Any]]:
        """Recognize every detected face box inside a single video frame."""
        return [self.recognize_face(frame, face_box=box) for box in face_boxes]

    def register_face(
        self,
        name: str,
        consent_given: Optional[bool] = None,
        num_samples: int = DEFAULT_NUM_SAMPLES,
        camera_index: Optional[int] = None,
        samples: Optional[Sequence[Any]] = None,
        allow_duplicate: bool = False,
        auto_capture: bool = False,
        input_fn: Callable[[str], str] = input,
    ) -> Dict[str, Any]:
        """Register a person locally after verifying explicit consent.

        Args:
            name: Person's display name.
            consent_given: Pass True if consent was explicitly granted; None prompts interactively.
            num_samples: Number of face samples to capture when using the built-in camera.
            camera_index: Built-in laptop camera index (defaults to settings.camera_index = 0).
            samples: Optional pre-captured face crops/frames or embeddings (useful for tests).
            allow_duplicate: If False, prevents duplicate profiles by name or matching face.
            input_fn: Input callable used for interactive consent prompt.
        """
        clean_name = _normalize_name(name)
        if not clean_name:
            raise ValueError("A non-empty name is required to register a face.")

        # Always obtain consent before capturing camera frames or storing data.
        verify_consent(clean_name, consent_given=consent_given, input_fn=input_fn)

        registry = self._load_registry()

        if not allow_duplicate:
            for existing in registry["profiles"]:
                if existing["name"].lower() == clean_name.lower():
                    raise DuplicateProfileError(
                        f"A profile for '{clean_name}' already exists "
                        f"(ID: {existing['profile_id']})."
                    )

        embeddings: List[np.ndarray] = []
        preview_crops: List[np.ndarray] = []
        if samples is not None:
            for item in samples:
                if (
                    isinstance(item, np.ndarray)
                    and item.ndim == 1
                    and item.shape[0] == EMBEDDING_DIM
                    and np.all(np.isfinite(item))
                ):
                    norm = float(np.linalg.norm(item))
                    if norm > 1e-6:
                        embeddings.append((item / norm).astype(np.float32))
                else:
                    emb = extract_face_embedding(item)
                    if emb is not None:
                        embeddings.append(emb)
                        crop = _crop_face_gray(item)
                        if crop is not None:
                            preview_crops.append(
                                cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
                            )
            if not embeddings:
                raise FaceRecognitionError(
                    "Provided face samples did not contain usable face data."
                )
        else:
            cam_idx = (
                camera_index
                if camera_index is not None
                else load_settings().camera_index
            )
            embeddings = capture_face_samples(
                num_samples=num_samples,
                camera_index=cam_idx,
                show_preview=True,
                auto_capture=auto_capture,
                out_crops=preview_crops,
            )

        if not allow_duplicate and self._get_loaded_profiles():
            for emb in embeddings:
                match = self._match_embedding(emb)
                if match["matched"]:
                    raise DuplicateProfileError(
                        f"This face closely matches already registered profile "
                        f"'{match['name']}' (ID: {match['profile_id']})."
                    )

        profile_id = f"face_{uuid4().hex[:8]}"
        profile_dir = self.known_faces_dir / profile_id
        profile_dir.mkdir(parents=True, exist_ok=True)

        sample_matrix = np.stack(embeddings).astype(np.float32)
        np.save(profile_dir / SAMPLES_FILENAME, sample_matrix, allow_pickle=False)
        for idx, crop_img in enumerate(preview_crops, start=1):
            cv2.imwrite(str(profile_dir / f"sample_{idx:02d}.png"), crop_img)
        (profile_dir / ".emb_v2").write_text("v2", encoding="utf-8")
        (profile_dir / ".emb_v3").write_text("v3", encoding="utf-8")

        profile_meta = {
            "profile_id": profile_id,
            "name": clean_name,
            "consent_given": True,
            "created_at": _now_iso(),
            "sample_count": int(sample_matrix.shape[0]),
        }
        registry["profiles"].append(profile_meta)
        self._write_registry(registry)

        return dict(profile_meta)

    def delete_registered_face(self, identifier: str) -> bool:
        """Delete a registered face profile by profile_id or name (case-insensitive)."""
        target = _normalize_name(identifier)
        if not target:
            return False

        registry = self._load_registry()
        profiles = registry["profiles"]
        kept: List[Dict[str, Any]] = []
        removed_ids: List[str] = []

        for item in profiles:
            if (
                item["profile_id"] == target
                or item["name"].lower() == target.lower()
            ):
                removed_ids.append(item["profile_id"])
            else:
                kept.append(item)

        if not removed_ids:
            return False

        registry["profiles"] = kept
        self._write_registry(registry)

        for profile_id in removed_ids:
            profile_dir = self.known_faces_dir / profile_id
            if profile_dir.exists() and profile_dir.is_dir():
                shutil.rmtree(profile_dir, ignore_errors=True)

        return True


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 5 Task 2 public API)
# ---------------------------------------------------------------------------


def register_face(
    name: str,
    consent_given: Optional[bool] = None,
    num_samples: int = DEFAULT_NUM_SAMPLES,
    camera_index: Optional[int] = None,
    known_faces_dir: Optional[Path] = None,
    threshold: Optional[float] = None,
    samples: Optional[Sequence[Any]] = None,
    allow_duplicate: bool = False,
    auto_capture: bool = False,
) -> Dict[str, Any]:
    """Register a consented person's face locally in `vision/known_faces/`."""
    return FaceRecognizer(
        known_faces_dir=known_faces_dir,
        threshold=threshold,
    ).register_face(
        name=name,
        consent_given=consent_given,
        num_samples=num_samples,
        camera_index=camera_index,
        samples=samples,
        allow_duplicate=allow_duplicate,
        auto_capture=auto_capture,
    )


def recognize_face(
    image: Any,
    face_box: Optional[FaceBox] = None,
    known_faces_dir: Optional[Path] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Recognize a face against local profiles, returning 'Unknown' if unmatched."""
    return FaceRecognizer(
        known_faces_dir=known_faces_dir,
        threshold=threshold,
    ).recognize_face(image=image, face_box=face_box)


def list_registered_faces(
    known_faces_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return all locally registered face profiles."""
    return FaceRecognizer(known_faces_dir=known_faces_dir).list_registered_faces()


def delete_registered_face(
    identifier: str,
    known_faces_dir: Optional[Path] = None,
) -> bool:
    """Delete a registered face profile by profile ID or name."""
    return FaceRecognizer(known_faces_dir=known_faces_dir).delete_registered_face(
        identifier=identifier
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI utility to register, list, or delete local face profiles."""
    parser = argparse.ArgumentParser(
        description="Manage EMMA's local face registration profiles."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reg_parser = subparsers.add_parser(
        "register", help="Register a person's face with their consent."
    )
    reg_parser.add_argument("name", help="Name of the person to register.")
    reg_parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help=f"Number of face samples to capture (default: {DEFAULT_NUM_SAMPLES}).",
    )
    reg_parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-capture samples every 0.6s instead of waiting for click/SPACE.",
    )

    subparsers.add_parser("list", help="List locally registered face profiles.")

    del_parser = subparsers.add_parser(
        "delete", help="Delete a registered face profile by name or profile ID."
    )
    del_parser.add_argument("identifier", help="Profile ID or registered name.")

    args = parser.parse_args(argv)

    if args.command == "list":
        profiles = list_registered_faces()
        if not profiles:
            print("No faces are currently registered.")
            return 0
        for prof in profiles:
            print(
                f"- {prof['name']} (ID: {prof['profile_id']}, "
                f"samples: {prof['sample_count']}, created: {prof['created_at']})"
            )
        return 0

    if args.command == "delete":
        removed = delete_registered_face(args.identifier)
        if removed:
            print(f"Deleted profile matching '{args.identifier}'.")
            return 0
        print(f"No registered profile found matching '{args.identifier}'.")
        return 1

    if args.command == "register":
        try:
            profile = register_face(
                name=args.name,
                num_samples=args.samples,
                auto_capture=args.auto,
            )
            print(
                f"Registered '{profile['name']}' locally with ID {profile['profile_id']} "
                f"({profile['sample_count']} samples)."
            )
            return 0
        except Exception as exc:
            print(f"[Registration Error] {exc}")
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
