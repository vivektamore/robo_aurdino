"""Unit tests for Phase 5 Task 2 local face registration and recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

from vision import emma_vision, face_recognition
from vision.face_recognition import (
    ConsentRequiredError,
    DEFAULT_KNOWN_FACES_DIR,
    DuplicateProfileError,
    FaceRecognizer,
    capture_face_samples,
    delete_registered_face,
    list_registered_faces,
    recognize_face,
    register_face,
)


def _make_face_a(size: int = 80) -> np.ndarray:
    """Create a synthetic grayscale-like BGR face pattern A."""
    img = np.full((size, size, 3), 140, dtype=np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 3, (190, 190, 190), -1)
    # Eyes
    cv2.circle(img, (size // 3, size // 3), 6, (30, 30, 30), -1)
    cv2.circle(img, (2 * size // 3, size // 3), 6, (30, 30, 30), -1)
    # Smile bar
    cv2.rectangle(img, (size // 3, 2 * size // 3), (2 * size // 3, 2 * size // 3 + 6), (40, 40, 40), -1)
    return img


def _make_face_b(size: int = 80) -> np.ndarray:
    """Create a distinctly different synthetic pattern B."""
    img = np.full((size, size, 3), 50, dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (size - 10, size - 10), (220, 220, 220), 4)
    cv2.line(img, (10, 10), (size - 10, size - 10), (240, 240, 240), 5)
    cv2.line(img, (size - 10, 10), (10, size - 10), (240, 240, 240), 5)
    return img


def test_default_known_faces_directory_location() -> None:
    assert DEFAULT_KNOWN_FACES_DIR.name == "known_faces"
    assert DEFAULT_KNOWN_FACES_DIR.parent.name == "vision"


def test_registration_requires_explicit_consent(tmp_path: Path) -> None:
    known_dir = tmp_path / "known_faces"
    sample = _make_face_a()

    with pytest.raises(ConsentRequiredError):
        register_face(
            name="Vivek",
            consent_given=False,
            known_faces_dir=known_dir,
            samples=[sample],
        )

    recognizer = FaceRecognizer(known_faces_dir=known_dir)
    with pytest.raises(ConsentRequiredError):
        recognizer.register_face(
            name="Vivek",
            consent_given=None,
            samples=[sample],
            input_fn=lambda _: "no",
        )

    assert list_registered_faces(known_faces_dir=known_dir) == []


def test_register_recognize_list_and_delete_face(tmp_path: Path) -> None:
    known_dir = tmp_path / "known_faces"
    face_a = _make_face_a()
    face_b = _make_face_b()

    profile = register_face(
        name="Vivek",
        consent_given=True,
        known_faces_dir=known_dir,
        samples=[face_a, face_a.copy()],
    )
    assert profile["name"] == "Vivek"
    assert profile["profile_id"].startswith("face_")
    assert profile["sample_count"] == 2
    assert profile["consent_given"] is True

    profiles = list_registered_faces(known_faces_dir=known_dir)
    assert len(profiles) == 1
    assert profiles[0]["profile_id"] == profile["profile_id"]
    assert (known_dir / profile["profile_id"] / "sample_01.png").exists()

    # Matching same face returns registered name
    match_a = recognize_face(face_a, known_faces_dir=known_dir, threshold=0.78)
    assert match_a["matched"] is True
    assert match_a["name"] == "Vivek"
    assert match_a["profile_id"] == profile["profile_id"]
    assert match_a["confidence"] >= 0.78

    # Non-matching face returns Unknown
    match_b = recognize_face(face_b, known_faces_dir=known_dir, threshold=0.78)
    assert match_b["matched"] is False
    assert match_b["name"] == "Unknown"
    assert match_b["profile_id"] is None

    # High threshold rejects a blurred variation while normal threshold matches it
    blurred_a = cv2.GaussianBlur(face_a, (11, 11), 3)
    assert recognize_face(blurred_a, known_faces_dir=known_dir, threshold=0.78)["name"] == "Vivek"
    strict_match = recognize_face(blurred_a, known_faces_dir=known_dir, threshold=0.999)
    assert strict_match["name"] == "Unknown"

    # Delete profile cleans up disk files
    assert delete_registered_face(profile["profile_id"], known_faces_dir=known_dir) is True
    assert list_registered_faces(known_faces_dir=known_dir) == []
    assert not (known_dir / profile["profile_id"]).exists()
    assert delete_registered_face("Missing", known_faces_dir=known_dir) is False


def test_prevents_duplicate_name_and_duplicate_face(tmp_path: Path) -> None:
    known_dir = tmp_path / "known_faces"
    face_a = _make_face_a()

    register_face(
        name="Alice",
        consent_given=True,
        known_faces_dir=known_dir,
        samples=[face_a],
    )

    # Same name (case-insensitive) rejected
    with pytest.raises(DuplicateProfileError):
        register_face(
            name="  alice ",
            consent_given=True,
            known_faces_dir=known_dir,
            samples=[_make_face_b()],
        )

    # Different name but same face rejected
    with pytest.raises(DuplicateProfileError):
        register_face(
            name="Alice Clone",
            consent_given=True,
            known_faces_dir=known_dir,
            samples=[face_a],
            threshold=0.78,
        )


def test_handles_missing_empty_and_corrupted_face_data(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    assert list_registered_faces(known_faces_dir=missing_dir) == []
    assert recognize_face(_make_face_a(), known_faces_dir=missing_dir)["name"] == "Unknown"

    corrupt_dir = tmp_path / "corrupt_faces"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "profiles.json").write_text("{corrupt json", encoding="utf-8")
    assert list_registered_faces(known_faces_dir=corrupt_dir) == []
    assert recognize_face(_make_face_a(), known_faces_dir=corrupt_dir)["name"] == "Unknown"

    # Valid profile entry pointing to corrupted .npy sample file
    (corrupt_dir / "profiles.json").write_text(
        '{"profiles": [{"profile_id": "face_bad", "name": "Bad", "consent_given": true, "sample_count": 1}]}',
        encoding="utf-8",
    )
    bad_prof_dir = corrupt_dir / "face_bad"
    bad_prof_dir.mkdir()
    (bad_prof_dir / "samples.npy").write_bytes(b"not a valid npy file")

    assert recognize_face(_make_face_a(), known_faces_dir=corrupt_dir)["name"] == "Unknown"


def test_capture_face_samples_reuses_emma_vision_and_releases_camera(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    face_patch = _make_face_a(80)
    frame[40:120, 40:120] = face_patch

    class MockCapture:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> Tuple[bool, Any]:
            return (True, frame)

        def release(self) -> None:
            self.released = True

    cap = MockCapture()
    monkeypatch.setattr(emma_vision, "start_camera", lambda camera_index=0: cap)
    monkeypatch.setattr(emma_vision, "load_face_detector", lambda: object())

    # First frame has 0 faces, next 3 frames have 1 face each.
    detections = iter([[], [(40, 40, 80, 80)], [(40, 40, 80, 80)], [(40, 40, 80, 80)]])
    monkeypatch.setattr(emma_vision, "detect_faces", lambda frm, det: next(detections))

    samples = capture_face_samples(
        num_samples=3,
        camera_index=0,
        max_attempts=10,
        show_preview=False,
        capture_interval=0.0,
    )
    assert len(samples) == 3
    assert cap.released is True


def test_recognize_face_handles_shifted_box_and_upgrades_saved_crops(tmp_path: Path) -> None:
    known_dir = tmp_path / "known_faces"
    frame = np.full((180, 180, 3), 120, dtype=np.uint8)
    face_patch = _make_face_a(80)
    frame[50:130, 50:130] = face_patch

    profile = register_face(
        name="Dhurvin",
        consent_given=True,
        known_faces_dir=known_dir,
        samples=[face_patch, face_patch.copy()],
    )
    prof_dir = known_dir / profile["profile_id"]
    # Simulate an older profile missing `.emb_v2` marker with stale .npy vector
    marker = prof_dir / ".emb_v2"
    if marker.exists():
        marker.unlink()
    stale = np.full((1, 512), 0.01, dtype=np.float32)
    np.save(prof_dir / "samples.npy", stale, allow_pickle=False)

    shifted_box = (47, 48, 86, 84)
    match = recognize_face(frame, face_box=shifted_box, known_faces_dir=known_dir, threshold=0.78)
    assert match["matched"] is True
    assert match["name"] == "Dhurvin"
    assert marker.exists() is True


def test_recognize_face_matches_horizontally_flipped_and_scaled_asymmetric_crop(
    tmp_path: Path,
) -> None:
    known_dir = tmp_path / "known_faces"
    # Asymmetric face pattern (one eye darker + cheek mark on left)
    asym = _make_face_a(80)
    cv2.rectangle(asym, (16, 42), (30, 56), (40, 40, 40), -1)
    cv2.circle(asym, (24, 28), 6, (230, 230, 230), -1)

    register_face(
        name="Esha",
        consent_given=True,
        known_faces_dir=known_dir,
        samples=[asym],
    )

    # Mirrored webcam crop inside a larger frame with a slightly wider Haar box
    frame = np.full((180, 180, 3), 120, dtype=np.uint8)
    frame[50:130, 50:130] = cv2.flip(asym, 1)

    flipped_match = recognize_face(
        frame,
        face_box=(50, 50, 80, 80),
        known_faces_dir=known_dir,
        threshold=0.78,
    )
    assert flipped_match["matched"] is True
    assert flipped_match["name"] == "Esha"

    # Distinct face must still be rejected as Unknown
    other_match = recognize_face(
        _make_face_b(80),
        known_faces_dir=known_dir,
        threshold=0.78,
    )
    assert other_match["matched"] is False
    assert other_match["name"] == "Unknown"
