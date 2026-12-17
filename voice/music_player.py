"""Local audio jukebox (`songs/` MP3/WAV player) for EMMA AI Robot.

Plays local `.mp3`, `.wav`, `.wma`, `.m4a`, `.aac`, `.ogg` files placed in `songs/`
using Windows built-in `winmm.dll` MCI playback (zero external packages).
"""

from __future__ import annotations

import ctypes
import re
import sys
import threading
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SONGS_DIR = PROJECT_ROOT / "songs"
AUDIO_EXTENSIONS = (".mp3", ".wav", ".wma", ".m4a", ".aac", ".ogg")

_MCI_ALIAS = "emma_song"
_STOP_WORDS = {
    "play",
    "sing",
    "me",
    "a",
    "an",
    "the",
    "song",
    "songs",
    "music",
    "track",
    "please",
    "can",
    "you",
    "for",
    "my",
    "local",
    "any",
    "some",
    "another",
    "gana",
    "gaana",
    "sunao",
    "bajao",
    "gao",
    "karo",
}


def get_songs_directory(songs_dir: Optional[Path] = None) -> Path:
    """Return the configured local songs directory (without failing if absent)."""
    return Path(songs_dir) if songs_dir is not None else DEFAULT_SONGS_DIR


def list_local_songs(songs_dir: Optional[Path] = None) -> List[Path]:
    """Return sorted audio files available in the local `songs/` folder."""
    target = get_songs_directory(songs_dir)
    if not target.exists() or not target.is_dir():
        return []
    files = [
        p
        for p in target.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _tokenize(text: str) -> List[str]:
    return [tok for tok in re.split(r"[^a-z0-9]+", text.lower()) if tok]


def extract_song_query(user_text: str) -> str:
    """Extract the clean song title without stripping words inside titles like 'you'."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", user_text.lower()).strip()
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""

    lead_patterns = (
        r"^(?:hey\s+emma|ok\s+emma|emma)\s+",
        r"^(?:please|can\s+you|could\s+you|will\s+you|i\s+want\s+(?:you\s+)?to|i\s+would\s+like\s+to)\s+",
        r"^(?:play|sing)(?:\s+me)?(?:\s+(?:(?:the|a|an|any|some|my|local)\s+)+(?:song|songs|music|track))?\s*",
    )
    trail_patterns = (
        r"\s+(?:please|for\s+me)$",
        r"\s+(?:song|songs|music|track|bajao|sunao|gao|karo)$",
    )

    prev = None
    while prev != cleaned:
        prev = cleaned
        for pat in lead_patterns:
            cleaned = re.sub(pat, "", cleaned).strip()
        for pat in trail_patterns:
            cleaned = re.sub(pat, "", cleaned).strip()

    if cleaned in {"a", "an", "any", "some", "my", "local", "song", "songs", "music"}:
        return ""
    return cleaned


def find_matching_song(
    query: str,
    songs_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Find the best matching local audio file in `songs/` for a spoken query."""
    songs = list_local_songs(songs_dir)
    if not songs:
        return None

    lowered = query.strip().lower()
    cleaned_query = extract_song_query(lowered)
    if not cleaned_query or any(
        hint in lowered for hint in ("local song", "my song", "any song")
    ):
        specific_tokens = set(_tokenize(cleaned_query)) - _STOP_WORDS
        if not specific_tokens:
            return songs[0]
        query_tokens = specific_tokens
    else:
        query_tokens = set(_tokenize(cleaned_query)) - {"song", "music"}
        if not query_tokens:
            query_tokens = set(_tokenize(cleaned_query))

    best_score = 0
    best_path: Optional[Path] = None
    compact_query = "".join(sorted(query_tokens))
    for path in songs:
        stem_lower = path.stem.lower()
        stem_tokens = set(_tokenize(stem_lower))
        if not stem_tokens:
            continue
        if cleaned_query and cleaned_query in stem_lower:
            return path
        overlap = len(query_tokens & stem_tokens)
        if overlap > best_score:
            best_score = overlap
            best_path = path
        elif not best_score and compact_query and compact_query in re.sub(r"[^a-z0-9]", "", stem_lower):
            best_score = 1
            best_path = path

    return best_path if best_score > 0 else None


class LocalAudioPlayer:
    """Lightweight non-blocking local MP3/WAV player backed by Windows `winmm.dll`."""

    def __init__(self, songs_dir: Optional[Path] = None) -> None:
        self.songs_dir = get_songs_directory(songs_dir)
        self._lock = threading.Lock()
        self._current_file: Optional[Path] = None

    @property
    def current_file(self) -> Optional[Path]:
        return self._current_file

    def _mci(self, command: str) -> Tuple[int, str]:
        if sys.platform != "win32":
            return 1, "Local MCI playback requires Windows winmm.dll."
        buf = ctypes.create_unicode_buffer(256)
        winmm = ctypes.windll.winmm
        err = int(winmm.mciSendStringW(command, buf, len(buf), 0))
        if err != 0:
            err_buf = ctypes.create_unicode_buffer(256)
            winmm.mciGetErrorStringW(err, err_buf, len(err_buf))
            return err, err_buf.value or f"MCI error {err}"
        return 0, buf.value

    def stop(self) -> bool:
        """Stop and close any currently playing local audio track."""
        with self._lock:
            had_track = self._current_file is not None
            self._mci(f"stop {_MCI_ALIAS}")
            self._mci(f"close {_MCI_ALIAS}")
            self._current_file = None
            return had_track

    def is_playing(self) -> bool:
        """Return True while a local track is actively playing."""
        with self._lock:
            if self._current_file is None:
                return False
            err, status = self._mci(f"status {_MCI_ALIAS} mode")
            if err != 0:
                return False
            return status.strip().lower() == "playing"

    def play_file(self, file_path: Path) -> Tuple[bool, str]:
        """Start playing a local `.mp3`/`.wav` audio file asynchronously."""
        target = Path(file_path).resolve()
        if not target.exists() or not target.is_file():
            return False, f"Song file not found: {target}"

        with self._lock:
            self._mci(f"stop {_MCI_ALIAS}")
            self._mci(f"close {_MCI_ALIAS}")
            self._current_file = None

            err, msg = self._mci(f'open "{target}" alias {_MCI_ALIAS}')
            if err != 0:
                err, msg = self._mci(
                    f'open "{target}" type mpegvideo alias {_MCI_ALIAS}'
                )
            if err != 0:
                return False, f"Could not open audio file '{target.name}': {msg}"

            err, msg = self._mci(f"play {_MCI_ALIAS}")
            if err != 0:
                self._mci(f"close {_MCI_ALIAS}")
                return False, f"Could not play '{target.name}': {msg}"

            self._current_file = target
            return True, f"Playing '{target.stem}'."
