"""Persistent local memory system for EMMA AI Humanoid Robot.

Phase 4: Stores structured user information (preferred name, preferences,
explicit facts, and conversation summaries) locally in `memory/emma_memory.json`.
All memory data remains strictly on the local machine.
"""

from __future__ import annotations

import json
import os
import re
import string
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

DEFAULT_MEMORY_FILE = Path(__file__).resolve().parent / "emma_memory.json"

VALID_CATEGORIES = {"name", "preference", "fact"}
MAX_CONVERSATION_SUMMARIES = 50

_STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "can",
    "do",
    "emma",
    "for",
    "from",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "remember",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "what",
    "who",
    "you",
    "your",
}

_TRIVIAL_PHRASES = {
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "yes",
    "no",
    "thanks",
    "thank you",
    "bye",
    "goodbye",
    "good morning",
    "good night",
}


def _now_iso() -> str:
    """Return a readable local ISO-8601 timestamp."""
    return datetime.now().isoformat(timespec="seconds")


def _normalize_text(text: str) -> str:
    """Normalize text for duplicate comparison (lowercase, no extra punctuation)."""
    lowered = text.strip().lower()
    table = str.maketrans("", "", string.punctuation)
    return " ".join(lowered.translate(table).split())


def _tokenize(text: str) -> List[str]:
    """Extract meaningful lowercase search tokens from text."""
    normalized = _normalize_text(text)
    return [tok for tok in normalized.split() if tok and tok not in _STOP_WORDS]


def _default_store() -> Dict[str, Any]:
    """Return an empty, valid memory store structure."""
    return {
        "preferred_name": None,
        "memories": [],
        "conversation_history": [],
    }


def _sanitize_memory_entry(raw: Any) -> Optional[Dict[str, str]]:
    """Validate a single memory record loaded from JSON."""
    if not isinstance(raw, dict):
        return None
    content = str(raw.get("content", "")).strip()
    if not content:
        return None
    category = str(raw.get("category", "fact")).strip().lower()
    if category not in VALID_CATEGORIES:
        category = "fact"
    created_at = str(raw.get("created_at", "")).strip() or _now_iso()
    updated_at = str(raw.get("updated_at", "")).strip() or created_at
    mem_id = str(raw.get("id", "")).strip() or f"mem_{uuid4().hex[:8]}"
    entry: Dict[str, str] = {
        "id": mem_id,
        "content": content,
        "category": category,
        "created_at": created_at,
        "updated_at": updated_at,
    }
    raw_user = raw.get("user")
    if isinstance(raw_user, str) and raw_user.strip():
        entry["user"] = " ".join(raw_user.strip().split())
    return entry


def _sanitize_summary_entry(raw: Any) -> Optional[Dict[str, str]]:
    """Validate a single conversation summary record loaded from JSON."""
    if not isinstance(raw, dict):
        return None
    summary = str(raw.get("summary", "")).strip()
    if not summary:
        return None
    timestamp = str(raw.get("timestamp", "")).strip() or _now_iso()
    conv_id = str(raw.get("id", "")).strip() or f"conv_{uuid4().hex[:8]}"
    return {
        "id": conv_id,
        "summary": summary,
        "timestamp": timestamp,
    }


def extract_explicit_user_info(text: str) -> Optional[Tuple[str, str]]:
    """Detect explicit high-signal user statements (name or preference).

    Returns (category, content) only for clear self-identification or preference
    statements so casual conversation sentences are never saved permanently.
    """
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return None

    name_patterns = (
        r"^(?:my name is|call me|i am called|you can call me)\s+([A-Za-z][A-Za-z\s'-]{0,40})[.!?]*$",
    )
    for pattern in name_patterns:
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            name = " ".join(match.group(1).strip().split())
            if name and len(name.split()) <= 3:
                return ("name", f"User's preferred name is {name}")

    pref_patterns = (
        r"^(?:i prefer|my favorite .+ is|i really like|i love)\s+.+$",
    )
    for pattern in pref_patterns:
        if re.match(pattern, cleaned, flags=re.IGNORECASE) and "?" not in cleaned:
            return ("preference", cleaned.rstrip(".!?"))

    return None


class EmmaMemory:
    """Manages EMMA's persistent local JSON memory store."""

    def __init__(self, file_path: Optional[Path] = None) -> None:
        self.file_path = Path(file_path) if file_path is not None else DEFAULT_MEMORY_FILE

    def _load_store(self) -> Dict[str, Any]:
        """Safely read the JSON file, handling missing, empty, or corrupted files."""
        if not self.file_path.exists():
            return _default_store()

        try:
            raw_text = self.file_path.read_text(encoding="utf-8")
        except OSError:
            return _default_store()

        if not raw_text.strip():
            return _default_store()

        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            return _default_store()

        if not isinstance(parsed, dict):
            return _default_store()

        store = _default_store()

        raw_name = parsed.get("preferred_name")
        if isinstance(raw_name, str) and raw_name.strip():
            store["preferred_name"] = raw_name.strip()

        raw_memories = parsed.get("memories")
        if isinstance(raw_memories, list):
            for item in raw_memories:
                clean_item = _sanitize_memory_entry(item)
                if clean_item is not None:
                    store["memories"].append(clean_item)

        raw_history = parsed.get("conversation_history")
        if isinstance(raw_history, list):
            for item in raw_history:
                clean_hist = _sanitize_summary_entry(item)
                if clean_hist is not None:
                    store["conversation_history"].append(clean_hist)

        return store

    def _write_store(self, store: Dict[str, Any]) -> None:
        """Persist the memory store to disk safely using a temporary file."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.file_path.with_suffix(".json.tmp")
        temp_path.write_text(
            json.dumps(store, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temp_path, self.file_path)

    def get_preferred_name(self) -> Optional[str]:
        """Return the user's stored preferred name, if known."""
        store = self._load_store()
        return store.get("preferred_name")

    def set_preferred_name(self, name: str) -> Optional[str]:
        """Store or update the user's preferred name locally."""
        cleaned = " ".join(name.strip().split()).strip(".!?")
        if not cleaned:
            return None
        store = self._load_store()
        store["preferred_name"] = cleaned
        self._write_store(store)
        return cleaned

    def save_memory(
        self,
        content: str,
        category: str = "fact",
        allow_trivial: bool = False,
        user_name: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Save a new memory item with a timestamp, preventing duplicates.

        Returns the saved (or existing duplicate) memory dictionary, or None
        if the content is empty or trivial chatter.
        """
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            return None

        normalized = _normalize_text(cleaned)
        if not normalized:
            return None
        if not allow_trivial and normalized in _TRIVIAL_PHRASES:
            return None

        clean_category = category.strip().lower()
        if clean_category not in VALID_CATEGORIES:
            clean_category = "fact"

        clean_user = " ".join(str(user_name).strip().split()) if user_name else ""
        if clean_user.lower() == "unknown":
            clean_user = ""

        store = self._load_store()

        # Check for duplicates before adding.
        for existing in store["memories"]:
            if _normalize_text(existing["content"]) == normalized and (
                (existing.get("user") or "").lower() == clean_user.lower()
            ):
                result = dict(existing)
                result["duplicate"] = True
                return result

        # Update preferred_name when saving a name memory.
        if clean_category == "name":
            name_match = re.search(
                r"(?:preferred name is|my name is|call me)\s+(.+)$",
                cleaned,
                flags=re.IGNORECASE,
            )
            extracted_name = (
                name_match.group(1).strip().strip(".!?") if name_match else cleaned
            )
            if extracted_name:
                store["preferred_name"] = extracted_name

        now = _now_iso()
        entry: Dict[str, str] = {
            "id": f"mem_{uuid4().hex[:8]}",
            "content": cleaned,
            "category": clean_category,
            "created_at": now,
            "updated_at": now,
        }
        if clean_user:
            entry["user"] = clean_user
        store["memories"].append(entry)
        self._write_store(store)

        result = dict(entry)
        result["duplicate"] = False
        return result

    def retrieve_memories(
        self,
        category: Optional[str] = None,
        limit: Optional[int] = None,
        user_name: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Return saved memories, optionally filtered by category, user, or limit."""
        store = self._load_store()
        memories: List[Dict[str, str]] = list(store["memories"])

        if category is not None:
            target = category.strip().lower()
            memories = [m for m in memories if m["category"] == target]

        if user_name is not None:
            target_user = " ".join(str(user_name).strip().split()).lower()
            memories = [
                m for m in memories if (m.get("user") or "").lower() == target_user
            ]

        if limit is not None and limit >= 0:
            memories = memories[-limit:] if limit > 0 else []

        return memories

    def search_memory(
        self,
        query: str,
        limit: int = 5,
        user_name: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """Find local memories relevant to the given query text (prioritizing active user)."""
        cleaned = query.strip()
        if not cleaned or limit <= 0:
            return []

        store = self._load_store()
        memories: List[Dict[str, str]] = store["memories"]
        if not memories:
            return []

        norm_query = _normalize_text(cleaned)
        query_tokens = set(_tokenize(cleaned))
        target_user = " ".join(str(user_name).strip().split()).lower() if user_name else ""

        scored: List[Tuple[int, int, Dict[str, str]]] = []
        for idx, item in enumerate(memories):
            content_norm = _normalize_text(item["content"])
            content_tokens = set(_tokenize(item["content"]))
            item_user = (item.get("user") or "").lower()

            score = 0
            if norm_query and norm_query in content_norm:
                score += 10
            if query_tokens:
                overlap = query_tokens & content_tokens
                score += len(overlap) * 3
                # Partial prefix/substring match for plurals or stems.
                for q_tok in query_tokens:
                    if len(q_tok) >= 4 and any(
                        q_tok in c_tok or c_tok in q_tok for c_tok in content_tokens
                    ):
                        score += 1

            if target_user and (
                item_user == target_user or target_user in content_norm
            ):
                score += 4

            if score > 0:
                scored.append((score, idx, item))

        scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [dict(row[2]) for row in scored[:limit]]

    def update_memory(
        self,
        identifier_or_query: str,
        new_content: str,
        category: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """Update an existing memory by ID or matching content/query."""
        target = identifier_or_query.strip()
        cleaned_new = " ".join(new_content.strip().split())
        if not target or not cleaned_new:
            return None

        store = self._load_store()
        memories: List[Dict[str, str]] = store["memories"]

        match_index = self._find_memory_index(memories, target)
        if match_index is None:
            return None

        new_norm = _normalize_text(cleaned_new)
        for idx, existing in enumerate(memories):
            if idx != match_index and _normalize_text(existing["content"]) == new_norm:
                # Prevent creating a duplicate of another existing memory.
                return None

        memories[match_index]["content"] = cleaned_new
        if category is not None:
            clean_cat = category.strip().lower()
            if clean_cat in VALID_CATEGORIES:
                memories[match_index]["category"] = clean_cat
        memories[match_index]["updated_at"] = _now_iso()

        self._write_store(store)
        return dict(memories[match_index])

    def delete_memory(self, identifier_or_query: str) -> List[Dict[str, str]]:
        """Delete a memory by ID or matching text/keywords. Returns deleted items."""
        target = identifier_or_query.strip()
        if not target:
            return []

        store = self._load_store()
        memories: List[Dict[str, str]] = store["memories"]
        if not memories:
            return []

        # 1. Exact ID match.
        for idx, item in enumerate(memories):
            if item["id"] == target:
                removed = memories.pop(idx)
                self._sync_preferred_name_after_delete(store, [removed])
                self._write_store(store)
                return [removed]

        # 2. Normalized exact or substring match.
        target_norm = _normalize_text(target)
        remaining: List[Dict[str, str]] = []
        deleted: List[Dict[str, str]] = []
        for item in memories:
            item_norm = _normalize_text(item["content"])
            if target_norm and (target_norm == item_norm or target_norm in item_norm):
                deleted.append(item)
            else:
                remaining.append(item)

        # 3. Fallback to token match if no direct substring matched.
        if not deleted:
            target_tokens = set(_tokenize(target))
            if target_tokens:
                best_idx = None
                best_score = 0
                for idx, item in enumerate(memories):
                    overlap = len(target_tokens & set(_tokenize(item["content"])))
                    if overlap > best_score:
                        best_score = overlap
                        best_idx = idx
                if best_idx is not None and best_score > 0:
                    removed = memories.pop(best_idx)
                    deleted = [removed]
                    remaining = memories

        if not deleted:
            return []

        store["memories"] = remaining
        self._sync_preferred_name_after_delete(store, deleted)
        self._write_store(store)
        return deleted

    def clear_all_memories(self) -> None:
        """Delete all saved memories, preferred name, and conversation summaries."""
        self._write_store(_default_store())

    def save_conversation_summary(self, summary: str) -> Optional[Dict[str, str]]:
        """Save a concise local conversation summary with a timestamp."""
        cleaned = " ".join(summary.strip().split())
        if not cleaned:
            return None

        store = self._load_store()
        entry = {
            "id": f"conv_{uuid4().hex[:8]}",
            "summary": cleaned,
            "timestamp": _now_iso(),
        }
        store["conversation_history"].append(entry)
        if len(store["conversation_history"]) > MAX_CONVERSATION_SUMMARIES:
            store["conversation_history"] = store["conversation_history"][
                -MAX_CONVERSATION_SUMMARIES:
            ]
        self._write_store(store)
        return dict(entry)

    def get_conversation_history(self, limit: int = 10) -> List[Dict[str, str]]:
        """Return recent saved conversation summaries from local storage."""
        store = self._load_store()
        history: List[Dict[str, str]] = list(store["conversation_history"])
        if limit <= 0:
            return []
        return history[-limit:]

    @staticmethod
    def _find_memory_index(memories: List[Dict[str, str]], target: str) -> Optional[int]:
        """Locate a memory index by exact ID, normalized text, or keyword match."""
        for idx, item in enumerate(memories):
            if item["id"] == target:
                return idx

        target_norm = _normalize_text(target)
        for idx, item in enumerate(memories):
            if _normalize_text(item["content"]) == target_norm:
                return idx

        for idx, item in enumerate(memories):
            if target_norm and target_norm in _normalize_text(item["content"]):
                return idx

        return None

    @staticmethod
    def _sync_preferred_name_after_delete(
        store: Dict[str, Any], deleted: List[Dict[str, str]]
    ) -> None:
        """Clear preferred_name if a name memory was deleted and none remain."""
        if any(item.get("category") == "name" for item in deleted):
            remaining_names = [
                item for item in store["memories"] if item.get("category") == "name"
            ]
            if not remaining_names:
                store["preferred_name"] = None


# ---------------------------------------------------------------------------
# Module-level convenience functions (matching Phase 4 public API)
# ---------------------------------------------------------------------------


def save_memory(
    content: str,
    category: str = "fact",
    file_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Save a memory entry to `memory/emma_memory.json` (or `file_path`)."""
    return EmmaMemory(file_path=file_path).save_memory(content=content, category=category)


def retrieve_memories(
    category: Optional[str] = None,
    limit: Optional[int] = None,
    file_path: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Retrieve saved memories from local storage."""
    return EmmaMemory(file_path=file_path).retrieve_memories(
        category=category, limit=limit
    )


def search_memory(
    query: str,
    limit: int = 5,
    file_path: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Search local memories matching `query`."""
    return EmmaMemory(file_path=file_path).search_memory(query=query, limit=limit)


def update_memory(
    identifier_or_query: str,
    new_content: str,
    category: Optional[str] = None,
    file_path: Optional[Path] = None,
) -> Optional[Dict[str, str]]:
    """Update an existing memory in local storage."""
    return EmmaMemory(file_path=file_path).update_memory(
        identifier_or_query=identifier_or_query,
        new_content=new_content,
        category=category,
    )


def delete_memory(
    identifier_or_query: str,
    file_path: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Delete matching memory entries from local storage."""
    return EmmaMemory(file_path=file_path).delete_memory(
        identifier_or_query=identifier_or_query
    )


def clear_all_memories(file_path: Optional[Path] = None) -> None:
    """Clear all locally stored memories."""
    EmmaMemory(file_path=file_path).clear_all_memories()


def get_conversation_history(
    limit: int = 10,
    file_path: Optional[Path] = None,
) -> List[Dict[str, str]]:
    """Return recent conversation summaries from local storage."""
    return EmmaMemory(file_path=file_path).get_conversation_history(limit=limit)
