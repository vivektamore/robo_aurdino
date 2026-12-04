"""Unit tests for Phase 4 local memory system (`memory/emma_memory.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from memory.emma_memory import (
    DEFAULT_MEMORY_FILE,
    EmmaMemory,
    clear_all_memories,
    delete_memory,
    extract_explicit_user_info,
    get_conversation_history,
    retrieve_memories,
    save_memory,
    search_memory,
    update_memory,
)


def test_default_memory_file_location() -> None:
    assert DEFAULT_MEMORY_FILE.name == "emma_memory.json"
    assert DEFAULT_MEMORY_FILE.parent.name == "memory"


def test_save_retrieve_and_timestamps(tmp_path: Path) -> None:
    mem_file = tmp_path / "emma_memory.json"

    saved = save_memory("User prefers dark mode", category="preference", file_path=mem_file)
    assert saved is not None
    assert saved["duplicate"] is False
    assert saved["category"] == "preference"
    assert saved["created_at"]
    assert saved["updated_at"]
    assert mem_file.exists()

    all_items = retrieve_memories(file_path=mem_file)
    assert len(all_items) == 1
    assert all_items[0]["content"] == "User prefers dark mode"


def test_prevents_duplicate_memories(tmp_path: Path) -> None:
    mem_file = tmp_path / "emma_memory.json"

    first = save_memory("I like robotics.", category="preference", file_path=mem_file)
    second = save_memory("  i like robotics  ", category="preference", file_path=mem_file)

    assert first is not None and first["duplicate"] is False
    assert second is not None and second["duplicate"] is True
    assert len(retrieve_memories(file_path=mem_file)) == 1


def test_avoids_saving_casual_or_trivial_sentences(tmp_path: Path) -> None:
    mem_file = tmp_path / "emma_memory.json"

    assert save_memory("hello", file_path=mem_file) is None
    assert save_memory("   ", file_path=mem_file) is None
    assert extract_explicit_user_info("How is the weather today?") is None
    assert extract_explicit_user_info("Tell me a joke about robots.") is None
    assert retrieve_memories(file_path=mem_file) == []

    extracted_name = extract_explicit_user_info("My name is Vivek")
    assert extracted_name == ("name", "User's preferred name is Vivek")

    extracted_pref = extract_explicit_user_info("I prefer short answers.")
    assert extracted_pref == ("preference", "I prefer short answers")


def test_search_update_delete_and_clear(tmp_path: Path) -> None:
    mem_file = tmp_path / "emma_memory.json"

    mem1 = save_memory("User's favorite color is blue", category="preference", file_path=mem_file)
    mem2 = save_memory("User's preferred name is Vivek", category="name", file_path=mem_file)
    assert mem1 is not None and mem2 is not None

    matches = search_memory("favorite color", file_path=mem_file)
    assert len(matches) >= 1
    assert matches[0]["id"] == mem1["id"]

    updated = update_memory(mem1["id"], "User's favorite color is green", file_path=mem_file)
    assert updated is not None
    assert updated["content"] == "User's favorite color is green"

    deleted = delete_memory("green", file_path=mem_file)
    assert len(deleted) == 1
    assert len(retrieve_memories(file_path=mem_file)) == 1

    clear_all_memories(file_path=mem_file)
    assert retrieve_memories(file_path=mem_file) == []
    assert EmmaMemory(file_path=mem_file).get_preferred_name() is None


def test_conversation_history_summaries(tmp_path: Path) -> None:
    mem_file = tmp_path / "emma_memory.json"
    mem = EmmaMemory(file_path=mem_file)

    entry = mem.save_conversation_summary("Discussed testing EMMA memory module.")
    assert entry is not None
    assert entry["timestamp"]

    history = get_conversation_history(file_path=mem_file)
    assert len(history) == 1
    assert history[0]["summary"] == "Discussed testing EMMA memory module."


def test_handles_missing_empty_and_corrupted_json(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing.json"
    assert retrieve_memories(file_path=missing_file) == []

    empty_file = tmp_path / "empty.json"
    empty_file.write_text("", encoding="utf-8")
    assert retrieve_memories(file_path=empty_file) == []

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not valid json!!!", encoding="utf-8")
    assert retrieve_memories(file_path=corrupt_file) == []

    wrong_type_file = tmp_path / "list.json"
    wrong_type_file.write_text(json.dumps(["unexpected", "list"]), encoding="utf-8")
    assert retrieve_memories(file_path=wrong_type_file) == []

    # Writing after corruption should cleanly recover the file.
    saved = save_memory("Recovered memory", file_path=corrupt_file)
    assert saved is not None
    assert len(retrieve_memories(file_path=corrupt_file)) == 1
