"""EMMA's AI conversation module powered by the OpenAI API.

Phase 3: Connects safely to OpenAI using credentials loaded from `.env`
via `config.settings`, maintains in-session dialogue context, and provides
clear, beginner-friendly error handling for missing keys and network issues.

Phase 4: Integrates local persistent memory retrieval and explicit memory
commands ("remember this", "what do you remember about me", "forget this",
"clear all memories" with confirmation) without sending the memory file
to external services.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from config.settings import EmmaSettings, load_settings
from memory.emma_memory import (
    EmmaMemory,
    _normalize_text,
    extract_explicit_user_info,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are EMMA, a friendly, helpful AI humanoid robot assistant running on "
    "a Windows PC. Keep your spoken responses concise, clear, and conversational "
    "(1-3 sentences unless the user asks for details)."
)

_YES_RESPONSES = {
    "yes",
    "yes please",
    "confirm",
    "confirm clear",
    "sure",
    "ok",
    "okay",
    "do it",
    "yes clear all memories",
}

_NO_RESPONSES = {
    "no",
    "nope",
    "cancel",
    "stop",
    "never mind",
    "nevermind",
    "dont",
    "don't",
}


class EmmaBrainError(Exception):
    """Base exception for errors in EMMA's AI brain."""


class EmmaBrainConfigError(EmmaBrainError):
    """Raised when the OpenAI API key or configuration is missing/invalid."""


class EmmaBrainConnectionError(EmmaBrainError):
    """Raised when OpenAI cannot be reached due to network or timeout issues."""


class EmmaBrainAPIError(EmmaBrainError):
    """Raised when the OpenAI API returns an authentication, quota, or server error."""


class EmmaBrain:
    """Manages conversational AI requests and local memory context."""

    def __init__(
        self,
        settings: Optional[EmmaSettings] = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 10,
        client: Optional[Any] = None,
        memory: Optional[EmmaMemory] = None,
    ) -> None:
        self.settings = settings if settings is not None else load_settings()
        self.system_prompt = system_prompt
        self.max_history_turns = max(1, max_history_turns)
        self.memory = memory if memory is not None else EmmaMemory()
        self._history: List[ChatCompletionMessageParam] = []
        self._pending_clear_confirmation: bool = False
        self._active_user_name: Optional[str] = None

        if client is not None:
            self._client = client
        else:
            if not self.settings.has_openai_api_key():
                raise EmmaBrainConfigError(
                    "OpenAI API key is missing or still set to the placeholder value. "
                    "Copy '.env.example' to '.env' and set OPENAI_API_KEY."
                )
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=float(self.settings.openai_timeout_seconds),
            )

    def reset_history(self) -> None:
        """Clear the current in-session conversation history."""
        self._history.clear()

    def set_active_user(self, name: Optional[str]) -> None:
        """Track the currently recognized person in front of EMMA."""
        clean = " ".join(str(name).strip().split()) if name else ""
        self._active_user_name = clean if clean and clean.lower() != "unknown" else None

    def _build_system_prompt_with_memory(self, user_text: str) -> str:
        """Attach only relevant local memory snippets to the system prompt."""
        context_lines: List[str] = []

        if self._active_user_name:
            context_lines.append(
                f"- Person currently in front of EMMA: {self._active_user_name}"
            )
            user_memories = self.memory.retrieve_memories(
                limit=3, user_name=self._active_user_name
            )
            for item in user_memories:
                line = f"- [{item['category']} for {self._active_user_name}] {item['content']}"
                if line not in context_lines:
                    context_lines.append(line)

        preferred_name = self.memory.get_preferred_name()
        if preferred_name:
            context_lines.append(f"- User's preferred name: {preferred_name}")

        relevant = self.memory.search_memory(
            user_text, limit=5, user_name=self._active_user_name
        )
        for item in relevant:
            owner = item.get("user")
            prefix = f"{item['category']} ({owner})" if owner else item["category"]
            line = f"- [{prefix}] {item['content']}"
            if line not in context_lines:
                context_lines.append(line)

        if not context_lines:
            return self.system_prompt

        memory_block = "\n".join(context_lines)
        return (
            f"{self.system_prompt}\n\n"
            "Relevant local memories about the user (use naturally when helpful):\n"
            f"{memory_block}"
        )

    def _build_messages(self, user_text: str) -> List[ChatCompletionMessageParam]:
        system_msg: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": self._build_system_prompt_with_memory(user_text),
        }
        user_msg: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": user_text,
        }
        messages: List[ChatCompletionMessageParam] = [system_msg]
        messages.extend(self._history)
        messages.append(user_msg)
        return messages

    def _record_turn(self, user_text: str, assistant_text: str) -> None:
        user_msg: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": user_text,
        }
        assistant_msg: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "content": assistant_text,
        }
        self._history.append(user_msg)
        self._history.append(assistant_msg)
        max_messages = self.max_history_turns * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

    def handle_memory_command(self, user_text: str) -> Optional[str]:
        """Handle explicit local memory commands; return reply or None if normal chat."""
        cleaned = " ".join(user_text.strip().split())
        if not cleaned:
            return None

        # 1. Handle pending confirmation for clearing all memories.
        if self._pending_clear_confirmation:
            self._pending_clear_confirmation = False
            normalized = _normalize_text(cleaned)
            if normalized in _YES_RESPONSES:
                self.memory.clear_all_memories()
                return "All saved memories have been cleared."
            if normalized in _NO_RESPONSES:
                return "Okay, I kept your memories safe."
            return "Clear-all request cancelled. Your memories were not deleted."

        # 2. "Emma, clear all memories."
        if re.match(
            r"^(?:emma[,\s]+)?(?:please\s+)?clear\s+all\s+memories[.!?]*$",
            cleaned,
            flags=re.IGNORECASE,
        ):
            self._pending_clear_confirmation = True
            return (
                "Are you sure you want to delete all saved memories? "
                "Say or type 'yes' to confirm, or 'no' to cancel."
            )

        # 3. "Emma, what do you remember about me?"
        if re.match(
            r"^(?:emma[,\s]+)?what\s+do\s+you\s+remember(?:\s+about\s+me)?[?.!]*$",
            cleaned,
            flags=re.IGNORECASE,
        ):
            return self._format_memory_summary()

        # 4. "Emma, remember this..."
        remember_match = re.match(
            r"^(?:emma[,\s]+)?remember\s+(?:this|that)\b[:\s-]*(.*)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if remember_match:
            fact = remember_match.group(1).strip()
            if not fact:
                return "What would you like me to remember?"

            extracted = extract_explicit_user_info(fact)
            category = extracted[0] if extracted is not None else "fact"
            content_to_save = extracted[1] if extracted is not None else fact
            saved = self.memory.save_memory(
                content_to_save,
                category=category,
                user_name=self._active_user_name,
            )
            if saved is None:
                return "I could not save that as a memory."
            if saved.get("duplicate"):
                return f"I already remember that: {saved['content']}."
            return f"Got it! I will remember: {saved['content']}."

        # 5. "Emma, forget this..."
        forget_match = re.match(
            r"^(?:emma[,\s]+)?forget\s+(?:this|that)\b[:\s-]*(.*)$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if forget_match:
            target = forget_match.group(1).strip()
            if not target:
                return "What would you like me to forget?"

            deleted = self.memory.delete_memory(target)
            if not deleted:
                return "I couldn't find any saved memory matching that."
            if len(deleted) == 1:
                return f"Okay, I forgot: {deleted[0]['content']}."
            return f"Okay, I forgot {len(deleted)} matching memories."

        return None

    def _format_memory_summary(self) -> str:
        """Create a spoken-friendly summary of what EMMA currently remembers."""
        preferred_name = self.memory.get_preferred_name()
        memories = (
            self.memory.retrieve_memories(user_name=self._active_user_name)
            if self._active_user_name
            else []
        )
        if not memories:
            memories = self.memory.retrieve_memories()

        if not preferred_name and not memories and not self._active_user_name:
            return "I don't have any saved memories about you yet."

        parts: List[str] = []
        if self._active_user_name:
            parts.append(f"I am currently speaking with {self._active_user_name}.")
        if preferred_name:
            parts.append(f"Your preferred name is {preferred_name}.")

        if memories:
            listed = "; ".join(item["content"] for item in memories[-5:])
            if len(memories) > 5:
                parts.append(
                    f"Here are your 5 most recent memories (out of {len(memories)}): {listed}."
                )
            else:
                parts.append(f"Here is what I remember: {listed}.")

        return " ".join(parts)

    def save_session_summary(self) -> Optional[Dict[str, str]]:
        """Save a brief local summary of the current session without external calls."""
        user_turns = [
            str(msg["content"]).strip()
            for msg in self._history
            if msg.get("role") == "user" and str(msg.get("content", "")).strip()
        ]
        if not user_turns:
            return None

        topics = "; ".join(user_turns[-3:])
        if len(topics) > 200:
            topics = f"{topics[:197]}..."
        summary = f"Session with {len(user_turns)} user turn(s). Topics: {topics}"
        return self.memory.save_conversation_summary(summary)

    def ask(self, user_text: str) -> str:
        """Send user text to OpenAI (or local memory handler) and return EMMA's reply."""
        cleaned = user_text.strip()
        if not cleaned:
            raise ValueError("Cannot send an empty message to EMMA's brain.")

        command_reply = self.handle_memory_command(cleaned)
        if command_reply is not None:
            return command_reply

        # Save only explicit high-signal profile/preference statements locally.
        explicit_info = extract_explicit_user_info(cleaned)
        if explicit_info is not None:
            self.memory.save_memory(
                explicit_info[1],
                category=explicit_info[0],
                user_name=self._active_user_name,
            )

        messages = self._build_messages(cleaned)

        try:
            response = self._client.chat.completions.create(
                model=self.settings.openai_model,
                messages=messages,
            )
        except AuthenticationError as exc:
            raise EmmaBrainAPIError(
                "OpenAI rejected the API key. Check OPENAI_API_KEY in your '.env' file."
            ) from exc
        except RateLimitError as exc:
            raise EmmaBrainAPIError(
                "OpenAI rate limit or quota reached. Please check your account billing/limits."
            ) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise EmmaBrainConnectionError(
                "Could not reach OpenAI. Please check your internet connection and try again."
            ) from exc
        except APIError as exc:
            raise EmmaBrainAPIError(
                f"OpenAI returned an API error ({exc.__class__.__name__})."
            ) from exc
        except Exception as exc:
            raise EmmaBrainConnectionError(
                f"Unexpected error communicating with OpenAI: {exc.__class__.__name__}."
            ) from exc

        choices = getattr(response, "choices", None)
        if not choices:
            raise EmmaBrainAPIError("OpenAI returned an empty response with no choices.")

        content = getattr(choices[0].message, "content", None)
        reply = content.strip() if isinstance(content, str) else ""
        if not reply:
            raise EmmaBrainAPIError("OpenAI returned a blank reply.")

        self._record_turn(cleaned, reply)
        return reply
