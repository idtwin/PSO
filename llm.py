"""
llm.py — Streaming OpenAI-compatible LLM client, text sanitizer, and early sentence splitter.

Supports OpenRouter (default uncensored RP), Venice.ai (zero-retention uncensored RP),
and optional Google Gemini (SFW modes + free memory summarization).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator

from openai import AsyncOpenAI

from config import AppConfig, PROVIDER_PRESETS
from persona import build_memory_extraction_messages

# Exact non-verbal sound tags supported by Chatterbox TTS Turbo.
# Any other [bracketed] text from an LLM will be stripped cleanly before TTS.
ALLOWED_CHATTERBOX_TAGS = frozenset(
    {
        "laugh",
        "chuckle",
        "sigh",
        "cough",
        "clear throat",
        "gasp",
        "sniff",
        "groan",
        "shush",
    }
)

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
_ACTION_RE = re.compile(r"\*[^*]+\*|\([^)]*\)")
_LABEL_PREFIX_RE = re.compile(
    r"^(?:Assistant|Companion|AI|Her|Woman)\s*:\s*",
    flags=re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Human-readable error raised when an LLM call fails or lacks a key."""


def normalize_spoken_text(text: str, persona_name: str = "") -> str:
    """
    Sanitize LLM output for crisp spoken TTS playback.

    - Strips <think>...</think> reasoning blocks, *stage actions*, (asides), and markdown.
    - Strips leading speaker prefixes like "Luna:" or "Assistant:".
    - Preserves ONLY valid Chatterbox Turbo tags ([laugh], [sigh], etc.).
    """
    if not text:
        return ""

    clean = _THINK_RE.sub("", text)
    clean = _ACTION_RE.sub("", clean)
    clean = clean.replace("**", "").replace("__", "").replace("`", "")
    clean = clean.replace('"', "").replace("“", "").replace("”", "")

    if persona_name:
        escaped = re.escape(persona_name.strip())
        clean = re.sub(rf"^{escaped}\s*:\s*", "", clean, flags=re.IGNORECASE)
    clean = _LABEL_PREFIX_RE.sub("", clean)

    def _filter_tag(match: re.Match[str]) -> str:
        inner = match.group(1).strip().lower()
        if inner in ALLOWED_CHATTERBOX_TAGS:
            return f"[{inner}]"
        return ""

    clean = _BRACKET_RE.sub(_filter_tag, clean)
    clean = re.sub(r"\.{4,}", "...", clean)
    clean = re.sub(r"!{2,}", "!", clean)
    clean = re.sub(r"\?{2,}", "?", clean)
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip()


class SentenceSplitter:
    """
    Incremental clause/sentence splitter for low-latency TTS streaming.

    Splits the very first clause early (at .?! >= 12 chars or pause punctuation >= 40 chars)
    so the companion starts speaking quickly, then splits subsequent sentences cleanly.
    Never splits inside an open `[tag]`.
    """

    _SENTENCE_END = re.compile(r"[.?!]+(?:\s+|$)")
    _CLAUSE_PAUSE = re.compile(r"(?:[,;—–]+|\.{3})\s+")

    def __init__(self) -> None:
        self._buffer = ""
        self._first_emitted = False

    def _is_inside_bracket(self, pos: int) -> bool:
        prefix = self._buffer[:pos]
        return prefix.count("[") > prefix.count("]")

    def _find_split(self, pattern: re.Pattern[str], min_chars: int) -> int | None:
        search_pos = 0
        while True:
            match = pattern.search(self._buffer, search_pos)
            if not match:
                return None
            end_idx = match.end()
            candidate = self._buffer[:end_idx].strip()
            if len(candidate) >= min_chars and not self._is_inside_bracket(end_idx):
                return end_idx
            search_pos = end_idx

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buffer += delta
        ready: list[str] = []

        while True:
            # Don't cut if the buffer currently ends inside a partial `<think>` block.
            lower_buf = self._buffer.lower()
            if "<think>" in lower_buf and "</think>" not in lower_buf:
                break

            min_sentence = 12 if not self._first_emitted else 16
            split_idx = self._find_split(self._SENTENCE_END, min_sentence)

            if split_idx is None and not self._first_emitted and len(self._buffer) >= 40:
                split_idx = self._find_split(self._CLAUSE_PAUSE, 24)

            if split_idx is None:
                break

            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if chunk:
                ready.append(chunk)
                self._first_emitted = True

        return ready

    def flush(self) -> list[str]:
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._first_emitted = True
            return [tail]
        return []


class LLMClient:
    """Async OpenAI-compatible client supporting local Ollama, OpenRouter, Venice.ai, and Gemini."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._clients: dict[str, AsyncOpenAI] = {}

    def is_configured(self, provider: str) -> bool:
        preset = PROVIDER_PRESETS.get(provider)
        if preset and not preset.get("requires_api_key", True):
            return True
        return bool(self.config.provider_api_key(provider))

    def _get_client(self, provider: str) -> tuple[AsyncOpenAI, dict[str, Any]]:
        if provider not in PROVIDER_PRESETS:
            raise LLMError(f"Unknown LLM provider '{provider}'.")

        preset = PROVIDER_PRESETS[provider]
        requires_key = bool(preset.get("requires_api_key", True))
        api_key = self.config.provider_api_key(provider)
        if requires_key and not api_key:
            env_name = preset["env_key"]
            raise LLMError(
                f"No API key configured for {preset['label']}. "
                f"Add `{env_name}` in Colab Secrets (or switch to Local Colab GPU / Ollama in Persona settings)."
            )

        base_url = self.config.ollama_base_url if provider == "ollama" else preset["base_url"]
        if provider not in self._clients:
            extra_headers = {}
            if provider == "openrouter":
                extra_headers = {
                    "HTTP-Referer": "https://github.com/idtwin/PSO",
                    "X-Title": "AI Voice Companion",
                }
            self._clients[provider] = AsyncOpenAI(
                api_key=api_key or "ollama",
                base_url=base_url,
                default_headers=extra_headers or None,
                timeout=90.0 if provider == "ollama" else 45.0,
            )

        return self._clients[provider], preset

    def _resolve_provider_and_model(self, settings: dict[str, Any]) -> tuple[str, str]:
        provider = str(settings.get("llm_provider") or "ollama").lower()
        if provider not in PROVIDER_PRESETS:
            provider = "ollama"
        model = str(settings.get("llm_model") or "").strip()
        if not model:
            model = self.config.ollama_model if provider == "ollama" else PROVIDER_PRESETS[provider]["default_model"]
        return provider, model

    async def stream_reply(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
        max_tokens: int = 150,
        temperature: float = 0.88,
    ) -> AsyncIterator[str]:
        """Yield streamed token deltas, stopping immediately on `cancel_event`."""
        provider, model = self._resolve_provider_and_model(settings)
        client, preset = self._get_client(provider)

        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            emitted_any = False
            async for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    break
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                text_piece = getattr(delta_obj, "content", None)
                if text_piece:
                    emitted_any = True
                    yield text_piece

            if (
                not emitted_any
                and (cancel_event is None or not cancel_event.is_set())
                and not preset["supports_unfiltered"]
            ):
                raise LLMError(
                    "Gemini returned an empty response (likely blocked by safety filters). "
                    "Switch to OpenRouter or Venice.ai in Persona settings for SPICY/UNFILTERED."
                )
        except LLMError:
            raise
        except Exception as exc:
            if provider == "ollama":
                raise LLMError(
                    f"Could not reach local Ollama server at {self.config.ollama_base_url}. "
                    f"Make sure Colab Cell 4 started Ollama and pulled '{model}'. ({exc})"
                ) from exc
            raise LLMError(f"{preset['label']} error ({model}): {exc}") from exc

    async def complete_once(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        max_tokens: int = 160,
        temperature: float = 0.85,
    ) -> str:
        """Run a non-streaming completion call."""
        provider, model = self._resolve_provider_and_model(settings)
        client, preset = self._get_client(provider)
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
            )
            content = resp.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            if provider == "ollama":
                raise LLMError(
                    f"Could not reach local Ollama server at {self.config.ollama_base_url}. "
                    f"Make sure Colab Cell 4 started Ollama and pulled '{model}'. ({exc})"
                ) from exc
            raise LLMError(f"{preset['label']} error ({model}): {exc}") from exc

    async def summarize_memory(
        self,
        current_memory: dict[str, Any],
        recent_turns: list[dict[str, Any]],
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Ask the LLM to extract durable facts and merge them into `current_memory`.

        If parsing fails or the call errors, safely preserves `current_memory` without losing data.
        """
        if not recent_turns:
            return current_memory

        messages = build_memory_extraction_messages(current_memory, recent_turns)
        raw = await self.complete_once(
            messages=messages,
            settings=settings,
            max_tokens=500,
            temperature=0.2,
        )

        # Strip markdown fences like ```json ... ``` if the model wrapped the payload.
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return current_memory

        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return current_memory

        if not isinstance(parsed, dict):
            return current_memory

        merged = dict(current_memory)
        if isinstance(parsed.get("user_name"), str) and parsed["user_name"].strip():
            merged["user_name"] = parsed["user_name"].strip()
        if isinstance(parsed.get("last_session_summary"), str) and parsed["last_session_summary"].strip():
            merged["last_session_summary"] = parsed["last_session_summary"].strip()

        list_keys = (
            "preferences",
            "inside_jokes",
            "emotional_notes",
            "relationship_milestones",
            "ongoing_threads",
        )
        for key in list_keys:
            existing = list(merged.get(key) or [])
            incoming = parsed.get(key)
            if isinstance(incoming, list):
                seen = {str(x).strip().lower() for x in existing}
                for item in incoming:
                    text = str(item).strip()
                    if text and text.lower() not in seen:
                        seen.add(text.lower())
                        existing.append(text)
            merged[key] = existing[-25:]

        return merged
