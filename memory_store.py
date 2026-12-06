"""
memory_store.py — Thread-safe, crash-safe Google Drive persistence.

Stores all persistent companion data under `/MyDrive/AI_Companion/` (or `./local_data`
when running outside Google Colab):
  - `chat_log.jsonl`: append-only per-turn transcript, flushed + fsynced after every turn
  - `memory.json`: structured relationship memory updated by background LLM summarization
  - `settings.json`: persona fields, voice selection, intensity, VAD, and provider choices
"""

from __future__ import annotations

import copy
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DEFAULT_SETTINGS, PROVIDER_PRESETS, build_default_settings

VALID_INTENSITIES = ("SWEET", "FLIRTY", "SPICY", "UNFILTERED")
VALID_CONNECTION_MODES = ("auto", "websocket", "daily")

DEFAULT_MEMORY: dict[str, Any] = {
    "user_name": "",
    "preferences": [],
    "inside_jokes": [],
    "emotional_notes": [],
    "relationship_milestones": [],
    "ongoing_threads": [],
    "last_session_summary": "",
    "updated_at": "",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    """Manages Drive-backed JSON / JSONL persistence with atomic writes."""

    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir)
        self.custom_voices_dir = self.data_dir / "custom_voices"
        self.voice_previews_dir = self.data_dir / "voice_previews"
        self.chat_log_path = self.data_dir / "chat_log.jsonl"
        self.memory_path = self.data_dir / "memory.json"
        self.settings_path = self.data_dir / "settings.json"
        self._lock = threading.RLock()
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.custom_voices_dir.mkdir(parents=True, exist_ok=True)
        self.voice_previews_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Low-level atomic file helpers (prevent partial writes on disconnects)
    # ------------------------------------------------------------------
    def _read_json(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def _write_json_atomic(self, path: Path, payload: dict[str, Any]) -> None:
        self.ensure_dirs()
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Some virtual filesystems do not support fsync; atomic replace still helps.
                pass
        os.replace(tmp_path, path)

    # ------------------------------------------------------------------
    # Settings persistence (`settings.json`)
    # ------------------------------------------------------------------
    def _sanitize_settings(self, candidate: dict[str, Any]) -> dict[str, Any]:
        merged = build_default_settings()
        for key, value in candidate.items():
            if key in merged and value is not None:
                merged[key] = value

        merged["persona_name"] = str(merged["persona_name"]).strip()[:60] or "Luna"
        merged["pet_name"] = str(merged["pet_name"]).strip()[:40] or "babe"
        merged["backstory"] = str(merged["backstory"]).strip()[:1200]
        merged["extra_instructions"] = str(merged["extra_instructions"]).strip()[:1600]
        merged["voice_id"] = str(merged["voice_id"]).strip() or "velvet"

        intensity = str(merged["intensity"]).strip().upper()
        merged["intensity"] = intensity if intensity in VALID_INTENSITIES else "FLIRTY"

        provider = str(merged["llm_provider"]).strip().lower()
        if provider not in PROVIDER_PRESETS:
            provider = DEFAULT_SETTINGS["llm_provider"]
        merged["llm_provider"] = provider

        model_id = str(merged["llm_model"]).strip()
        if not model_id:
            if provider == "ollama":
                model_id = os.environ.get("OLLAMA_MODEL", "").strip() or PROVIDER_PRESETS[provider]["default_model"]
            else:
                model_id = PROVIDER_PRESETS[provider]["default_model"]
        merged["llm_model"] = model_id

        try:
            vad_thr = float(merged["vad_threshold"])
        except (TypeError, ValueError):
            vad_thr = 0.55
        merged["vad_threshold"] = round(min(0.95, max(0.15, vad_thr)), 2)

        try:
            vad_ms = int(merged["vad_silence_ms"])
        except (TypeError, ValueError):
            vad_ms = 650
        merged["vad_silence_ms"] = min(2500, max(250, vad_ms))

        merged["push_to_talk"] = bool(merged["push_to_talk"])

        conn_mode = str(merged["connection_mode"]).strip().lower()
        merged["connection_mode"] = conn_mode if conn_mode in VALID_CONNECTION_MODES else "auto"

        return merged

    def load_settings(self) -> dict[str, Any]:
        with self._lock:
            stored = self._read_json(self.settings_path)
            if stored is None:
                clean = self._sanitize_settings({})
                self._write_json_atomic(self.settings_path, clean)
                return clean
            return self._sanitize_settings(stored)

    def save_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            current = self.load_settings()
            # If the provider changed without an explicit new model, switch to the provider's default model.
            if (
                "llm_provider" in updates
                and updates["llm_provider"] in PROVIDER_PRESETS
                and updates["llm_provider"] != current.get("llm_provider")
                and not updates.get("llm_model")
            ):
                updates = dict(updates)
                new_prov = updates["llm_provider"]
                if new_prov == "ollama":
                    updates["llm_model"] = (
                        os.environ.get("OLLAMA_MODEL", "").strip()
                        or PROVIDER_PRESETS["ollama"]["default_model"]
                    )
                else:
                    updates["llm_model"] = PROVIDER_PRESETS[new_prov]["default_model"]

            current.update(updates)
            clean = self._sanitize_settings(current)
            self._write_json_atomic(self.settings_path, clean)
            return clean

    # ------------------------------------------------------------------
    # Structured memory persistence (`memory.json`)
    # ------------------------------------------------------------------
    def _sanitize_memory(self, candidate: dict[str, Any]) -> dict[str, Any]:
        merged = copy.deepcopy(DEFAULT_MEMORY)
        list_fields = (
            "preferences",
            "inside_jokes",
            "emotional_notes",
            "relationship_milestones",
            "ongoing_threads",
        )
        merged["user_name"] = str(candidate.get("user_name", "") or "").strip()[:80]
        merged["last_session_summary"] = str(candidate.get("last_session_summary", "") or "").strip()[:1200]

        for field in list_fields:
            raw_list = candidate.get(field, [])
            if isinstance(raw_list, str):
                raw_list = [x.strip() for x in raw_list.splitlines() if x.strip()]
            elif not isinstance(raw_list, list):
                raw_list = []

            deduped: list[str] = []
            seen: set[str] = set()
            for item in raw_list:
                text = str(item).strip()
                if text and text.lower() not in seen:
                    seen.add(text.lower())
                    deduped.append(text[:240])
                if len(deduped) >= 25:
                    break
            merged[field] = deduped

        merged["updated_at"] = str(candidate.get("updated_at") or _utc_now_iso())
        return merged

    def load_memory(self) -> dict[str, Any]:
        with self._lock:
            stored = self._read_json(self.memory_path)
            if stored is None:
                fresh = self._sanitize_memory({})
                self._write_json_atomic(self.memory_path, fresh)
                return fresh
            return self._sanitize_memory(stored)

    def save_memory(self, memory: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            payload = dict(memory)
            payload["updated_at"] = _utc_now_iso()
            clean = self._sanitize_memory(payload)
            self._write_json_atomic(self.memory_path, clean)
            return clean

    # ------------------------------------------------------------------
    # Transcript log (`chat_log.jsonl`) — flushed on every turn
    # ------------------------------------------------------------------
    def append_chat_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        intensity: str = "FLIRTY",
    ) -> dict[str, Any]:
        entry = {
            "ts": _utc_now_iso(),
            "session_id": session_id,
            "role": role,
            "content": content,
            "intensity": intensity,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            self.ensure_dirs()
            with open(self.chat_log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        return entry

    def _read_all_turns(self) -> list[dict[str, Any]]:
        if not self.chat_log_path.exists():
            return []
        turns: list[dict[str, Any]] = []
        with self._lock:
            try:
                with open(self.chat_log_path, "r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict) and "role" in obj and "content" in obj:
                                turns.append(obj)
                        except json.JSONDecodeError:
                            # Skip any incomplete trailing line from an earlier crash.
                            continue
            except OSError:
                return []
        return turns

    def get_recent_history(self, limit: int = 24) -> list[dict[str, Any]]:
        turns = self._read_all_turns()
        if limit <= 0:
            return []
        return turns[-limit:]

    def get_session_turns(self, session_id: str) -> list[dict[str, Any]]:
        return [t for t in self._read_all_turns() if t.get("session_id") == session_id]

    def forget_everything(self) -> dict[str, Any]:
        """Clear both long-term memory.json and the full chat_log.jsonl transcript."""
        with self._lock:
            if self.chat_log_path.exists():
                self.chat_log_path.write_text("", encoding="utf-8")
            fresh = self._sanitize_memory({"updated_at": _utc_now_iso()})
            self._write_json_atomic(self.memory_path, fresh)
            return fresh

    @staticmethod
    def format_memory_for_prompt(memory: dict[str, Any]) -> str:
        """Render memory.json cleanly for injection into the companion's system prompt."""
        lines: list[str] = []
        if memory.get("user_name"):
            lines.append(f"- User's name: {memory['user_name']}")
        if memory.get("preferences"):
            lines.append("- Preferences & likes: " + "; ".join(memory["preferences"]))
        if memory.get("inside_jokes"):
            lines.append("- Inside jokes: " + "; ".join(memory["inside_jokes"]))
        if memory.get("emotional_notes"):
            lines.append("- Emotional context: " + "; ".join(memory["emotional_notes"]))
        if memory.get("relationship_milestones"):
            lines.append("- Milestones: " + "; ".join(memory["relationship_milestones"]))
        if memory.get("ongoing_threads"):
            lines.append("- Ongoing life threads to check in on: " + "; ".join(memory["ongoing_threads"]))
        if memory.get("last_session_summary"):
            lines.append(f"- Last conversation summary: {memory['last_session_summary']}")

        if not lines:
            return "No saved memories yet — this is early in getting to know each other."
        return "\n".join(lines)
