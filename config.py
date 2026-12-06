"""
config.py — Central configuration, Colab secrets loader, and tunable defaults.

Beginners can tweak most behavior right here without touching the rest of the app:
  - PROVIDER_PRESETS: LLM providers, API endpoints, and default model IDs
  - WHISPER_MODEL_SIZE: speech-to-text accuracy vs. speed ("small.en" or "large-v3-turbo")
  - MEMORY_UPDATE_EVERY_N_TURNS: how often background memory summarization runs
  - DEFAULT_SETTINGS: default girlfriend persona, intensity, voice, and VAD settings
"""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Root folder of this repository (works both locally and after `git clone` in Colab).
BASE_DIR = Path(__file__).resolve().parent

# Curated starter voice samples bundled inside the repository.
STARTER_VOICES_DIR = BASE_DIR / "voices"

# Single-file mobile-first web UI served by FastAPI.
UI_DIR = BASE_DIR / "ui"


def get_secret(name: str, default: str = "") -> str:
    """
    Read a secret/config value safely.

    Checks standard environment variables first, then tries Google Colab's
    `google.colab.userdata` secrets manager if running inside a Colab notebook.
    Returns `default` if the key is missing or Colab is not active.
    """
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val

    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(name)
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    except Exception:
        # Either we are not running in Google Colab or the secret has not been added yet.
        pass

    return default


def resolve_data_dir() -> Path:
    """
    Pick persistent storage directory.

    - In Google Colab with Google Drive mounted: `/content/drive/MyDrive/AI_Companion`
    - Locally (dev / tests): `COMPANION_DATA_DIR` env var or `./local_data`
    """
    override = os.environ.get("COMPANION_DATA_DIR", "").strip()
    if override:
        return Path(override)

    colab_drive_root = Path("/content/drive/MyDrive")
    if colab_drive_root.exists():
        return colab_drive_root / "AI_Companion"

    return BASE_DIR / "local_data"


# ---------------------------------------------------------------------------
# Provider presets for OpenAI-compatible chat completions
# ---------------------------------------------------------------------------
# Each entry maps a provider key to its API base URL, default model ID, secret name,
# whether it supports SPICY/UNFILTERED roleplay without safety refusals, and UI label.
PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M",
        "env_key": "",
        "requires_api_key": False,
        "supports_unfiltered": True,
        "label": "Local Colab GPU (Ollama — $0, Uncensored)",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "cognitivecomputations/dolphin-mistral-24b-venice-edition",
        "env_key": "OPENROUTER_API_KEY",
        "requires_api_key": True,
        "supports_unfiltered": True,
        "label": "OpenRouter (Uncensored RP)",
    },
    "venice": {
        "base_url": "https://api.venice.ai/api/v1",
        "default_model": "venice-uncensored-role-play",
        "env_key": "VENICE_API_KEY",
        "requires_api_key": True,
        "supports_unfiltered": True,
        "label": "Venice.ai (Private & Uncensored)",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
        "requires_api_key": True,
        "supports_unfiltered": False,
        "label": "Google Gemini (SFW Only)",
    },
}

# Recommended uncensored Hugging Face GGUF models for Colab GPUs (pulled inside Colab VM only).
LOCAL_LLM_TIERS: dict[str, dict[str, Any]] = {
    "t4": {
        "min_vram_gb": 0.0,
        "model": "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M",
        "context_length": 4096,
    },
    "l4": {
        "min_vram_gb": 20.0,
        "model": "hf.co/bartowski/Rocinante-12B-v1.1-GGUF:Q4_K_M",
        "context_length": 8192,
    },
    "a100": {
        "min_vram_gb": 35.0,
        "model": "hf.co/bartowski/cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-GGUF:Q4_K_M",
        "context_length": 8192,
    },
}


def recommend_ollama_model(vram_gb: float) -> tuple[str, int]:
    """Return `(hf_gguf_model_id, context_length)` sized for the attached Colab GPU."""
    if vram_gb >= LOCAL_LLM_TIERS["a100"]["min_vram_gb"]:
        tier = LOCAL_LLM_TIERS["a100"]
    elif vram_gb >= LOCAL_LLM_TIERS["l4"]["min_vram_gb"]:
        tier = LOCAL_LLM_TIERS["l4"]
    else:
        tier = LOCAL_LLM_TIERS["t4"]
    return str(tier["model"]), int(tier["context_length"])


# ---------------------------------------------------------------------------
# Tunable Voice, Memory, and Server Constants
# ---------------------------------------------------------------------------
# Whisper model checkpoint: "small.en" is fast & accurate on T4 (~1GB VRAM).
# You can set WHISPER_MODEL=large-v3-turbo in Colab if you want higher accuracy.
WHISPER_MODEL_SIZE: str = os.environ.get("WHISPER_MODEL", "small.en")

# Audio sample rates used across the WebSocket voice pipeline.
STT_SAMPLE_RATE: int = 16000
TTS_SAMPLE_RATE: int = 24000

# Summarize recent conversation into memory.json every N completed user turns.
MEMORY_UPDATE_EVERY_N_TURNS: int = 6

# Number of recent chat messages included in each LLM turn for context.
MAX_CONTEXT_MESSAGES: int = 24

# Custom voice cloning upload limits (recommend 5-10s; hard bounds 3-15s).
VOICE_MIN_SECONDS: float = 3.0
VOICE_MAX_SECONDS: float = 15.0
VOICE_MAX_BYTES: int = 15 * 1024 * 1024  # 15 MB

# Default FastAPI bind port inside Colab / local dev.
DEFAULT_PORT: int = int(os.environ.get("PORT", "8000"))

# Default 6-digit PIN if APP_PIN secret is not configured.
_BOOT_PIN: str = f"{secrets.randbelow(900000) + 100000}"

# Ephemeral per-boot URL token embedded into the QR code (`/?token=...`) so scanning
# the QR code from your phone unlocks the app without typing the 6-digit PIN.
SESSION_TOKEN: str = os.environ.get("SESSION_TOKEN", "").strip() or secrets.token_urlsafe(24)


def pick_default_provider() -> str:
    """Default to zero-cost local Colab GPU (Ollama) with zero subscriptions required."""
    return "ollama"


def build_default_settings() -> dict[str, Any]:
    """Return initial settings.json values when starting fresh."""
    provider = pick_default_provider()
    default_model = os.environ.get("OLLAMA_MODEL", "").strip() or PROVIDER_PRESETS[provider]["default_model"]
    return {
        "persona_name": "Luna",
        "pet_name": "babe",
        "backstory": (
            "Late-night voice companion who loves cozy rainy evenings, indie vinyl, "
            "playful teasing, and deep 2am conversations where nothing feels off-limits."
        ),
        "extra_instructions": "",
        "intensity": "FLIRTY",
        "voice_id": "velvet",
        "llm_provider": provider,
        "llm_model": default_model,
        # Browser Silero VAD sensitivity (0.15 = very sensitive, 0.95 = strict)
        "vad_threshold": 0.55,
        # Silence milliseconds after speech before finalizing user's turn
        "vad_silence_ms": 650,
        # Set True to disable always-listening VAD and hold a button to speak instead
        "push_to_talk": False,
        # "auto" uses Daily WebRTC when DAILY_API_KEY is present, else WebSockets
        "connection_mode": "auto",
    }


DEFAULT_SETTINGS: dict[str, Any] = build_default_settings()


@dataclass
class AppConfig:
    """Resolved runtime configuration constructed at server startup."""

    data_dir: Path
    starter_voices_dir: Path
    ui_dir: Path
    openrouter_api_key: str
    venice_api_key: str
    gemini_api_key: str
    hf_token: str
    daily_api_key: str
    ngrok_authtoken: str
    app_pin: str
    session_token: str
    whisper_model_size: str
    port: int
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M"

    @property
    def custom_voices_dir(self) -> Path:
        return self.data_dir / "custom_voices"

    @property
    def voice_previews_dir(self) -> Path:
        return self.data_dir / "voice_previews"

    @property
    def chat_log_path(self) -> Path:
        return self.data_dir / "chat_log.jsonl"

    @property
    def memory_path(self) -> Path:
        return self.data_dir / "memory.json"

    @property
    def settings_path(self) -> Path:
        return self.data_dir / "settings.json"

    def provider_api_key(self, provider: str) -> str:
        if provider == "ollama":
            return "ollama"
        if provider == "openrouter":
            return self.openrouter_api_key
        if provider == "venice":
            return self.venice_api_key
        if provider == "gemini":
            return self.gemini_api_key
        return ""

    def provider_status(self) -> dict[str, dict[str, Any]]:
        status: dict[str, dict[str, Any]] = {}
        for key, meta in PROVIDER_PRESETS.items():
            requires_key = bool(meta.get("requires_api_key", True))
            default_model = self.ollama_model if key == "ollama" else meta["default_model"]
            status[key] = {
                "label": meta["label"],
                "default_model": default_model,
                "supports_unfiltered": meta["supports_unfiltered"],
                "requires_api_key": requires_key,
                "configured": True if not requires_key else bool(self.provider_api_key(key)),
            }
        return status


def load_config(data_dir: Path | None = None) -> AppConfig:
    """
    Build AppConfig from environment variables and Google Colab Secrets.

    Also propagates HF_TOKEN into os.environ so huggingface_hub / Chatterbox
    automatically pick it up when downloading model weights.
    """
    hf_token = get_secret("HF_TOKEN")
    if hf_token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = hf_token

    resolved_data = Path(data_dir) if data_dir is not None else resolve_data_dir()
    app_pin = get_secret("APP_PIN") or _BOOT_PIN
    session_token = get_secret("SESSION_TOKEN") or SESSION_TOKEN
    ollama_base_url = (
        os.environ.get("OLLAMA_BASE_URL", "").strip() or PROVIDER_PRESETS["ollama"]["base_url"]
    )
    ollama_model = (
        os.environ.get("OLLAMA_MODEL", "").strip() or PROVIDER_PRESETS["ollama"]["default_model"]
    )

    return AppConfig(
        data_dir=resolved_data,
        starter_voices_dir=STARTER_VOICES_DIR,
        ui_dir=UI_DIR,
        openrouter_api_key=get_secret("OPENROUTER_API_KEY"),
        venice_api_key=get_secret("VENICE_API_KEY"),
        gemini_api_key=get_secret("GEMINI_API_KEY"),
        hf_token=hf_token,
        daily_api_key=get_secret("DAILY_API_KEY"),
        ngrok_authtoken=get_secret("NGROK_AUTHTOKEN"),
        app_pin=app_pin,
        session_token=session_token,
        whisper_model_size=WHISPER_MODEL_SIZE,
        port=DEFAULT_PORT,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
    )
