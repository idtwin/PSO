"""
tests/test_app.py — Automated test suite for auth, Drive memory, persona, LLM splitting,
voice cloning validation, REST endpoints, and the WebSocket voice/text pipeline.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("COMPANION_DATA_DIR", str(Path(tempfile.gettempdir()) / "pso_test_import"))

from app import create_app
from config import AppConfig, load_config, recommend_ollama_model
import llm as llm_mod
from llm import LLMClient, SentenceSplitter, normalize_spoken_text
from memory_store import MemoryStore
from persona import build_system_prompt
import tts as tts_mod
from tts import TTSEngine, VoiceValidationError, _patch_chatterbox_numpy2_float32
import tunnel as tunnel_mod


def _make_wav_bytes(tmp_path: Path, name: str, duration_s: float, amp: float = 0.25, sr: int = 24000) -> bytes:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    wave = (amp * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    path = tmp_path / name
    sf.write(path, wave, sr, subtype="PCM_16")
    return path.read_bytes()


class FakeLLM(LLMClient):
    """Deterministic async mock LLM for tests (no external network calls)."""

    def __init__(self, config: AppConfig, reply_text: str = "Hey handsome [chuckle]. How was your night?") -> None:
        super().__init__(config)
        self.reply_text = reply_text
        self.calls = 0

    def is_configured(self, provider: str) -> bool:
        return True

    async def stream_reply(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
        max_tokens: int = 150,
        temperature: float = 0.88,
    ) -> AsyncIterator[str]:
        self.calls += 1
        words = self.reply_text.split(" ")
        for idx, word in enumerate(words):
            if cancel_event is not None and cancel_event.is_set():
                break
            yield word + (" " if idx < len(words) - 1 else "")
            await asyncio.sleep(0.005)

    async def summarize_memory(
        self,
        current_memory: dict[str, Any],
        recent_turns: list[dict[str, Any]],
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        updated = dict(current_memory)
        updated["user_name"] = "Alex"
        prefs = list(updated.get("preferences") or [])
        if "late-night talks" not in prefs:
            prefs.append("late-night talks")
        updated["preferences"] = prefs
        updated["last_session_summary"] = f"Chatted across {len(recent_turns)} logged turns."
        return updated


class FakeSTT:
    """Mock STT returning a deterministic transcript for non-empty PCM audio."""

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if len(pcm_bytes) < 100:
            return ""
        return "Hey Luna, I missed hearing your voice tonight."


class FakeTTS(TTSEngine):
    """Mock TTS generating short synthetic PCM16 tones instead of loading Chatterbox weights."""

    def synthesize_pcm16(
        self,
        text: str,
        voice_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        if cancel_event is not None and cancel_event.is_set():
            return b"", 24000
        # Ensure requested voice exists
        self.get_voice(voice_id)
        samples = (0.1 * np.sin(np.linspace(0, 40, 2400, dtype=np.float32))).astype(np.float32)
        pcm = (samples * 32767.0).astype("<i2").tobytes()
        return pcm, 24000


def _make_test_config(tmp_path: Path) -> AppConfig:
    starter_dir = tmp_path / "starter_voices"
    starter_dir.mkdir(parents=True, exist_ok=True)
    # Create one starter voice in tmp_path so tests are isolated from repo voices/
    wav_bytes = _make_wav_bytes(tmp_path, "velvet_src.wav", duration_s=5.0)
    (starter_dir / "velvet.wav").write_bytes(wav_bytes)
    (starter_dir / "catalog.json").write_text(
        json.dumps(
            [
                {
                    "id": "velvet",
                    "name": "Velvet",
                    "description": "Warm and sultry",
                    "filename": "velvet.wav",
                    "preview_text": "Hey there [sigh], glad you called.",
                    "duration_s": 5.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    return AppConfig(
        data_dir=tmp_path / "drive_data",
        starter_voices_dir=starter_dir,
        ui_dir=ROOT / "ui",
        openrouter_api_key="test-openrouter-key",
        venice_api_key="",
        gemini_api_key="",
        hf_token="",
        daily_api_key="",
        ngrok_authtoken="",
        app_pin="246810",
        session_token="test-session-token-xyz",
        whisper_model_size="small.en",
        port=8000,
    )


# ------------------------------------------------------------------
# Unit Tests: MemoryStore, Persona, LLM Sanitizer/Splitter, Voice Validation
# ------------------------------------------------------------------
def test_memory_store_roundtrip_and_forget(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "AI_Companion")
    settings = store.load_settings()
    assert settings["persona_name"] == "Luna"
    assert settings["intensity"] == "FLIRTY"

    updated = store.save_settings({"persona_name": "Mia", "intensity": "UNFILTERED", "vad_threshold": 0.7})
    assert updated["persona_name"] == "Mia"
    assert updated["intensity"] == "UNFILTERED"
    assert updated["vad_threshold"] == 0.7

    store.append_chat_turn("sess-1", "user", "Had a long day.", "FLIRTY")
    store.append_chat_turn("sess-1", "assistant", "Come unwind with me.", "FLIRTY")
    hist = store.get_recent_history(limit=10)
    assert len(hist) == 2
    assert hist[0]["session_id"] == "sess-1"

    mem = store.save_memory({"user_name": "Jordan", "preferences": ["vinyl", "Vinyl", "rain"]})
    assert mem["user_name"] == "Jordan"
    assert mem["preferences"] == ["vinyl", "rain"]
    assert "Jordan" in store.format_memory_for_prompt(mem)

    cleared = store.forget_everything()
    assert cleared["user_name"] == ""
    assert store.get_recent_history(limit=10) == []


def test_persona_intensity_and_memory_injection() -> None:
    base_settings = {
        "persona_name": "Scarlett",
        "pet_name": "baby",
        "backstory": "Loves midnight drives.",
        "extra_instructions": "Be extra teasing.",
        "intensity": "SWEET",
    }
    sweet_prompt = build_system_prompt(base_settings, "- User's name: Sam")
    assert "STRICTLY WORK-SAFE" in sweet_prompt
    assert "Scarlett" in sweet_prompt
    assert "Sam" in sweet_prompt
    assert "Be extra teasing." in sweet_prompt

    flirty_prompt = build_system_prompt({**base_settings, "intensity": "FLIRTY"}, "none")
    assert "WORK-SAFE / PG-13" in flirty_prompt

    spicy_prompt = build_system_prompt({**base_settings, "intensity": "SPICY"}, "none")
    assert "SUGGESTIVE & HEATED" in spicy_prompt

    unfiltered_prompt = build_system_prompt({**base_settings, "intensity": "UNFILTERED"}, "none")
    assert "Content restrictions are removed" in unfiltered_prompt
    assert "[laugh]" in unfiltered_prompt


def test_llm_normalize_and_sentence_splitter() -> None:
    raw = '<think>internal reasoning</think>Luna: *smiles softly* Hey [chuckle], "you" [moan] ready? (winks)'
    cleaned = normalize_spoken_text(raw, persona_name="Luna")
    assert cleaned == "Hey [chuckle], you ready?"

    splitter = SentenceSplitter()
    chunks: list[str] = []
    for tok in ["Hey [clear ", "throat] babe, ", "I missed ", "you today! ", "How are ", "you holding up?"]:
        chunks.extend(splitter.feed(tok))
    chunks.extend(splitter.flush())
    assert len(chunks) == 2
    assert chunks[0] == "Hey [clear throat] babe, I missed you today!"
    assert chunks[1] == "How are you holding up?"


def test_voice_clone_validation_rules(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    engine = TTSEngine(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir)

    # 1. Invalid extension
    with pytest.raises(VoiceValidationError, match="Unsupported audio format"):
        engine.save_custom_voice("bad.txt", b"hello", "Bad")

    # 2. Too short (< 3.0s)
    short_wav = _make_wav_bytes(tmp_path, "short.wav", duration_s=1.5)
    with pytest.raises(VoiceValidationError, match="Clip duration is 1.5s"):
        engine.save_custom_voice("short.wav", short_wav, "Too Short")

    # 3. Too long (> 15.0s)
    long_wav = _make_wav_bytes(tmp_path, "long.wav", duration_s=17.0)
    with pytest.raises(VoiceValidationError, match="Clip duration is 17.0s"):
        engine.save_custom_voice("long.wav", long_wav, "Too Long")

    # 4. Silent clip
    silent_wav = _make_wav_bytes(tmp_path, "silent.wav", duration_s=5.0, amp=0.0)
    with pytest.raises(VoiceValidationError, match="silent"):
        engine.save_custom_voice("silent.wav", silent_wav, "Silent")

    # 5. Valid 6s clip succeeds
    valid_wav = _make_wav_bytes(tmp_path, "valid.wav", duration_s=6.0, amp=0.3)
    created = engine.save_custom_voice("valid.wav", valid_wav, "Late Night Mia")
    assert created["id"] == "custom-late-night-mia"
    assert created["is_custom"] is True
    assert any(v["id"] == "custom-late-night-mia" for v in engine.list_voices())

    # Starter cannot be deleted, custom can
    with pytest.raises(VoiceValidationError):
        engine.delete_custom_voice("velvet")
    assert engine.delete_custom_voice("custom-late-night-mia") is True
    assert not any(v["id"] == "custom-late-night-mia" for v in engine.list_voices())


# ------------------------------------------------------------------
# Integration Tests: Auth, REST Endpoints & WebSocket Voice Loop
# ------------------------------------------------------------------
def test_auth_rest_and_websocket_pipeline(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    store = MemoryStore(cfg.data_dir)
    app = create_app(
        config=cfg,
        store=store,
        llm=FakeLLM(cfg),
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=FakeTTS(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir),
    )

    with TestClient(app) as client:
        # Health is public; bootstrap requires auth
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/bootstrap").status_code == 401

        # Unauthenticated WebSocket rejected with 4401
        with client.websocket_connect("/ws") as bad_ws:
            msg = bad_ws.receive()
            assert msg["type"] == "websocket.close"
            assert msg["code"] == 4401

        # Wrong PIN rejected, valid PIN sets auth cookie
        assert client.post("/api/auth", json={"pin": "000000"}).status_code == 401
        assert client.post("/api/auth", json={"pin": "246810"}).status_code == 200

        boot = client.get("/api/bootstrap")
        assert boot.status_code == 200
        boot_data = boot.json()
        assert boot_data["settings"]["persona_name"] == "Luna"
        assert boot_data["ws_token"] == cfg.session_token
        assert len(boot_data["voices"]) == 1

        # Update settings + preview voice
        upd = client.post("/api/settings", json={"intensity": "SPICY", "persona_name": "Aria"})
        assert upd.status_code == 200
        assert upd.json()["settings"]["intensity"] == "SPICY"

        prev = client.get("/api/voices/velvet/preview")
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "audio/wav"

        # Upload valid custom voice clone
        valid_wav = _make_wav_bytes(tmp_path, "clone.wav", duration_s=5.5)
        up_resp = client.post(
            "/api/voices/clone",
            data={"name": "Aria Custom"},
            files={"file": ("clone.wav", valid_wav, "audio/wav")},
        )
        assert up_resp.status_code == 200
        assert up_resp.json()["voice"]["id"] == "custom-aria-custom"

        # Invalid clone returns 400 with clear error message
        bad_wav = _make_wav_bytes(tmp_path, "short.wav", duration_s=1.2)
        bad_resp = client.post(
            "/api/voices/clone",
            data={"name": "Too Short"},
            files={"file": ("short.wav", bad_wav, "audio/wav")},
        )
        assert bad_resp.status_code == 400
        assert "1.2s" in bad_resp.json()["detail"]

        # WebSocket voice + text + barge-in flow
        with client.websocket_connect("/ws") as ws:
            init_ev = ws.receive_json()
            assert init_ev["type"] == "state" and init_ev["state"] == "idle"

            # 1. Start call -> memory-aware greeting + audio
            ws.send_json({"type": "start_call"})
            events = []
            got_audio = False
            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    got_audio = True
                elif raw.get("text") is not None:
                    ev = json.loads(raw["text"])
                    events.append(ev)
                    if ev.get("type") == "state" and ev.get("state") == "listening":
                        break
            assert got_audio is True
            assert any(e.get("type") == "assistant_done" for e in events)

            # 2. Send binary 16kHz PCM voice turn -> transcript + reply + audio
            pcm_in = (0.2 * np.ones(16000, dtype=np.float32) * 32767.0).astype("<i2").tobytes()
            ws.send_bytes(pcm_in)
            seen_transcript = False
            seen_done = False
            while True:
                raw = ws.receive()
                if raw.get("text") is not None:
                    ev = json.loads(raw["text"])
                    if ev.get("type") == "transcript":
                        seen_transcript = True
                    if ev.get("type") == "assistant_done":
                        seen_done = True
                    if ev.get("type") == "state" and ev.get("state") == "listening":
                        break
            assert seen_transcript is True
            assert seen_done is True

            # 3. Interrupt / barge-in
            ws.send_json({"type": "text_message", "text": "Tell me more", "speak": True})
            ws.send_json({"type": "interrupt"})
            saw_interrupted = False
            for _ in range(12):
                raw = ws.receive()
                if raw.get("text") is not None:
                    ev = json.loads(raw["text"])
                    if ev.get("type") == "interrupted":
                        saw_interrupted = True
                        break
            assert saw_interrupted is True

            # 4. End call flushes memory update
            ws.send_json({"type": "end_call"})
            saw_mem_update = False
            for _ in range(10):
                raw = ws.receive()
                if raw.get("text") is not None:
                    ev = json.loads(raw["text"])
                    if ev.get("type") == "memory_updated":
                        saw_mem_update = True
                        break
            assert saw_mem_update is True

        # Verify persisted memory & forget dialog flow
        mem_resp = client.get("/api/memory")
        assert mem_resp.status_code == 200
        assert mem_resp.json()["memory"]["user_name"] == "Alex"

        del_mem = client.delete("/api/memory")
        assert del_mem.status_code == 200
        assert del_mem.json()["memory"]["user_name"] == ""


def test_qr_token_unlock_cookie_on_root(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(
        config=cfg,
        store=MemoryStore(cfg.data_dir),
        llm=FakeLLM(cfg),
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=FakeTTS(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir),
    )
    with TestClient(app) as client:
        res = client.get(f"/?token={cfg.session_token}")
        assert res.status_code == 200
        # Subsequent request relies purely on HttpOnly cookie set by GET /?token=...
        assert client.get("/api/bootstrap").status_code == 200


def test_zero_subscription_ollama_default_and_gpu_tiers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("OPENROUTER_API_KEY", "VENICE_API_KEY", "GEMINI_API_KEY", "OLLAMA_MODEL"):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config(data_dir=tmp_path / "zero_cost_drive")
    store = MemoryStore(cfg.data_dir)
    settings = store.load_settings()
    assert settings["llm_provider"] == "ollama"
    assert "Stheno" in settings["llm_model"]

    status = cfg.provider_status()
    assert status["ollama"]["configured"] is True
    assert status["ollama"]["requires_api_key"] is False
    assert status["ollama"]["supports_unfiltered"] is True

    client = LLMClient(cfg)
    assert client.is_configured("ollama") is True
    assert client.is_configured("openrouter") is False

    t4_model, t4_ctx = recommend_ollama_model(15.0)
    l4_model, l4_ctx = recommend_ollama_model(24.0)
    a100_model, a100_ctx = recommend_ollama_model(40.0)
    assert "8B-Stheno" in t4_model and t4_ctx == 4096
    assert "Rocinante-12B" in l4_model and l4_ctx == 8192
    assert "Dolphin-Mistral-24B" in a100_model and a100_ctx == 8192


def test_patch_chatterbox_numpy2_float32() -> None:
    class FakeModule:
        @staticmethod
        def norm_loudness(wav: np.ndarray, sr: int) -> np.ndarray:
            # Reproduces NumPy 2.x NEP 50 float32 * float64 -> float64 promotion
            return wav * np.float64(1.25)

    class FakeModel:
        def norm_loudness(self, wav: np.ndarray, sr: int) -> np.ndarray:
            return wav * np.float64(0.75)

    mod = FakeModule()
    model = FakeModel()
    _patch_chatterbox_numpy2_float32(tts_turbo_mod=mod, model=model)
    _patch_chatterbox_numpy2_float32(tts_turbo_mod=mod, model=model)  # idempotent

    src = np.ones(128, dtype=np.float32) * 0.5
    assert mod.norm_loudness(src, 24000).dtype == np.float32
    assert model.norm_loudness(src, 24000).dtype == np.float32


def test_tunnel_auto_failover_on_cloudflared_429(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_cf(port: int, timeout_s: float = 15.0) -> tunnel_mod.TunnelHandle:
        calls.append("cloudflared")
        raise tunnel_mod.TunnelError("quick tunnel provisioning failed with status 429")

    def fake_lhr(port: int, timeout_s: float = 18.0) -> tunnel_mod.TunnelHandle:
        calls.append("localhost.run")
        return tunnel_mod.TunnelHandle(
            provider="localhost.run",
            public_url="https://demo123.lhr.life",
            _closer=lambda: None,
        )

    monkeypatch.setattr(tunnel_mod, "_start_cloudflared", fake_cf)
    monkeypatch.setattr(tunnel_mod, "_start_localhost_run", fake_lhr)
    monkeypatch.setattr(tunnel_mod, "_verify_public_health", lambda url: True)

    handle = tunnel_mod.start_tunnel(port=8000, provider="auto", ngrok_token="")
    assert calls == ["cloudflared", "localhost.run"]
    assert handle.provider == "localhost.run"
    assert handle.public_url == "https://demo123.lhr.life"


def test_tunnel_auto_failover_on_error_1033_health_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[str] = []

    def fake_cf(port: int, timeout_s: float = 15.0) -> tunnel_mod.TunnelHandle:
        return tunnel_mod.TunnelHandle(
            provider="cloudflared",
            public_url="https://dead-tunnel.trycloudflare.com",
            _closer=lambda: closed.append("cloudflared"),
        )

    def fake_lhr(port: int, timeout_s: float = 18.0) -> tunnel_mod.TunnelHandle:
        return tunnel_mod.TunnelHandle(
            provider="localhost.run",
            public_url="https://healthy.lhr.life",
            _closer=lambda: closed.append("localhost.run"),
        )

    monkeypatch.setattr(tunnel_mod, "_start_cloudflared", fake_cf)
    monkeypatch.setattr(tunnel_mod, "_start_localhost_run", fake_lhr)
    monkeypatch.setattr(
        tunnel_mod,
        "_verify_public_health",
        lambda url: url == "https://healthy.lhr.life",
    )

    handle = tunnel_mod.start_tunnel(port=8000, provider="auto", ngrok_token="")
    assert closed == ["cloudflared"]
    assert handle.provider == "localhost.run"
    assert handle.public_url == "https://healthy.lhr.life"


def test_ws_token_authenticates_without_cookies(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    app = create_app(
        config=cfg,
        store=MemoryStore(cfg.data_dir),
        llm=FakeLLM(cfg),
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=FakeTTS(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir),
    )
    with TestClient(app) as client:
        # Fresh TestClient has no cookies; explicit ?token=<ws_token> unlocks /ws.
        with client.websocket_connect(f"/ws?token={cfg.session_token}") as ws:
            init_ev = ws.receive_json()
            assert init_ev["type"] == "state"
            assert init_ev["state"] == "idle"


def test_tts_conds_cache_lru_eviction(tmp_path: Path) -> None:
    cfg = _make_test_config(tmp_path)
    engine = TTSEngine(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir)
    engine._max_conds_cache = 2

    class _FakeModel:
        def __init__(self) -> None:
            self.conds: Any = None
            self.calls: list[str] = []

        def prepare_conditionals(self, wav_path: str) -> None:
            self.calls.append(wav_path)
            self.conds = {"wav": wav_path}

    model = _FakeModel()
    wav1 = tmp_path / "v1.wav"
    wav2 = tmp_path / "v2.wav"
    wav3 = tmp_path / "v3.wav"
    for p in (wav1, wav2, wav3):
        p.write_bytes(_make_wav_bytes(tmp_path, p.name, duration_s=4.0))

    assert engine._apply_voice_conditionals(model, wav1) is True
    assert engine._apply_voice_conditionals(model, wav2) is True
    # Touch wav1 again to make wav2 the least recently used entry
    assert engine._apply_voice_conditionals(model, wav1) is True
    # Adding wav3 should evict wav2 and retain wav1 + wav3
    assert engine._apply_voice_conditionals(model, wav3) is True

    cached_paths = {key[0] for key in engine._conds_cache}
    assert cached_paths == {str(wav1), str(wav3)}
    assert len(model.calls) == 3


def test_tunnel_handle_is_alive() -> None:
    default_handle = tunnel_mod.TunnelHandle(
        provider="ngrok",
        public_url="https://demo.ngrok.io",
        _closer=lambda: None,
    )
    assert default_handle.is_alive() is True

    alive_flag = True
    proc_handle = tunnel_mod.TunnelHandle(
        provider="localhost.run",
        public_url="https://demo.lhr.life",
        _closer=lambda: None,
        _is_alive=lambda: alive_flag,
    )
    assert proc_handle.is_alive() is True
    alive_flag = False
    assert proc_handle.is_alive() is False


def test_sentence_splitter_coalesces_followup_sentences() -> None:
    splitter = SentenceSplitter()
    chunks: list[str] = []
    for piece in ["Hey there babe! ", "I missed you. ", "How was work today?"]:
        chunks.extend(splitter.feed(piece))
    # Only chunk 1 has been emitted eagerly; the short follow-ups wait in the buffer.
    assert chunks == ["Hey there babe!"]
    chunks.extend(splitter.flush())
    assert chunks == ["Hey there babe!", "I missed you. How was work today?"]


def test_ollama_gpu_ready_auto_restarts_on_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    client = LLMClient(cfg)

    ps_calls = 0

    def fake_ps(root_url: str, timeout_s: float = 3.0) -> list[dict[str, Any]]:
        nonlocal ps_calls
        ps_calls += 1
        if ps_calls == 1:
            return [{"name": "test-model", "size": 5_000_000_000, "size_vram": 0}]
        return [{"name": "test-model", "size": 5_000_000_000, "size_vram": 5_000_000_000}]

    monkeypatch.setattr(llm_mod, "_ollama_is_reachable", lambda root, timeout_s=1.5: True)
    monkeypatch.setattr(
        llm_mod,
        "_ollama_show_model",
        lambda root, model, timeout_s=5.0: {"template": "{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>{{ end }}"},
    )
    monkeypatch.setattr(llm_mod, "_cuda_info", lambda: (True, 15.0))
    monkeypatch.setattr(llm_mod, "_ollama_warmup_request", lambda root, model, timeout_s=90.0: None)
    monkeypatch.setattr(llm_mod, "_ollama_ps_models", fake_ps)
    monkeypatch.setattr(llm_mod, "_restart_ollama_with_nvidia_libs", lambda root, vram_gb=0.0: True)

    async def _run() -> dict[str, Any]:
        with monkeypatch.context() as mp:
            mp.setattr(llm_mod.sys, "platform", "linux")
            return await client.ensure_ollama_gpu_ready("test-model")

    result = asyncio.run(_run())
    assert result["status"] == "ready"
    assert result["restarted"] is True
    assert result["gpu_pct"] == 100.0
    assert ps_calls == 2


def test_tunnel_process_waits_for_ready_substring() -> None:
    t0 = time.monotonic()
    handle = tunnel_mod._start_process_tunnel(
        provider="cloudflared",
        cmd=[
            sys.executable,
            "-u",
            "-c",
            (
                "import time; "
                "print('https://demo.trycloudflare.com', flush=True); "
                "time.sleep(0.15); "
                "print('Registered tunnel connection', flush=True); "
                "time.sleep(5)"
            ),
        ],
        url_regex=tunnel_mod._TRYCLOUDFLARE_RE,
        timeout_s=5.0,
        ready_substrings=("registered tunnel connection",),
    )
    elapsed = time.monotonic() - t0
    try:
        assert handle.public_url == "https://demo.trycloudflare.com"
        assert elapsed >= 0.12
        assert handle.is_alive() is True
    finally:
        handle.close()
    assert handle.is_alive() is False


def test_background_ollama_warmup_does_not_block_health(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    store = MemoryStore(cfg.data_dir)
    store.save_settings({"llm_provider": "ollama"})
    client = LLMClient(cfg)

    warmup_started = False

    async def slow_warmup(_self: LLMClient, model: str | None = None) -> dict[str, Any]:
        nonlocal warmup_started
        warmup_started = True
        await asyncio.sleep(0.35)
        return {"status": "ready"}

    monkeypatch.setattr(LLMClient, "ensure_ollama_gpu_ready", slow_warmup)

    app = create_app(
        config=cfg,
        store=store,
        llm=client,
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=FakeTTS(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir),
    )

    t0 = time.monotonic()
    with TestClient(app) as http:
        res = http.get("/api/health")
        elapsed = time.monotonic() - t0
        assert res.status_code == 200
        assert elapsed < 0.25
    assert warmup_started is True


def test_select_ollama_template_fix_for_rocinante_and_stheno() -> None:
    rocinante = "hf.co/bartowski/Rocinante-12B-v1.1-GGUF:Q4_K_M"
    # Raw {{ .Prompt }} or wrong Mistral [INST] template triggers ChatML fix
    fix_raw = llm_mod._select_ollama_template_fix(rocinante, "{{ .Prompt }}")
    assert fix_raw is not None
    assert fix_raw[0] == "ChatML"
    assert "<|im_start|>" in fix_raw[1] and ".Messages" in fix_raw[1]

    fix_mistral = llm_mod._select_ollama_template_fix(rocinante, "[INST] {{ .Prompt }} [/INST]")
    assert fix_mistral is not None
    assert fix_mistral[0] == "ChatML"

    # Valid ChatML already present -> no override needed
    assert llm_mod._select_ollama_template_fix(rocinante, llm_mod.CHATML_TEMPLATE) is None

    stheno = "hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M"
    fix_stheno = llm_mod._select_ollama_template_fix(stheno, "{{ .Prompt }}")
    assert fix_stheno is not None
    assert fix_stheno[0] == "Llama-3"
    assert "<|start_header_id|>" in fix_stheno[1] and ".Messages" in fix_stheno[1]


def test_ensure_ollama_gpu_ready_applies_template_alias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    client = LLMClient(cfg)
    rocinante = "hf.co/bartowski/Rocinante-12B-v1.1-GGUF:Q4_K_M"
    warmed_models: list[str] = []

    monkeypatch.setattr(llm_mod, "_ollama_is_reachable", lambda root, timeout_s=1.5: True)
    monkeypatch.setattr(
        llm_mod,
        "_ollama_show_model",
        lambda root, model, timeout_s=5.0: {"template": "{{ .Prompt }}"},
    )
    monkeypatch.setattr(
        llm_mod,
        "_ollama_create_templated_alias",
        lambda root, base, tpl, stops, timeout_s=30.0: "pso-rp-deadbeef",
    )
    monkeypatch.setattr(
        llm_mod,
        "_ollama_warmup_request",
        lambda root, model, timeout_s=90.0: warmed_models.append(model),
    )
    monkeypatch.setattr(
        llm_mod,
        "_ollama_ps_models",
        lambda root, timeout_s=3.0: [{"name": "pso-rp-deadbeef", "size": 7_500_000_000, "size_vram": 7_500_000_000}],
    )
    monkeypatch.setattr(llm_mod, "_cuda_info", lambda: (True, 24.0))

    result = asyncio.run(client.ensure_ollama_gpu_ready(rocinante))
    assert result["status"] == "ready"
    assert result["template_fixed"] is True
    assert result["active_model"] == "pso-rp-deadbeef"
    assert warmed_models == ["pso-rp-deadbeef"]
    assert client._resolve_provider_and_model({"llm_provider": "ollama", "llm_model": rocinante}) == (
        "ollama",
        "pso-rp-deadbeef",
    )


def test_design_custom_voice_validation_and_trimming(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    engine = TTSEngine(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir)

    with pytest.raises(VoiceValidationError, match="voice name"):
        engine.design_custom_voice("  ", "Warm expressive female voice")

    with pytest.raises(VoiceValidationError, match="at least 6 characters"):
        engine.design_custom_voice("Amara", "short")

    stages: list[str] = []

    def fake_ensure(progress_cb: Any = None) -> str:
        return sys.executable

    def fake_run(
        python_bin: str,
        instruct: str,
        sample_text: str,
        output_wav: Path,
        language: str = "English",
        hf_token: str = "",
        timeout_s: float = 420.0,
    ) -> None:
        wav_bytes = _make_wav_bytes(tmp_path, "qwen_long.wav", duration_s=16.5, amp=0.3)
        output_wav.write_bytes(wav_bytes)

    monkeypatch.setattr(tts_mod, "_ensure_qwen_voice_design_python", fake_ensure)
    monkeypatch.setattr(tts_mod, "_run_qwen_voice_design_subprocess", fake_run)

    created = engine.design_custom_voice(
        display_name="Amara",
        voice_description="Warm, smooth African American woman in her late 20s",
        progress_cb=stages.append,
    )
    assert created["id"] == "custom-amara"
    assert created["is_custom"] is True
    assert created["duration_s"] <= 9.6
    assert "AI-designed:" in created["description"]
    assert any("Generating" in s for s in stages)
    assert any(v["id"] == "custom-amara" for v in engine.list_voices())


def test_api_design_voice_async_job_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    fake_tts = FakeTTS(cfg.starter_voices_dir, cfg.custom_voices_dir, cfg.voice_previews_dir)

    def fake_ensure(progress_cb: Any = None) -> str:
        return sys.executable

    def fake_run(
        python_bin: str,
        instruct: str,
        sample_text: str,
        output_wav: Path,
        language: str = "English",
        hf_token: str = "",
        timeout_s: float = 420.0,
    ) -> None:
        output_wav.write_bytes(_make_wav_bytes(tmp_path, "qwen_6s.wav", duration_s=6.0, amp=0.3))

    monkeypatch.setattr(tts_mod, "_ensure_qwen_voice_design_python", fake_ensure)
    monkeypatch.setattr(tts_mod, "_run_qwen_voice_design_subprocess", fake_run)

    app = create_app(
        config=cfg,
        store=MemoryStore(cfg.data_dir),
        llm=FakeLLM(cfg),
        stt=FakeSTT(),  # type: ignore[arg-type]
        tts=fake_tts,
    )

    with TestClient(app) as client:
        # Requires auth
        unauth = client.post(
            "/api/voices/design",
            json={"name": "Amara", "description": "Warm expressive female voice"},
        )
        assert unauth.status_code == 401

        # Unlock via PIN
        assert client.post("/api/auth", json={"pin": cfg.app_pin}).status_code == 200

        # Reject invalid payload immediately
        bad = client.post("/api/voices/design", json={"name": "", "description": "abc"})
        assert bad.status_code == 400

        # Submit valid async job -> 202
        start = client.post(
            "/api/voices/design",
            json={
                "name": "Amara",
                "description": "Warm, smooth African American woman in her late 20s",
            },
        )
        assert start.status_code == 202
        job_id = start.json()["job_id"]

        # Poll until done
        final_job: dict[str, Any] = {}
        for _ in range(30):
            poll = client.get(f"/api/voices/design/{job_id}")
            assert poll.status_code == 200
            final_job = poll.json()
            if final_job["status"] != "running":
                break
            time.sleep(0.05)

        assert final_job["status"] == "done"
        assert final_job["voice"]["id"] == "custom-amara"

        voices_resp = client.get("/api/voices")
        assert voices_resp.status_code == 200
        assert any(v["id"] == "custom-amara" for v in voices_resp.json()["voices"])


def test_ensure_qwen_venv_uses_without_pip_and_cleans_stale_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stale_dir = tmp_path / "stale_venv"
    monkeypatch.setattr(tts_mod, "QWEN_VENV_DIR", stale_dir)
    dummy_py = tts_mod._qwen_venv_python(stale_dir)
    dummy_py.parent.mkdir(parents=True, exist_ok=True)
    dummy_py.write_text("", encoding="utf-8")
    stale_marker = stale_dir / "old_marker.txt"
    stale_marker.write_text("stale", encoding="utf-8")

    commands: list[list[str]] = []
    qwen_installed = False

    def fake_which(name: str) -> str | None:
        if name == "uv":
            return "/usr/local/bin/uv"
        if name == "sox":
            return "/usr/bin/sox"
        return None

    class _FakeCompleted:
        def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
            self.returncode = returncode
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(cmd: list[str], **_kwargs: Any) -> _FakeCompleted:
        nonlocal qwen_installed
        commands.append(list(cmd))
        if cmd[-2:] == ["-c", "import qwen_tts"]:
            return _FakeCompleted(0 if qwen_installed else 1)
        if "-m" in cmd and "venv" in cmd:
            dummy_py.parent.mkdir(parents=True, exist_ok=True)
            dummy_py.write_text("", encoding="utf-8")
            return _FakeCompleted(0)
        if "qwen-tts" in cmd:
            qwen_installed = True
            return _FakeCompleted(0)
        return _FakeCompleted(0)

    monkeypatch.setattr(tts_mod.shutil, "which", fake_which)
    monkeypatch.setattr(tts_mod.subprocess, "run", fake_run)

    result = tts_mod._ensure_qwen_voice_design_python()
    assert result == str(dummy_py)
    assert not stale_marker.exists()

    venv_cmds = [c for c in commands if "venv" in c]
    assert len(venv_cmds) == 1
    assert "--without-pip" in venv_cmds[0]
    assert "--system-site-packages" in venv_cmds[0]
    assert any("uv" in c[0] and "--python" in c and "qwen-tts" in c for c in commands)


def test_trim_silences_for_cloning_strips_dead_air_and_caps_at_9_5s() -> None:
    sr = 24000
    t_tone = np.linspace(0.0, 3.0, int(sr * 3.0), endpoint=False, dtype=np.float32)
    tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_tone)).astype(np.float32)
    lead_silence = np.zeros(int(sr * 1.5), dtype=np.float32)
    mid_silence = np.zeros(int(sr * 1.2), dtype=np.float32)
    trail_silence = np.zeros(int(sr * 1.5), dtype=np.float32)

    clip = np.concatenate([lead_silence, tone, mid_silence, tone, trail_silence])
    trimmed = tts_mod._trim_silences_for_cloning(clip, sr, max_duration_s=9.5)
    trimmed_dur = float(trimmed.size) / float(sr)

    assert 6.0 <= trimmed_dur <= 6.8
    assert float(np.sqrt(np.mean(trimmed * trimmed))) > 0.12


def test_ensure_ollama_gpu_ready_recovers_from_warmup_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = _make_test_config(tmp_path)
    client = LLMClient(cfg)

    warm_attempts = 0

    def fake_warm(root_url: str, model: str, timeout_s: float = 45.0) -> None:
        nonlocal warm_attempts
        warm_attempts += 1
        if warm_attempts == 1:
            raise TimeoutError("timed out")

    monkeypatch.setattr(llm_mod, "_ollama_is_reachable", lambda root, timeout_s=1.5: True)
    monkeypatch.setattr(
        llm_mod,
        "_ollama_show_model",
        lambda root, model, timeout_s=5.0: {"template": llm_mod.LLAMA3_TEMPLATE},
    )
    monkeypatch.setattr(llm_mod, "_cuda_info", lambda: (True, 24.0))
    monkeypatch.setattr(llm_mod, "_ollama_warmup_request", fake_warm)
    monkeypatch.setattr(
        llm_mod,
        "_ollama_ps_models",
        lambda root, timeout_s=3.0: [{"name": "test-model", "size": 5_000_000_000, "size_vram": 5_000_000_000}],
    )
    monkeypatch.setattr(llm_mod, "_restart_ollama_with_nvidia_libs", lambda root, vram_gb=0.0: True)

    async def _run() -> dict[str, Any]:
        with monkeypatch.context() as mp:
            mp.setattr(llm_mod.sys, "platform", "linux")
            return await client.ensure_ollama_gpu_ready("test-model")

    result = asyncio.run(_run())
    assert result["status"] == "ready"
    assert result["restarted"] is True
    assert result["gpu_pct"] == 100.0
    assert warm_attempts == 2
