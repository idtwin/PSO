"""
app.py — FastAPI server, PIN/token auth, REST API, and WebSocket voice pipeline.

Connects:
  - Browser VAD / Push-to-Talk -> WebSocket binary 16kHz PCM16 -> faster-whisper (`stt.py`)
  - Transcript -> streaming OpenAI-compatible LLM (`llm.py` + `persona.py`)
  - Streamed sentences -> Chatterbox TTS Turbo (`tts.py`) -> WebSocket 24kHz PCM16
  - Optional Daily.co WebRTC bridge (`transport_daily.py`) when `DAILY_API_KEY` is set
  - Per-turn Google Drive persistence (`memory_store.py`)
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from config import (
    AppConfig,
    MAX_CONTEXT_MESSAGES,
    MEMORY_UPDATE_EVERY_N_TURNS,
    PROVIDER_PRESETS,
    STT_SAMPLE_RATE,
    load_config,
)
from llm import LLMClient, LLMError, SentenceSplitter, normalize_spoken_text
from memory_store import MemoryStore
from persona import build_greeting_messages, build_system_prompt
from stt import STTEngine
from transport_daily import (
    DailyBotSession,
    DailyError,
    create_daily_room_and_tokens,
    delete_daily_room,
    is_daily_sdk_available,
)
from tts import TTSEngine, VoiceValidationError

logger = logging.getLogger("ai_companion")

AUTH_COOKIE_NAME = "pso_auth"


def _cookie_digest(session_token: str) -> str:
    return hmac.new(
        session_token.encode("utf-8"),
        b"pso_auth_cookie_v1",
        hashlib.sha256,
    ).hexdigest()


def _detect_gpu_status() -> dict[str, Any]:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        name = torch.cuda.get_device_name(0) if available else "CPU"
        return {"cuda_available": available, "device_name": name}
    except Exception:
        return {"cuda_available": False, "device_name": "CPU (torch unavailable)"}


def _provider_warning(settings: dict[str, Any]) -> str:
    provider = str(settings.get("llm_provider", "openrouter")).lower()
    intensity = str(settings.get("intensity", "FLIRTY")).upper()
    preset = PROVIDER_PRESETS.get(provider, {})
    if preset and not preset.get("supports_unfiltered", True) and intensity in ("SPICY", "UNFILTERED"):
        return (
            f"{preset['label']} blocks explicit/adult roleplay even with safety filters lowered. "
            "Switch to OpenRouter or Venice.ai in Persona settings for SPICY or UNFILTERED."
        )
    return ""


@dataclass
class AppRuntime:
    """Dependency container shared across HTTP routes and WebSocket sessions."""

    config: AppConfig
    store: MemoryStore
    llm: LLMClient
    stt: STTEngine
    tts: TTSEngine
    active_sessions: set["ConversationSession"] = field(default_factory=set)
    daily_bot: DailyBotSession | None = None
    daily_room_name: str = ""
    daily_ws_session: "ConversationSession | None" = None
    voice_design_jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    voice_design_tasks: set[asyncio.Task[Any]] = field(default_factory=set)


class AuthPayload(BaseModel):
    pin: str = ""
    token: str = ""


class VoiceDesignPayload(BaseModel):
    name: str
    description: str
    sample_text: str = ""
    language: str = "English"


class SettingsUpdatePayload(BaseModel):
    persona_name: str | None = None
    pet_name: str | None = None
    backstory: str | None = None
    extra_instructions: str | None = None
    intensity: str | None = None
    voice_id: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    vad_threshold: float | None = None
    vad_silence_ms: int | None = None
    push_to_talk: bool | None = None
    connection_mode: str | None = None


class ConversationSession:
    """Manages one active browser companion session (WebSocket + optional Daily bridge)."""

    def __init__(self, runtime: AppRuntime, websocket: WebSocket) -> None:
        self.runtime = runtime
        self.websocket = websocket
        self.session_id = uuid.uuid4().hex[:12]
        self._send_lock = asyncio.Lock()
        self._active_task: asyncio.Task[Any] | None = None
        self._cancel_event: asyncio.Event | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._turn_seq = 0
        self._turns_since_summary = 0
        self._has_unsummarized_turns = False
        self._speaker_muted = False

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self._send_lock:
            try:
                await self.websocket.send_json(payload)
            except Exception:
                pass

    async def send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            try:
                await self.websocket.send_bytes(data)
            except Exception:
                pass

    async def cancel_active_turn(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self.runtime.daily_bot is not None:
            self.runtime.daily_bot.interrupt()
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._active_task = None

    def _spawn_turn(self, coro: Any) -> None:
        cancel_ev = asyncio.Event()
        self._cancel_event = cancel_ev
        task = asyncio.create_task(coro(cancel_ev))
        self._active_task = task

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            if self._active_task is done_task:
                self._active_task = None
            try:
                done_task.result()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.exception("Turn task error: %s", exc)

        task.add_done_callback(_cleanup)

    def _spawn_memory_summary(self) -> None:
        if not self._has_unsummarized_turns:
            return
        self._turns_since_summary = 0
        self._has_unsummarized_turns = False

        async def _job() -> None:
            await self.flush_memory_now()

        task = asyncio.create_task(_job())
        self._bg_tasks.add(task)
        task.add_done_callback(lambda t: self._bg_tasks.discard(t))

    async def flush_memory_now(self) -> dict[str, Any] | None:
        settings = self.runtime.store.load_settings()
        if not self.runtime.llm.is_configured(settings["llm_provider"]):
            return None
        current_memory = self.runtime.store.load_memory()
        recent = self.runtime.store.get_recent_history(limit=30)
        if not recent:
            return current_memory
        try:
            updated = await self.runtime.llm.summarize_memory(current_memory, recent, settings)
            saved = self.runtime.store.save_memory(updated)
            await self.send_json({"type": "memory_updated", "memory": saved})
            return saved
        except Exception as exc:
            logger.warning("Background memory summarization failed: %s", exc)
            return None

    async def _stream_llm_and_tts(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        cancel_event: asyncio.Event,
        speak: bool,
        stt_elapsed_s: float | None = None,
    ) -> str:
        """Stream LLM deltas overlapped with Chatterbox TTS synthesis via an async queue."""
        self._turn_seq += 1
        turn_id = self._turn_seq
        persona_name = str(settings.get("persona_name") or "Luna")
        voice_id = str(settings.get("voice_id") or "velvet")
        provider_name = str(settings.get("llm_provider") or "ollama")

        splitter = SentenceSplitter()
        collected_parts: list[str] = []
        audio_started = False
        use_daily = self.runtime.daily_bot is not None

        t_start = time.perf_counter()
        llm_first_tok_s: float | None = None
        first_audio_s: float | None = None
        tts_chunks = 0

        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        producer_error: BaseException | None = None

        async def _enqueue_raw_chunk(raw_chunk: str) -> None:
            spoken = normalize_spoken_text(raw_chunk, persona_name=persona_name)
            if not spoken or cancel_event.is_set():
                return
            collected_parts.append(spoken)
            await self.send_json({"type": "assistant_delta", "text": spoken + " ", "turn_id": turn_id})
            if speak and not self._speaker_muted and not cancel_event.is_set():
                tts_queue.put_nowait(spoken)

        async def _produce_chunks() -> None:
            nonlocal llm_first_tok_s, producer_error
            try:
                async for delta in self.runtime.llm.stream_reply(
                    messages=messages,
                    settings=settings,
                    cancel_event=cancel_event,
                ):
                    if cancel_event.is_set():
                        break
                    if llm_first_tok_s is None and delta:
                        llm_first_tok_s = time.perf_counter() - t_start
                    for sentence in splitter.feed(delta):
                        if cancel_event.is_set():
                            break
                        await _enqueue_raw_chunk(sentence)

                if not cancel_event.is_set():
                    for tail in splitter.flush():
                        if cancel_event.is_set():
                            break
                        await _enqueue_raw_chunk(tail)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                producer_error = exc
            finally:
                tts_queue.put_nowait(None)

        producer_task = asyncio.create_task(_produce_chunks())
        try:
            while True:
                spoken = await tts_queue.get()
                if spoken is None or cancel_event.is_set():
                    break

                pcm_bytes, sr = await asyncio.to_thread(
                    self.runtime.tts.synthesize_pcm16,
                    spoken,
                    voice_id,
                    cancel_event,
                )
                if not pcm_bytes or cancel_event.is_set():
                    continue

                tts_chunks += 1
                if first_audio_s is None:
                    first_audio_s = time.perf_counter() - t_start

                if not audio_started:
                    audio_started = True
                    await self.send_json({"type": "state", "state": "speaking"})
                    if not use_daily:
                        await self.send_json({"type": "audio_start", "sample_rate": sr, "turn_id": turn_id})

                if use_daily and self.runtime.daily_bot is not None:
                    self.runtime.daily_bot.send_audio(pcm_bytes)
                else:
                    # Stream 48 KB slices (1.0s @ 24kHz PCM16) to minimize WebSocket frame gaps.
                    slice_size = 48000
                    for idx in range(0, len(pcm_bytes), slice_size):
                        if cancel_event.is_set():
                            break
                        await self.send_bytes(pcm_bytes[idx : idx + slice_size])
        finally:
            if not producer_task.done():
                producer_task.cancel()
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                pass

        if producer_error is not None and not cancel_event.is_set():
            raise producer_error

        if audio_started and not use_daily:
            await self.send_json({"type": "audio_end", "turn_id": turn_id})

        full_text = " ".join(collected_parts).strip()
        if full_text:
            await self.send_json({"type": "assistant_done", "text": full_text, "turn_id": turn_id})

        if not cancel_event.is_set():
            total_s = time.perf_counter() - t_start
            parts = []
            if stt_elapsed_s is not None:
                parts.append(f"stt={stt_elapsed_s:.2f}s")
            if llm_first_tok_s is not None:
                parts.append(f"llm_first_tok={llm_first_tok_s:.2f}s")
            if first_audio_s is not None:
                parts.append(f"first_audio={first_audio_s:.2f}s")
            parts.append(f"total={total_s:.2f}s (provider={provider_name}, tts_chunks={tts_chunks})")
            print("[turn] " + " | ".join(parts), flush=True)

        return full_text

    def _build_conversation_messages(self, settings: dict[str, Any], user_text: str) -> list[dict[str, str]]:
        memory = self.runtime.store.load_memory()
        memory_text = self.runtime.store.format_memory_for_prompt(memory)
        system_prompt = build_system_prompt(settings, memory_text)

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        recent = self.runtime.store.get_recent_history(limit=MAX_CONTEXT_MESSAGES)
        for item in recent:
            role = "assistant" if item.get("role") == "assistant" else "user"
            content = str(item.get("content", "")).strip()
            if content:
                messages.append({"role": role, "content": content})

        # Append the new user turn if not already the tail item
        if not recent or recent[-1].get("content") != user_text or recent[-1].get("role") != "user":
            messages.append({"role": "user", "content": user_text})
        return messages

    async def handle_start_call(self) -> None:
        await self.cancel_active_turn()
        self.session_id = uuid.uuid4().hex[:12]

        async def _run(cancel_event: asyncio.Event) -> None:
            await self.send_json({"type": "state", "state": "thinking"})
            settings = self.runtime.store.load_settings()
            memory = self.runtime.store.load_memory()
            memory_text = self.runtime.store.format_memory_for_prompt(memory)
            messages = build_greeting_messages(settings, memory_text)

            try:
                reply = await self._stream_llm_and_tts(
                    messages=messages,
                    settings=settings,
                    cancel_event=cancel_event,
                    speak=True,
                )
                if reply and not cancel_event.is_set():
                    self.runtime.store.append_chat_turn(
                        session_id=self.session_id,
                        role="assistant",
                        content=reply,
                        intensity=settings["intensity"],
                    )
            except LLMError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
            except Exception as exc:
                await self.send_json({"type": "error", "message": f"Call greeting failed: {exc}"})
            finally:
                if not cancel_event.is_set():
                    await self.send_json({"type": "state", "state": "listening"})

        self._spawn_turn(_run)

    async def handle_user_text(self, user_text: str, speak: bool = True) -> None:
        clean_user = user_text.strip()
        if not clean_user:
            return
        await self.cancel_active_turn()

        async def _run(cancel_event: asyncio.Event) -> None:
            await self.send_json({"type": "state", "state": "thinking"})
            settings = self.runtime.store.load_settings()
            self.runtime.store.append_chat_turn(
                session_id=self.session_id,
                role="user",
                content=clean_user,
                intensity=settings["intensity"],
            )
            self._turns_since_summary += 1
            self._has_unsummarized_turns = True

            messages = self._build_conversation_messages(settings, clean_user)
            try:
                reply = await self._stream_llm_and_tts(
                    messages=messages,
                    settings=settings,
                    cancel_event=cancel_event,
                    speak=speak,
                )
                if reply:
                    self.runtime.store.append_chat_turn(
                        session_id=self.session_id,
                        role="assistant",
                        content=reply,
                        intensity=settings["intensity"],
                    )
                if self._turns_since_summary >= MEMORY_UPDATE_EVERY_N_TURNS:
                    self._spawn_memory_summary()
            except LLMError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
            except Exception as exc:
                await self.send_json({"type": "error", "message": f"Reply failed: {exc}"})
            finally:
                if not cancel_event.is_set():
                    await self.send_json({"type": "state", "state": "listening"})

        self._spawn_turn(_run)

    async def handle_user_audio(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        await self.cancel_active_turn()

        async def _run(cancel_event: asyncio.Event) -> None:
            await self.send_json({"type": "state", "state": "thinking"})
            t_stt = time.perf_counter()
            try:
                transcript = await asyncio.to_thread(
                    self.runtime.stt.transcribe_pcm16,
                    pcm_bytes,
                    STT_SAMPLE_RATE,
                )
            except Exception as exc:
                await self.send_json({"type": "error", "message": f"Speech recognition error: {exc}"})
                await self.send_json({"type": "state", "state": "listening"})
                return
            stt_elapsed_s = time.perf_counter() - t_stt

            if not transcript or cancel_event.is_set():
                if not cancel_event.is_set():
                    await self.send_json({"type": "state", "state": "listening"})
                return

            await self.send_json({"type": "transcript", "text": transcript})

            settings = self.runtime.store.load_settings()
            self.runtime.store.append_chat_turn(
                session_id=self.session_id,
                role="user",
                content=transcript,
                intensity=settings["intensity"],
            )
            self._turns_since_summary += 1
            self._has_unsummarized_turns = True

            messages = self._build_conversation_messages(settings, transcript)
            try:
                reply = await self._stream_llm_and_tts(
                    messages=messages,
                    settings=settings,
                    cancel_event=cancel_event,
                    speak=True,
                    stt_elapsed_s=stt_elapsed_s,
                )
                if reply:
                    self.runtime.store.append_chat_turn(
                        session_id=self.session_id,
                        role="assistant",
                        content=reply,
                        intensity=settings["intensity"],
                    )
                if self._turns_since_summary >= MEMORY_UPDATE_EVERY_N_TURNS:
                    self._spawn_memory_summary()
            except LLMError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
            except Exception as exc:
                await self.send_json({"type": "error", "message": f"Reply failed: {exc}"})
            finally:
                if not cancel_event.is_set():
                    await self.send_json({"type": "state", "state": "listening"})

        self._spawn_turn(_run)

    async def handle_end_call(self) -> None:
        await self.cancel_active_turn()
        await self.send_json({"type": "state", "state": "idle"})
        self._spawn_memory_summary()

    async def close(self) -> None:
        await self.cancel_active_turn()
        if self._has_unsummarized_turns:
            await self.flush_memory_now()
        for bg in list(self._bg_tasks):
            if not bg.done():
                bg.cancel()


def _is_http_authorized(request: Request, config: AppConfig) -> bool:
    query_tok = request.query_params.get("token", "").strip()
    header_tok = request.headers.get("X-Auth-Token", "").strip()
    cookie_val = request.cookies.get(AUTH_COOKIE_NAME, "").strip()

    if query_tok and hmac.compare_digest(query_tok, config.session_token):
        return True
    if header_tok and hmac.compare_digest(header_tok, config.session_token):
        return True
    expected_cookie = _cookie_digest(config.session_token)
    if cookie_val and hmac.compare_digest(cookie_val, expected_cookie):
        return True
    return False


def _is_ws_authorized(websocket: WebSocket, config: AppConfig) -> bool:
    query_tok = websocket.query_params.get("token", "").strip()
    header_tok = websocket.headers.get("X-Auth-Token", "").strip()
    cookie_val = websocket.cookies.get(AUTH_COOKIE_NAME, "").strip()

    if query_tok and hmac.compare_digest(query_tok, config.session_token):
        return True
    if header_tok and hmac.compare_digest(header_tok, config.session_token):
        return True
    expected_cookie = _cookie_digest(config.session_token)
    if cookie_val and hmac.compare_digest(cookie_val, expected_cookie):
        return True
    return False


def create_app(
    config: AppConfig | None = None,
    store: MemoryStore | None = None,
    llm: LLMClient | None = None,
    stt: STTEngine | None = None,
    tts: TTSEngine | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application with injectable runtime components."""
    cfg = config or load_config()
    mem_store = store or MemoryStore(cfg.data_dir)
    llm_client = llm or LLMClient(cfg)
    stt_engine = stt or STTEngine(cfg.whisper_model_size)
    tts_engine = tts or TTSEngine(
        starter_voices_dir=cfg.starter_voices_dir,
        custom_voices_dir=mem_store.custom_voices_dir,
        previews_dir=mem_store.voice_previews_dir,
    )

    runtime = AppRuntime(
        config=cfg,
        store=mem_store,
        llm=llm_client,
        stt=stt_engine,
        tts=tts_engine,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if type(runtime.llm) is LLMClient:
            try:
                settings = runtime.store.load_settings()
                if str(settings.get("llm_provider", "ollama")).lower() == "ollama":
                    runtime.llm.start_background_ollama_warmup(
                        settings.get("llm_model") or runtime.config.ollama_model
                    )
            except Exception as exc:
                logger.warning("Startup Ollama GPU warmup skipped: %s", exc)
        yield
        for sess in list(runtime.active_sessions):
            await sess.close()
        for t in list(runtime.voice_design_tasks):
            if not t.done():
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        if hasattr(runtime.llm, "close"):
            await runtime.llm.close()
        if runtime.daily_bot is not None:
            runtime.daily_bot.stop()
            runtime.daily_bot = None
        if runtime.daily_room_name and cfg.daily_api_key:
            await delete_daily_room(cfg.daily_api_key, runtime.daily_room_name)
            runtime.daily_room_name = ""

    app = FastAPI(title="AI Companion Voice App", lifespan=lifespan)
    app.state.runtime = runtime

    def require_auth(request: Request) -> None:
        if not _is_http_authorized(request, runtime.config):
            raise HTTPException(status_code=401, detail="Authentication required.")

    # ------------------------------------------------------------------
    # Public routes: UI HTML, health probe, and PIN/token unlock
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def serve_index(request: Request) -> Response:
        index_path = runtime.config.ui_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="ui/index.html is missing.")

        html_content = index_path.read_text(encoding="utf-8")
        response = HTMLResponse(
            content=html_content,
            headers={"Cache-Control": "no-store"},
        )

        # If opened via the QR / tokenized link (`/?token=...`), immediately set an HttpOnly cookie.
        query_tok = request.query_params.get("token", "").strip()
        if query_tok and hmac.compare_digest(query_tok, runtime.config.session_token):
            response.set_cookie(
                key=AUTH_COOKIE_NAME,
                value=_cookie_digest(runtime.config.session_token),
                httponly=True,
                samesite="lax",
                max_age=7 * 24 * 3600,
            )
        return response

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/auth")
    async def authenticate(payload: AuthPayload, response: Response) -> dict[str, bool]:
        pin_ok = bool(payload.pin) and hmac.compare_digest(payload.pin.strip(), runtime.config.app_pin)
        tok_ok = bool(payload.token) and hmac.compare_digest(
            payload.token.strip(), runtime.config.session_token
        )
        if not (pin_ok or tok_ok):
            raise HTTPException(status_code=401, detail="Invalid PIN or access token.")

        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=_cookie_digest(runtime.config.session_token),
            httponly=True,
            samesite="lax",
            max_age=7 * 24 * 3600,
        )
        return {"ok": True}

    # ------------------------------------------------------------------
    # Protected REST API
    # ------------------------------------------------------------------
    @app.get("/api/bootstrap", dependencies=[Depends(require_auth)])
    async def bootstrap() -> dict[str, Any]:
        settings = runtime.store.load_settings()
        voices = runtime.tts.list_voices()
        if voices and not any(v["id"] == settings["voice_id"] for v in voices):
            settings = runtime.store.save_settings({"voice_id": voices[0]["id"]})

        memory = runtime.store.load_memory()
        history = runtime.store.get_recent_history(limit=30)
        return {
            "settings": settings,
            "providers": runtime.config.provider_status(),
            "gpu": _detect_gpu_status(),
            "daily_enabled": bool(runtime.config.daily_api_key and is_daily_sdk_available()),
            "daily_key_present": bool(runtime.config.daily_api_key),
            "voices": voices,
            "history": history,
            "memory": memory,
            "warning": _provider_warning(settings),
            "data_dir": str(runtime.config.data_dir),
            "ws_token": runtime.config.session_token,
        }

    @app.post("/api/settings", dependencies=[Depends(require_auth)])
    async def update_settings(payload: SettingsUpdatePayload) -> dict[str, Any]:
        updates = {k: v for k, v in payload.model_dump().items() if v is not None}
        saved = runtime.store.save_settings(updates)
        return {
            "settings": saved,
            "warning": _provider_warning(saved),
        }

    @app.get("/api/voices", dependencies=[Depends(require_auth)])
    async def list_voices() -> dict[str, Any]:
        return {"voices": runtime.tts.list_voices()}

    @app.get("/api/voices/{voice_id}/preview", dependencies=[Depends(require_auth)])
    async def preview_voice(voice_id: str) -> FileResponse:
        try:
            preview_path = await asyncio.to_thread(runtime.tts.get_or_create_preview, voice_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Preview generation failed: {exc}") from exc
        return FileResponse(preview_path, media_type="audio/wav")

    @app.post("/api/voices/clone", dependencies=[Depends(require_auth)])
    async def clone_voice(
        file: UploadFile = File(...),
        name: str = Form(""),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            created = await asyncio.to_thread(
                runtime.tts.save_custom_voice,
                file.filename or "sample.wav",
                raw_bytes,
                name,
            )
        except VoiceValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to process voice clip: {exc}") from exc
        return {"voice": created}

    @app.post("/api/voices/design", status_code=202, dependencies=[Depends(require_auth)])
    async def design_voice(payload: VoiceDesignPayload) -> dict[str, Any]:
        clean_name = payload.name.strip()[:40]
        clean_desc = payload.description.strip()[:400]
        if not clean_name:
            raise HTTPException(status_code=400, detail="Please enter a voice name.")
        if len(clean_desc) < 6:
            raise HTTPException(
                status_code=400,
                detail="Please describe the voice (at least 6 characters).",
            )

        finished_ids = [
            jid for jid, item in runtime.voice_design_jobs.items() if item.get("status") != "running"
        ]
        if len(finished_ids) > 20:
            for jid in finished_ids[:-19]:
                runtime.voice_design_jobs.pop(jid, None)

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "stage": "Starting voice design...",
            "voice": None,
            "voices": None,
            "error": "",
        }
        runtime.voice_design_jobs[job_id] = job

        def _update_stage(stage: str) -> None:
            job["stage"] = stage

        async def _worker() -> None:
            try:
                created = await asyncio.to_thread(
                    runtime.tts.design_custom_voice,
                    clean_name,
                    clean_desc,
                    payload.sample_text,
                    payload.language,
                    runtime.config.hf_token,
                    _update_stage,
                )
                job["voice"] = created
                job["voices"] = runtime.tts.list_voices()
                job["stage"] = "Done"
                job["status"] = "done"
            except Exception as exc:
                logger.exception("Voice design job %s failed: %s", job_id, exc)
                job["error"] = str(exc)
                job["status"] = "error"

        task = asyncio.create_task(_worker())
        runtime.voice_design_tasks.add(task)
        task.add_done_callback(lambda t: runtime.voice_design_tasks.discard(t))

        return {
            "job_id": job_id,
            "status": job["status"],
            "stage": job["stage"],
        }

    @app.get("/api/voices/design/{job_id}", dependencies=[Depends(require_auth)])
    async def get_design_voice_status(job_id: str) -> dict[str, Any]:
        job = runtime.voice_design_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Voice design job not found.")
        return job

    @app.delete("/api/voices/{voice_id}", dependencies=[Depends(require_auth)])
    async def delete_voice(voice_id: str) -> dict[str, Any]:
        try:
            deleted = runtime.tts.delete_custom_voice(voice_id)
        except VoiceValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Custom voice '{voice_id}' not found.")

        settings = runtime.store.load_settings()
        voices = runtime.tts.list_voices()
        if settings.get("voice_id") == voice_id and voices:
            settings = runtime.store.save_settings({"voice_id": voices[0]["id"]})
        return {"deleted": True, "settings": settings, "voices": voices}

    @app.get("/api/memory", dependencies=[Depends(require_auth)])
    async def get_memory() -> dict[str, Any]:
        return {"memory": runtime.store.load_memory()}

    @app.put("/api/memory", dependencies=[Depends(require_auth)])
    async def put_memory(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Memory payload must be a JSON object.")
        saved = runtime.store.save_memory(body)
        return {"memory": saved}

    @app.post("/api/memory/summarize", dependencies=[Depends(require_auth)])
    async def summarize_memory_now() -> dict[str, Any]:
        settings = runtime.store.load_settings()
        current_memory = runtime.store.load_memory()
        recent = runtime.store.get_recent_history(limit=30)
        if not recent:
            return {"memory": current_memory}
        try:
            updated = await runtime.llm.summarize_memory(current_memory, recent, settings)
        except LLMError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        saved = runtime.store.save_memory(updated)
        return {"memory": saved}

    @app.delete("/api/memory", dependencies=[Depends(require_auth)])
    async def forget_memory() -> dict[str, Any]:
        fresh = runtime.store.forget_everything()
        return {"memory": fresh}

    # ------------------------------------------------------------------
    # Optional Daily.co WebRTC endpoints
    # ------------------------------------------------------------------
    @app.post("/api/daily/session", dependencies=[Depends(require_auth)])
    async def start_daily_session() -> dict[str, str]:
        if not runtime.config.daily_api_key:
            raise HTTPException(status_code=400, detail="DAILY_API_KEY is not configured.")
        if not is_daily_sdk_available():
            raise HTTPException(
                status_code=400,
                detail="`daily-python` is not installed in this environment.",
            )

        if runtime.daily_bot is not None:
            runtime.daily_bot.stop()
            runtime.daily_bot = None
        if runtime.daily_room_name:
            await delete_daily_room(runtime.config.daily_api_key, runtime.daily_room_name)
            runtime.daily_room_name = ""

        settings = runtime.store.load_settings()
        try:
            room_info = await create_daily_room_and_tokens(
                api_key=runtime.config.daily_api_key,
                persona_name=settings.get("persona_name", "Luna"),
            )
        except DailyError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        loop = asyncio.get_running_loop()

        async def _on_daily_utterance(pcm: bytes) -> None:
            sess = runtime.daily_ws_session
            if sess is not None:
                await sess.handle_user_audio(pcm)

        async def _on_daily_barge_in() -> None:
            sess = runtime.daily_ws_session
            if sess is not None:
                await sess.cancel_active_turn()
                await sess.send_json({"type": "interrupted"})
                await sess.send_json({"type": "state", "state": "listening"})

        bot = DailyBotSession(
            room_url=room_info["room_url"],
            bot_token=room_info["bot_token"],
            loop=loop,
            on_utterance=_on_daily_utterance,
            on_barge_in=_on_daily_barge_in,
            vad_threshold=float(settings.get("vad_threshold", 0.55)),
            vad_silence_ms=int(settings.get("vad_silence_ms", 650)),
        )
        try:
            await asyncio.to_thread(bot.start)
        except Exception as exc:
            await delete_daily_room(runtime.config.daily_api_key, room_info["room_name"])
            raise HTTPException(status_code=500, detail=f"Daily bot failed to join: {exc}") from exc

        runtime.daily_bot = bot
        runtime.daily_room_name = room_info["room_name"]
        return {
            "room_url": room_info["room_url"],
            "token": room_info["user_token"],
            "room_name": room_info["room_name"],
        }

    @app.delete("/api/daily/session", dependencies=[Depends(require_auth)])
    async def stop_daily_session() -> dict[str, bool]:
        if runtime.daily_bot is not None:
            runtime.daily_bot.stop()
            runtime.daily_bot = None
        if runtime.daily_room_name and runtime.config.daily_api_key:
            await delete_daily_room(runtime.config.daily_api_key, runtime.daily_room_name)
            runtime.daily_room_name = ""
        return {"ok": True}

    # ------------------------------------------------------------------
    # WebSocket Voice & Text Loop
    # ------------------------------------------------------------------
    @app.websocket("/ws")
    async def voice_ws(websocket: WebSocket) -> None:
        if not _is_ws_authorized(websocket, runtime.config):
            await websocket.accept()
            await websocket.close(code=4401, reason="Unauthorized")
            return

        await websocket.accept()
        session = ConversationSession(runtime=runtime, websocket=websocket)
        runtime.active_sessions.add(session)
        runtime.daily_ws_session = session

        await session.send_json({"type": "state", "state": "idle", "session_id": session.session_id})

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    await session.handle_user_audio(msg["bytes"])
                    continue

                raw_text = msg.get("text")
                if raw_text is None:
                    continue

                try:
                    import json

                    event = json.loads(raw_text)
                except Exception:
                    continue

                if not isinstance(event, dict):
                    continue

                ev_type = str(event.get("type", "")).lower()
                if ev_type == "ping":
                    await session.send_json({"type": "pong"})
                elif ev_type == "start_call":
                    await session.handle_start_call()
                elif ev_type == "end_call":
                    await session.handle_end_call()
                elif ev_type == "interrupt":
                    await session.cancel_active_turn()
                    await session.send_json({"type": "interrupted"})
                    await session.send_json({"type": "state", "state": "listening"})
                elif ev_type == "speaker_mute":
                    session._speaker_muted = bool(event.get("muted", False))
                elif ev_type == "text_message":
                    await session.handle_user_text(
                        user_text=str(event.get("text", "")),
                        speak=bool(event.get("speak", True)),
                    )
        except WebSocketDisconnect:
            pass
        finally:
            if runtime.daily_ws_session is session:
                runtime.daily_ws_session = None
            runtime.active_sessions.discard(session)
            await session.close()

    return app


app = create_app()
