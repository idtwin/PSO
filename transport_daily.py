"""
transport_daily.py — Optional Daily.co WebRTC room & audio bridge.

When `DAILY_API_KEY` is configured (and `daily-python` is installed), Daily provides
production-grade WebRTC echo cancellation, jitter buffering, and NAT/firewall traversal
for mobile networks, while keeping the WebSocket channel open for live transcripts,
settings updates, and state sync.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from typing import Any, Awaitable, Callable

import httpx
import numpy as np

from config import STT_SAMPLE_RATE, TTS_SAMPLE_RATE

DAILY_API_BASE = "https://api.daily.co/v1"
_DAILY_INIT_LOCK = threading.Lock()
_DAILY_INITIALIZED = False


def _ensure_daily_init() -> None:
    global _DAILY_INITIALIZED
    with _DAILY_INIT_LOCK:
        if not _DAILY_INITIALIZED:
            import daily  # type: ignore

            daily.Daily.init()
            _DAILY_INITIALIZED = True


class DailyError(RuntimeError):
    """Raised when Daily room/token creation or daily-python setup fails."""


def is_daily_sdk_available() -> bool:
    try:
        import daily  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


async def create_daily_room_and_tokens(
    api_key: str,
    persona_name: str = "Luna",
    ttl_seconds: int = 4 * 3600,
) -> dict[str, str]:
    """Create an ephemeral private Daily room plus user and bot meeting tokens."""
    if not api_key:
        raise DailyError("DAILY_API_KEY is not configured.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    expires_at = int(time.time()) + ttl_seconds

    async with httpx.AsyncClient(timeout=20.0) as client:
        room_resp = await client.post(
            f"{DAILY_API_BASE}/rooms",
            headers=headers,
            json={
                "privacy": "private",
                "properties": {
                    "exp": expires_at,
                    "enable_chat": False,
                    "start_video_off": True,
                    "start_audio_off": False,
                },
            },
        )
        if room_resp.status_code >= 400:
            raise DailyError(f"Failed to create Daily room ({room_resp.status_code}): {room_resp.text}")

        room_data = room_resp.json()
        room_name = room_data["name"]
        room_url = room_data["url"]

        user_tok_resp = await client.post(
            f"{DAILY_API_BASE}/meeting-tokens",
            headers=headers,
            json={
                "properties": {
                    "room_name": room_name,
                    "exp": expires_at,
                    "user_name": "You",
                    "is_owner": False,
                }
            },
        )
        if user_tok_resp.status_code >= 400:
            raise DailyError(
                f"Failed to mint Daily user token ({user_tok_resp.status_code}): {user_tok_resp.text}"
            )

        bot_tok_resp = await client.post(
            f"{DAILY_API_BASE}/meeting-tokens",
            headers=headers,
            json={
                "properties": {
                    "room_name": room_name,
                    "exp": expires_at,
                    "user_name": persona_name,
                    "is_owner": True,
                }
            },
        )
        if bot_tok_resp.status_code >= 400:
            raise DailyError(
                f"Failed to mint Daily bot token ({bot_tok_resp.status_code}): {bot_tok_resp.text}"
            )

    return {
        "room_name": room_name,
        "room_url": room_url,
        "user_token": user_tok_resp.json()["token"],
        "bot_token": bot_tok_resp.json()["token"],
    }


async def delete_daily_room(api_key: str, room_name: str) -> None:
    if not api_key or not room_name:
        return
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.delete(f"{DAILY_API_BASE}/rooms/{room_name}", headers=headers)
    except Exception:
        pass


class DailyBotSession:
    """
    Connects the Python companion backend to a Daily WebRTC room via `daily-python`.

    Audio flow:
      - Remote browser mic -> Daily room -> `speaker_device.read_frames()` (16kHz PCM)
        -> lightweight energy/hangover VAD -> `on_utterance(pcm_bytes)` callback
      - `send_audio(pcm_24k)` -> 20ms frame queue -> `mic_device.write_frames()` -> browser
    """

    def __init__(
        self,
        room_url: str,
        bot_token: str,
        loop: asyncio.AbstractEventLoop,
        on_utterance: Callable[[bytes], Awaitable[None]],
        on_barge_in: Callable[[], Awaitable[None]],
        vad_threshold: float = 0.55,
        vad_silence_ms: int = 650,
    ) -> None:
        if not is_daily_sdk_available():
            raise DailyError(
                "`daily-python` is not installed. Run `pip install daily-python` in Colab to use Daily WebRTC."
            )

        self.room_url = room_url
        self.bot_token = bot_token
        self.loop = loop
        self.on_utterance = on_utterance
        self.on_barge_in = on_barge_in

        # Map 0.15..0.95 UI sensitivity into a practical int16 RMS threshold (~0.008..0.045)
        self.rms_threshold = 0.006 + (float(vad_threshold) * 0.032)
        self.hangover_frames = max(12, int(vad_silence_ms / 20))

        self._stop_event = threading.Event()
        self._out_queue: queue.Queue[bytes] = queue.Queue()
        self._bot_speaking = threading.Event()
        self._client: Any = None
        self._mic_device: Any = None
        self._speaker_device: Any = None
        self._reader_thread: threading.Thread | None = None
        self._writer_thread: threading.Thread | None = None

    def start(self) -> None:
        import daily  # type: ignore

        _ensure_daily_init()
        self._mic_device = daily.Daily.create_microphone_device(
            "bot-mic",
            sample_rate=TTS_SAMPLE_RATE,
            channels=1,
        )
        self._speaker_device = daily.Daily.create_speaker_device(
            "bot-speaker",
            sample_rate=STT_SAMPLE_RATE,
            channels=1,
        )
        daily.Daily.select_speaker_device("bot-speaker")

        class _Handler(daily.EventHandler):
            def on_error(self_handler, message: str) -> None:
                print(f"[Daily Error] {message}")

        self._client = daily.CallClient(event_handler=_Handler())
        self._client.join(
            meeting_url=self.room_url,
            meeting_token=self.bot_token,
            client_settings={
                "inputs": {
                    "camera": False,
                    "microphone": {
                        "isEnabled": True,
                        "settings": {"deviceId": "bot-mic"},
                    },
                }
            },
        )

        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._writer_thread = threading.Thread(target=self._write_loop, daemon=True)
        self._reader_thread.start()
        self._writer_thread.start()

    def send_audio(self, pcm24k_bytes: bytes) -> None:
        """Queue 24kHz mono PCM16 bytes into 20ms frames for Daily playback."""
        chunk_bytes = int(TTS_SAMPLE_RATE * 0.02) * 2  # 480 samples * 2 bytes = 960 bytes
        usable = len(pcm24k_bytes) - (len(pcm24k_bytes) % 2)
        for idx in range(0, usable, chunk_bytes):
            self._out_queue.put(pcm24k_bytes[idx : idx + chunk_bytes])

    def interrupt(self) -> None:
        """Drop any pending audio frames immediately on barge-in."""
        self._bot_speaking.clear()
        while True:
            try:
                self._out_queue.get_nowait()
            except queue.Empty:
                break

    def _read_loop(self) -> None:
        frames_per_block = int(STT_SAMPLE_RATE * 0.02)  # 320 samples (20ms at 16kHz)
        speech_buf: list[bytes] = []
        in_speech = False
        silence_count = 0
        barge_streak = 0

        while not self._stop_event.is_set():
            try:
                chunk = self._speaker_device.read_frames(frames_per_block)
            except Exception:
                time.sleep(0.02)
                continue

            if not chunk:
                time.sleep(0.01)
                continue

            samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

            if rms >= self.rms_threshold:
                if self._bot_speaking.is_set():
                    barge_streak += 1
                    if barge_streak >= 3:
                        self.interrupt()
                        asyncio.run_coroutine_threadsafe(self.on_barge_in(), self.loop)
                        barge_streak = 0
                in_speech = True
                silence_count = 0
                speech_buf.append(chunk)
            else:
                barge_streak = 0
                if in_speech:
                    speech_buf.append(chunk)
                    silence_count += 1
                    if silence_count >= self.hangover_frames:
                        utterance = b"".join(speech_buf)
                        speech_buf.clear()
                        in_speech = False
                        silence_count = 0
                        asyncio.run_coroutine_threadsafe(self.on_utterance(utterance), self.loop)

    def _write_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                frame = self._out_queue.get(timeout=0.05)
            except queue.Empty:
                self._bot_speaking.clear()
                continue

            self._bot_speaking.set()
            try:
                self._mic_device.write_frames(frame)
            except Exception:
                pass
            time.sleep(0.019)

    def stop(self) -> None:
        self._stop_event.set()
        self.interrupt()
        if self._client is not None:
            try:
                self._client.leave()
            except Exception:
                pass
            try:
                self._client.release()
            except Exception:
                pass
            self._client = None
