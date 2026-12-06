"""
stt.py — faster-whisper speech-to-text engine with silence/hallucination filtering.

By default loads `small.en` in float16 on Colab's T4 GPU (~1 GB VRAM) and runs
post-VAD utterance transcription in ~150-250ms per turn.
"""

from __future__ import annotations

import threading
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from config import STT_SAMPLE_RATE, WHISPER_MODEL_SIZE

# Common phantom phrases Whisper outputs on near-silent noise bursts.
_PHANTOM_PHRASES = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks for watching",
        "thanks for watching.",
        "you",
        "bye",
        "bye.",
        "mbc",
        "...",
    }
)


class STTEngine:
    """Thread-safe wrapper around `faster_whisper.WhisperModel`."""

    def __init__(self, model_size: str = WHISPER_MODEL_SIZE) -> None:
        self.model_size = model_size
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        """Lazy-load WhisperModel on CUDA (T4 GPU) or CPU fallback."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            import torch
            from faster_whisper import WhisperModel

            if torch.cuda.is_available():
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cuda",
                        compute_type="float16",
                    )
                    return self._model
                except Exception:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cuda",
                        compute_type="int8_float16",
                    )
                    return self._model

            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
            return self._model

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = STT_SAMPLE_RATE) -> str:
        """
        Transcribe mono 16-bit little-endian PCM bytes into English text.

        Drops clips shorter than 0.25s or quieter than RMS 0.004 to prevent
        Whisper from hallucinating text on microphone static.
        """
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable < 2:
            return ""

        audio = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        duration_s = len(audio) / float(sample_rate or STT_SAMPLE_RATE)
        if duration_s < 0.25:
            return ""

        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < 0.004:
            return ""

        if sample_rate != STT_SAMPLE_RATE and sample_rate > 0:
            divisor = gcd(STT_SAMPLE_RATE, sample_rate)
            audio = resample_poly(audio, STT_SAMPLE_RATE // divisor, sample_rate // divisor).astype(
                np.float32
            )

        model = self.load()
        with self._lock:
            segments, _ = model.transcribe(
                audio,
                language="en",
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
            )
            parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]

        transcript = " ".join(parts).strip()
        if not transcript:
            return ""

        if rms < 0.015 and transcript.lower() in _PHANTOM_PHRASES:
            return ""

        return transcript
