"""
stt.py — faster-whisper speech-to-text engine with silence/hallucination filtering.

By default loads `small.en` in float16 on Colab's T4 GPU (~1 GB VRAM) and runs
post-VAD utterance transcription in ~150-250ms per turn.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import site
import sys
import threading
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from config import STT_SAMPLE_RATE, WHISPER_MODEL_SIZE

logger = logging.getLogger("ai_companion")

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


def _preload_cuda12_libs() -> bool:
    """
    Preload pip-installed CUDA 12 shared libraries on Linux/Colab with RTLD_GLOBAL.

    CTranslate2 (`faster-whisper`) lazy-loads `libcublas.so.12` via `dlopen` at inference
    time, which fails in Google Colab unless registered with ldconfig or preloaded globally.
    """
    if not sys.platform.startswith("linux"):
        return True

    search_roots: list[str] = []
    try:
        search_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_sp = site.getusersitepackages()
        if user_sp:
            search_roots.append(user_sp)
    except Exception:
        pass
    search_roots.extend(glob.glob("/usr/local/lib/python*/dist-packages"))

    rel_libs = (
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cublas/lib/libcublas.so.12",
        "nvidia/cudnn/lib/libcudnn.so.9",
        "nvidia/cudnn/lib/libcudnn_ops.so.9",
        "nvidia/cudnn/lib/libcudnn_cnn.so.9",
    )

    loaded_cublas = False
    for rel in rel_libs:
        for root in dict.fromkeys(search_roots):
            candidate = Path(root) / rel
            if candidate.exists():
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    if rel.endswith("libcublas.so.12"):
                        loaded_cublas = True
                    break
                except OSError:
                    continue

    if not loaded_cublas:
        try:
            ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
            loaded_cublas = True
        except OSError:
            loaded_cublas = False

    return loaded_cublas


class STTEngine:
    """Thread-safe wrapper around `faster_whisper.WhisperModel`."""

    def __init__(self, model_size: str = WHISPER_MODEL_SIZE) -> None:
        self.model_size = model_size
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> Any:
        """Lazy-load WhisperModel on CUDA (T4/L4/A100) or CPU int8 fallback."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            import torch
            from faster_whisper import WhisperModel

            if torch.cuda.is_available() and _preload_cuda12_libs():
                for compute_type in ("int8_float16", "float16"):
                    try:
                        self._model = WhisperModel(
                            self.model_size,
                            device="cuda",
                            compute_type=compute_type,
                        )
                        print(f"[stt] Whisper {self.model_size} loaded on cuda ({compute_type})", flush=True)
                        return self._model
                    except Exception as exc:
                        logger.warning("Whisper CUDA (%s) failed: %s", compute_type, exc)

            self._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )
            print(f"[stt] Whisper {self.model_size} loaded on cpu (int8)", flush=True)
            return self._model

    def _run_transcribe(self, model: Any, audio: np.ndarray) -> str:
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate: int = STT_SAMPLE_RATE) -> str:
        """
        Transcribe mono 16-bit little-endian PCM bytes into English text.

        Drops clips shorter than 0.25s or quieter than RMS 0.004 to prevent
        Whisper from hallucinating text on microphone static. Automatically falls back
        to CPU int8 if CUDA shared libraries fail during inference.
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
            try:
                transcript = self._run_transcribe(model, audio)
            except (RuntimeError, OSError) as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("cublas", "cudnn", "cuda", ".so")):
                    logger.warning("Whisper CUDA runtime error (%s); reloading on CPU int8.", exc)
                    from faster_whisper import WhisperModel

                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                    )
                    transcript = self._run_transcribe(self._model, audio)
                else:
                    raise

        if not transcript:
            return ""

        if rms < 0.015 and transcript.lower() in _PHANTOM_PHRASES:
            return ""

        return transcript
