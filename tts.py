"""
tts.py — Chatterbox TTS Turbo engine, speaker conditional cache, and voice cloning validator.

Highlights:
  - Uses ChatterboxTurboTTS (350M) in CUDA float16 on T4 (never requires flash-attn).
  - Caches speaker conditionals (`model.conds`) per reference WAV so voice turns skip
    re-encoding the reference clip on every sentence.
  - Supports Voice Gallery previews cached under `/MyDrive/AI_Companion/voice_previews/`.
  - Validates custom 3-15s (recommended 5-10s) WAV/MP3 uploads, normalizes to 24kHz mono
    PCM16 WAV, and stores them under `/MyDrive/AI_Companion/custom_voices/`.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from config import (
    BASE_DIR,
    TTS_SAMPLE_RATE,
    VOICE_MAX_BYTES,
    VOICE_MAX_SECONDS,
    VOICE_MIN_SECONDS,
)

QWEN_VOICE_DESIGN_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
QWEN_VENV_DIR = Path(tempfile.gettempdir()) / "pso_qwen_tts_venv"
DEFAULT_DESIGN_SAMPLE_TEXT = (
    "Hey there, it is so good to hear your voice tonight. Tell me everything about "
    "your day because I really missed talking with you."
)


def _trim_silences_for_cloning(
    audio: np.ndarray,
    sr: int,
    max_duration_s: float = 9.5,
) -> np.ndarray:
    """
    Remove leading/trailing dead air, compress long pauses (>0.30s -> 0.18s),
    and keep reference WAVs inside Chatterbox Turbo's 10s `DEC_COND_LEN` window.
    """
    mono = np.asarray(audio, dtype=np.float32).squeeze()
    if sr <= 0 or mono.size == 0:
        return mono

    hop = max(1, int(round(0.02 * sr)))  # 20ms frame
    n_frames = mono.size // hop
    max_samples = max(1, int(round(max_duration_s * sr)))

    def _cap_and_fade(sig: np.ndarray, tail_fade_s: float = 0.025) -> np.ndarray:
        out = sig[:max_samples].copy()
        lead_fade = min(int(round(0.015 * sr)), out.size // 4)
        tail_fade = min(int(round(tail_fade_s * sr)), out.size // 4)
        if lead_fade > 0:
            out[:lead_fade] *= np.linspace(0.0, 1.0, lead_fade, dtype=np.float32)
        if tail_fade > 0:
            out[-tail_fade:] *= np.linspace(1.0, 0.0, tail_fade, dtype=np.float32)
        return out.astype(np.float32)

    if n_frames == 0:
        return _cap_and_fade(mono)

    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = frame_rms >= 0.012

    if not np.any(active):
        return _cap_and_fade(mono)

    margin_frames = max(1, int(round(0.06 / 0.02)))  # 60ms edge pad
    first_idx = int(np.argmax(active))
    last_idx = int(len(active) - 1 - np.argmax(active[::-1]))
    trim_start_frame = max(0, first_idx - margin_frames)
    trim_end_frame = min(n_frames, last_idx + 1 + margin_frames)

    gap_trigger_frames = int(round(0.30 / 0.02))  # 15 frames (>0.30s)
    left_keep = 4
    right_keep = 5

    keep_segments: list[np.ndarray] = []
    seg_start_frame = trim_start_frame
    idx = first_idx
    while idx <= last_idx:
        if active[idx]:
            idx += 1
            continue
        gap_start = idx
        while idx <= last_idx and not active[idx]:
            idx += 1
        gap_end = idx
        if gap_end - gap_start > gap_trigger_frames:
            cut_end = min(gap_end, gap_start + left_keep) * hop
            chunk = mono[seg_start_frame * hop : cut_end].copy()
            keep_segments.append(chunk)
            seg_start_frame = max(gap_start + left_keep, gap_end - right_keep)

    tail_end_sample = len(mono) if trim_end_frame >= n_frames else trim_end_frame * hop
    keep_segments.append(mono[seg_start_frame * hop : tail_end_sample].copy())

    splice_fade = min(int(round(0.015 * sr)), hop)
    if len(keep_segments) == 1:
        assembled = keep_segments[0]
    else:
        ramped: list[np.ndarray] = []
        for s_idx, seg in enumerate(keep_segments):
            if seg.size == 0:
                continue
            seg_c = seg.copy()
            fade_len = min(splice_fade, seg_c.size // 4)
            if fade_len > 0:
                ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                if s_idx > 0:
                    seg_c[:fade_len] *= ramp
                if s_idx < len(keep_segments) - 1:
                    seg_c[-fade_len:] *= ramp[::-1]
            ramped.append(seg_c)
        assembled = (
            np.concatenate(ramped)
            if ramped
            else mono[trim_start_frame * hop : tail_end_sample]
        )

    if float(assembled.size) / float(sr) < 3.0:
        return _cap_and_fade(mono)

    return _cap_and_fade(assembled)


def _cast_float32_audio(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.dtype == np.float64:
        return val.astype(np.float32)
    if hasattr(val, "dtype") and str(val.dtype) == "torch.float64" and hasattr(val, "float"):
        return val.float()
    return val


def _wrap_float32_fn(fn: Any) -> Any:
    if getattr(fn, "_pso_float_patched", False):
        return fn

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return _cast_float32_audio(fn(*args, **kwargs))

    _wrapped._pso_float_patched = True  # type: ignore[attr-defined]
    return _wrapped


def _patch_chatterbox_numpy2_float32(tts_turbo_mod: Any = None, model: Any = None) -> None:
    """
    Work around NumPy 2.x (NEP 50) float32 * np.float64 -> float64 promotion in Chatterbox.

    In Python 3.13 / NumPy 2.x, `pyloudnorm` returns a `np.float64` scalar, promoting
    reference WAV arrays from `float32` to `float64` and causing PyTorch's S3Tokenizer
    to raise `expected scalar type Float but found Double`.
    """
    try:
        import pyloudnorm as ln  # type: ignore

        meter_cls = getattr(ln, "Meter", None)
        orig_int = getattr(meter_cls, "integrated_loudness", None)
        if orig_int is not None and not getattr(orig_int, "_pso_float_patched", False):
            @functools.wraps(orig_int)
            def _patched_integrated(self_meter: Any, data: Any) -> float:
                return float(orig_int(self_meter, data))

            _patched_integrated._pso_float_patched = True  # type: ignore[attr-defined]
            meter_cls.integrated_loudness = _patched_integrated  # type: ignore[method-assign]

        norm_mod = getattr(ln, "normalize", None)
        orig_norm = getattr(norm_mod, "loudness", None)
        if orig_norm is not None and not getattr(orig_norm, "_pso_float_patched", False):
            @functools.wraps(orig_norm)
            def _patched_loudness(data: Any, input_loudness: Any, target_loudness: Any) -> Any:
                out = orig_norm(data, float(input_loudness), float(target_loudness))
                if isinstance(data, np.ndarray) and data.dtype == np.float32:
                    return _cast_float32_audio(out)
                return out

            _patched_loudness._pso_float_patched = True  # type: ignore[attr-defined]
            norm_mod.loudness = _patched_loudness
    except ImportError:
        pass

    if tts_turbo_mod is not None and callable(getattr(tts_turbo_mod, "norm_loudness", None)):
        tts_turbo_mod.norm_loudness = _wrap_float32_fn(tts_turbo_mod.norm_loudness)

    if model is not None:
        cls = model.__class__
        if callable(getattr(cls, "norm_loudness", None)):
            cls.norm_loudness = _wrap_float32_fn(cls.norm_loudness)
        if "norm_loudness" in getattr(model, "__dict__", {}) and callable(model.norm_loudness):
            model.norm_loudness = _wrap_float32_fn(model.norm_loudness)


def _no_grad_ctx() -> Any:
    try:
        import torch

        return torch.no_grad()
    except ImportError:
        return contextlib.nullcontext()


def _release_cuda_cache() -> None:
    """Release unreferenced CUDA cached blocks to minimize VRAM fragmentation on T4."""
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class VoiceValidationError(ValueError):
    """Raised when an uploaded voice clone sample fails format/duration/audio checks."""


def _qwen_venv_python(venv_dir: Path | None = None) -> Path:
    target = venv_dir or QWEN_VENV_DIR
    if sys.platform.startswith("win"):
        return target / "Scripts" / "python.exe"
    return target / "bin" / "python"


def _ensure_qwen_voice_design_python(progress_cb: Callable[[str], None] | None = None) -> str:
    """Create or reuse an isolated venv with `qwen-tts` so Chatterbox dependencies stay untouched."""
    venv_dir = QWEN_VENV_DIR
    venv_py = _qwen_venv_python(venv_dir)
    if venv_py.exists():
        chk = subprocess.run(
            [str(venv_py), "-c", "import qwen_tts"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if chk.returncode == 0:
            return str(venv_py)

    # Clean up any stale or half-created venv before rebuilding it cleanly.
    if venv_dir.exists():
        shutil.rmtree(venv_dir, ignore_errors=True)

    if progress_cb is not None:
        progress_cb("Installing Qwen3-TTS into isolated environment (first time takes ~1 min)...")

    if sys.platform.startswith("linux") and not shutil.which("sox"):
        euid_fn = getattr(os, "geteuid", None)
        if callable(euid_fn) and euid_fn() == 0:
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq", "sox", "libsox-fmt-all"], check=False)

    res = subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(venv_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        tail = "\n".join((res.stderr or res.stdout or "").splitlines()[-8:])
        raise RuntimeError(f"Failed to create Qwen3-TTS venv: {tail}")

    uv_bin = shutil.which("uv")
    if uv_bin:
        install_cmd = [uv_bin, "pip", "install", "-q", "--python", str(venv_py), "qwen-tts"]
    else:
        pip_chk = subprocess.run(
            [str(venv_py), "-m", "pip", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if pip_chk.returncode == 0:
            install_cmd = [str(venv_py), "-m", "pip", "install", "-q", "qwen-tts"]
        else:
            install_cmd = [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--prefix",
                str(venv_dir),
                "qwen-tts",
            ]

    pip_res = subprocess.run(
        install_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if pip_res.returncode != 0:
        tail = "\n".join((pip_res.stderr or pip_res.stdout or "").splitlines()[-10:])
        raise RuntimeError(f"Failed to install qwen-tts in isolated venv: {tail}")

    chk = subprocess.run(
        [str(venv_py), "-c", "import qwen_tts"],
        capture_output=True,
        text=True,
        check=False,
    )
    if chk.returncode != 0:
        tail = "\n".join((chk.stderr or chk.stdout or "").splitlines()[-8:])
        raise RuntimeError(f"qwen-tts import failed after install: {tail}")

    return str(venv_py)


def _run_qwen_voice_design_subprocess(
    python_bin: str,
    instruct: str,
    sample_text: str,
    output_wav: Path,
    language: str = "English",
    hf_token: str = "",
    timeout_s: float = 420.0,
) -> None:
    """Invoke `scripts/design_voice_qwen.py` in an isolated process so all VRAM frees on exit."""
    script_path = BASE_DIR / "scripts" / "design_voice_qwen.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Qwen3-TTS worker script missing: {script_path}")

    env = os.environ.copy()
    if hf_token.strip():
        env["HF_TOKEN"] = hf_token.strip()
        env["HUGGING_FACE_HUB_TOKEN"] = hf_token.strip()

    res = subprocess.run(
        [
            python_bin,
            str(script_path),
            "--instruct",
            instruct,
            "--text",
            sample_text,
            "--language",
            language,
            "--output",
            str(output_wav),
            "--model",
            QWEN_VOICE_DESIGN_MODEL,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if res.returncode != 0:
        combined = "\n".join(filter(None, [res.stdout, res.stderr]))
        tail = "\n".join(combined.splitlines()[-10:])
        raise RuntimeError(f"Qwen3-TTS VoiceDesign failed: {tail or f'exit={res.returncode}'}")


class TTSEngine:
    """Thread-safe Chatterbox Turbo synthesis engine + Voice Gallery manager."""

    def __init__(
        self,
        starter_voices_dir: Path,
        custom_voices_dir: Path,
        previews_dir: Path,
    ) -> None:
        self.starter_voices_dir = Path(starter_voices_dir)
        self.custom_voices_dir = Path(custom_voices_dir)
        self.previews_dir = Path(previews_dir)
        self.custom_voices_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir.mkdir(parents=True, exist_ok=True)

        self._model: Any = None
        self._lock = threading.Lock()
        self._design_lock = threading.Lock()
        self._conds_cache: dict[tuple[str, int], Any] = {}
        self._max_conds_cache: int = 2
        self._active_conds_key: tuple[str, int] | None = None
        self._prepare_params: set[str] = set()
        self._generate_params: set[str] = set()

    # ------------------------------------------------------------------
    # Model loading & speaker conditioning cache
    # ------------------------------------------------------------------
    def load(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            import torch
            import chatterbox.tts_turbo as tts_turbo_mod  # type: ignore
            from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = ChatterboxTurboTTS.from_pretrained(device=device)
            _patch_chatterbox_numpy2_float32(tts_turbo_mod=tts_turbo_mod, model=model)

            self._prepare_params = set(inspect.signature(model.prepare_conditionals).parameters.keys())
            self._generate_params = set(inspect.signature(model.generate).parameters.keys())
            self._model = model
            return self._model

    def _apply_voice_conditionals(self, model: Any, wav_path: Path) -> bool:
        """
        Load or reuse cached speaker embeddings for `wav_path`.

        Returns True if `model.conds` is ready so `generate(..., audio_prompt_path=None)`
        can run without re-encoding the WAV file.
        """
        stat = wav_path.stat()
        cache_key = (str(wav_path), stat.st_mtime_ns)

        if self._active_conds_key == cache_key and getattr(model, "conds", None) is not None:
            return True

        cached_conds = self._conds_cache.get(cache_key)
        if cached_conds is not None and hasattr(model, "conds"):
            # Refresh LRU insertion order
            self._conds_cache.pop(cache_key, None)
            self._conds_cache[cache_key] = cached_conds
            model.conds = cached_conds
            self._active_conds_key = cache_key
            return True

        if not hasattr(model, "prepare_conditionals"):
            return False

        kwargs: dict[str, Any] = {}
        if "exaggeration" in self._prepare_params:
            kwargs["exaggeration"] = 0.55

        # First positional arg is typically wav_fpath / audio_prompt_path
        with _no_grad_ctx():
            model.prepare_conditionals(str(wav_path), **kwargs)
        conds = getattr(model, "conds", None)
        if conds is not None:
            while len(self._conds_cache) >= self._max_conds_cache:
                oldest_key = next(iter(self._conds_cache))
                self._conds_cache.pop(oldest_key, None)
                _release_cuda_cache()
            self._conds_cache[cache_key] = conds
            self._active_conds_key = cache_key
            return True
        return False

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def synthesize_pcm16(
        self,
        text: str,
        voice_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[bytes, int]:
        """Synthesize `text` in `voice_id` and return (int16_pcm_bytes, sample_rate)."""
        clean_text = text.strip()
        if not clean_text or (cancel_event is not None and cancel_event.is_set()):
            return b"", TTS_SAMPLE_RATE

        voice = self.get_voice(voice_id)
        wav_path = Path(voice["wav_path"])
        if not wav_path.exists():
            raise FileNotFoundError(f"Reference WAV missing for voice '{voice_id}': {wav_path}")

        model = self.load()
        wav_tensor: Any = None
        try:
            with self._lock:
                if cancel_event is not None and cancel_event.is_set():
                    return b"", TTS_SAMPLE_RATE

                conds_ready = self._apply_voice_conditionals(model, wav_path)

                gen_kwargs: dict[str, Any] = {}
                if "temperature" in self._generate_params:
                    gen_kwargs["temperature"] = 0.8
                if "repetition_penalty" in self._generate_params:
                    gen_kwargs["repetition_penalty"] = 1.2
                if "top_p" in self._generate_params:
                    gen_kwargs["top_p"] = 0.95
                if "audio_prompt_path" in self._generate_params:
                    gen_kwargs["audio_prompt_path"] = None if conds_ready else str(wav_path)

                with _no_grad_ctx():
                    wav_tensor = model.generate(clean_text, **gen_kwargs)

            if cancel_event is not None and cancel_event.is_set():
                return b"", TTS_SAMPLE_RATE

            # Convert torch.Tensor or numpy array into float32 mono [-1, 1]
            if hasattr(wav_tensor, "detach"):
                audio = wav_tensor.detach().cpu().float().numpy()
            else:
                audio = np.asarray(wav_tensor, dtype=np.float32)
        finally:
            del wav_tensor

        sr = int(getattr(model, "sr", TTS_SAMPLE_RATE))

        audio = np.squeeze(audio)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=0)
        if audio.size == 0:
            return b"", sr

        # Apply tiny 8ms fade-in/out to prevent clicks between streamed sentences.
        fade_samples = min(int(sr * 0.008), audio.size // 4)
        if fade_samples > 0:
            ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            audio[:fade_samples] *= ramp
            audio[-fade_samples:] *= ramp[::-1]

        audio = np.clip(audio, -1.0, 1.0)
        pcm16 = (audio * 32767.0).astype("<i2").tobytes()
        return pcm16, sr

    # ------------------------------------------------------------------
    # Voice Gallery listing, previews, and custom cloning
    # ------------------------------------------------------------------
    def _load_starter_voices(self) -> list[dict[str, Any]]:
        catalog_path = self.starter_voices_dir / "catalog.json"
        if not catalog_path.exists():
            return []
        try:
            items = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

        voices: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            wav_file = self.starter_voices_dir / str(item.get("filename", f"{item['id']}.wav"))
            if not wav_file.exists():
                continue
            voices.append(
                {
                    "id": str(item["id"]),
                    "name": str(item.get("name", item["id"])),
                    "description": str(item.get("description", "")),
                    "preview_text": str(
                        item.get(
                            "preview_text",
                            "Hey there [chuckle], I'm so glad you finally called me tonight.",
                        )
                    ),
                    "duration_s": float(item.get("duration_s", 0.0)),
                    "is_custom": False,
                    "wav_path": str(wav_file),
                }
            )
        return voices

    def _load_custom_voices(self) -> list[dict[str, Any]]:
        voices: list[dict[str, Any]] = []
        for meta_path in sorted(self.custom_voices_dir.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            voice_id = str(meta.get("id") or meta_path.stem)
            wav_file = self.custom_voices_dir / f"{voice_id}.wav"
            if not wav_file.exists():
                continue
            voices.append(
                {
                    "id": voice_id,
                    "name": str(meta.get("name", voice_id)),
                    "description": str(meta.get("description", "Custom cloned voice")),
                    "preview_text": str(
                        meta.get(
                            "preview_text",
                            "Hey babe [chuckle], tell me how your night is going so far.",
                        )
                    ),
                    "duration_s": float(meta.get("duration_s", 0.0)),
                    "is_custom": True,
                    "wav_path": str(wav_file),
                }
            )
        return voices

    def list_voices(self, include_paths: bool = False) -> list[dict[str, Any]]:
        combined = self._load_starter_voices() + self._load_custom_voices()
        if include_paths:
            return combined
        return [{k: v for k, v in item.items() if k != "wav_path"} for item in combined]

    def get_voice(self, voice_id: str) -> dict[str, Any]:
        voices = self.list_voices(include_paths=True)
        for voice in voices:
            if voice["id"] == voice_id:
                return voice
        if voices:
            return voices[0]
        raise FileNotFoundError("No voices available in voices/ or custom_voices/.")

    def get_or_create_preview(self, voice_id: str) -> Path:
        """Return cached preview WAV path, generating it on demand if missing."""
        voice = self.get_voice(voice_id)
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", voice["id"])
        preview_path = self.previews_dir / f"{safe_id}.wav"
        if preview_path.exists() and preview_path.stat().st_size > 1000:
            return preview_path

        pcm_bytes, sr = self.synthesize_pcm16(voice["preview_text"], voice["id"])
        if not pcm_bytes:
            raise RuntimeError("TTS generated empty preview audio.")
        audio = np.frombuffer(pcm_bytes, dtype="<i2")
        tmp_path = preview_path.with_suffix(".tmp.wav")
        sf.write(tmp_path, audio, sr, subtype="PCM_16")
        tmp_path.replace(preview_path)
        _release_cuda_cache()
        return preview_path

    @staticmethod
    def _decode_audio_upload(filename: str, raw_bytes: bytes) -> tuple[np.ndarray, int]:
        """Decode WAV or MP3 bytes into mono float32 audio + sample rate."""
        ext = Path(filename).suffix.lower()
        if ext not in {".wav", ".mp3"}:
            raise VoiceValidationError(
                f"Unsupported audio format '{ext or 'unknown'}'. Please upload a .wav or .mp3 file."
            )

        if not raw_bytes:
            raise VoiceValidationError("Uploaded audio file is empty.")
        if len(raw_bytes) > VOICE_MAX_BYTES:
            mb = len(raw_bytes) / (1024 * 1024)
            raise VoiceValidationError(f"Audio file is too large ({mb:.1f} MB). Keep uploads under 15 MB.")

        # Try soundfile first for WAV
        if ext == ".wav":
            try:
                data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
                mono = np.mean(data, axis=1).astype(np.float32)
                return mono, int(sr)
            except Exception:
                pass

        # Fallback (and standard path for MP3) via pydub
        try:
            from pydub import AudioSegment  # type: ignore

            fmt = ext.lstrip(".")
            seg = AudioSegment.from_file(io.BytesIO(raw_bytes), format=fmt)
            seg = seg.set_channels(1)
            sr = int(seg.frame_rate)
            samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
            max_val = float(1 << (8 * seg.sample_width - 1))
            mono = (samples / max_val).astype(np.float32)
            return mono, sr
        except Exception as exc:
            raise VoiceValidationError(
                f"Could not decode {ext.upper()} audio ({exc}). Upload a standard 16-bit WAV or MP3 file."
            ) from exc

    def save_custom_voice(
        self,
        filename: str,
        raw_bytes: bytes,
        display_name: str,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Validate, normalize to 24kHz mono PCM16 WAV, and save a custom cloned voice."""
        audio, sr = self._decode_audio_upload(filename, raw_bytes)
        if sr <= 0 or audio.size == 0:
            raise VoiceValidationError("Audio file contains no readable samples.")

        duration_s = float(audio.size) / float(sr)
        if duration_s < VOICE_MIN_SECONDS or duration_s > VOICE_MAX_SECONDS:
            raise VoiceValidationError(
                f"Clip duration is {duration_s:.1f}s — please upload a clean 3–15 second clip "
                "(5–10 seconds works best for Chatterbox voice cloning)."
            )

        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < 0.005:
            raise VoiceValidationError(
                "Uploaded clip appears silent or too quiet. Record clear speech with minimal background noise."
            )

        # Resample to 24kHz for consistent Chatterbox Turbo conditioning.
        if sr != TTS_SAMPLE_RATE:
            divisor = gcd(TTS_SAMPLE_RATE, sr)
            audio = resample_poly(audio, TTS_SAMPLE_RATE // divisor, sr // divisor).astype(np.float32)

        # Gently normalize peak level to -3 dBFS (~0.708) without clipping.
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            target_peak = 10.0 ** (-3.0 / 20.0)
            audio = np.clip(audio * (target_peak / peak), -1.0, 1.0)

        clean_name = display_name.strip()[:40] or Path(filename).stem[:40] or "Custom Voice"
        base_slug = re.sub(r"[^a-z0-9]+", "-", clean_name.lower()).strip("-") or "custom"
        voice_id = f"custom-{base_slug}"
        suffix = 2
        while (self.custom_voices_dir / f"{voice_id}.wav").exists():
            voice_id = f"custom-{base_slug}-{suffix}"
            suffix += 1

        wav_path = self.custom_voices_dir / f"{voice_id}.wav"
        meta_path = self.custom_voices_dir / f"{voice_id}.json"

        clean_description = (
            description.strip()[:120]
            if description and description.strip()
            else f"Custom voice clone ({duration_s:.1f}s)"
        )

        sf.write(wav_path, audio, TTS_SAMPLE_RATE, subtype="PCM_16")
        meta = {
            "id": voice_id,
            "name": clean_name,
            "description": clean_description,
            "preview_text": "Hey babe [chuckle], I missed hearing your voice. Tell me about your night.",
            "duration_s": round(duration_s, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        # Clear any stale cached preview or conditionals for this ID
        preview_file = self.previews_dir / f"{voice_id}.wav"
        if preview_file.exists():
            preview_file.unlink()
        self._conds_cache = {k: v for k, v in self._conds_cache.items() if k[0] != str(wav_path)}

        return {
            **meta,
            "is_custom": True,
        }

    def design_custom_voice(
        self,
        display_name: str,
        voice_description: str,
        sample_text: str = "",
        language: str = "English",
        hf_token: str = "",
        progress_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Generate a voice sample from a text description using Qwen3-TTS and save to Drive."""
        clean_name = display_name.strip()[:40]
        clean_desc = voice_description.strip()[:400]
        if not clean_name:
            raise VoiceValidationError("Please enter a voice name.")
        if len(clean_desc) < 6:
            raise VoiceValidationError(
                "Please enter a short description of the voice (at least 6 characters)."
            )

        spoken_sample = sample_text.strip()[:260] or DEFAULT_DESIGN_SAMPLE_TEXT
        clean_lang = language.strip() or "English"

        def _report(msg: str) -> None:
            if progress_cb is not None:
                progress_cb(msg)

        with self._design_lock:
            _release_cuda_cache()
            _report("Setting up Qwen3-TTS VoiceDesign environment (first time takes ~1 min)...")
            python_bin = _ensure_qwen_voice_design_python(progress_cb=_report)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = Path(tmp.name)

            try:
                _report("Generating voice with Qwen3-TTS on GPU (first run downloads ~3.5 GB)...")
                _run_qwen_voice_design_subprocess(
                    python_bin=python_bin,
                    instruct=clean_desc,
                    sample_text=spoken_sample,
                    output_wav=tmp_wav,
                    language=clean_lang,
                    hf_token=hf_token,
                )

                audio, sr = sf.read(tmp_wav, dtype="float32", always_2d=True)
                mono = np.mean(audio, axis=1).astype(np.float32)
                if sr <= 0 or mono.size == 0:
                    raise RuntimeError("Qwen3-TTS generated an empty audio file.")

                raw_duration_s = float(mono.size) / float(sr)
                mono = _trim_silences_for_cloning(mono, sr, max_duration_s=9.5)
                final_duration_s = float(mono.size) / float(sr)
                print(
                    f"[voice-design] Prepared reference clip '{clean_name}': "
                    f"{raw_duration_s:.2f}s -> {final_duration_s:.2f}s @ {sr}Hz",
                    flush=True,
                )

                buf = io.BytesIO()
                sf.write(buf, mono, sr, format="WAV", subtype="PCM_16")
                wav_bytes = buf.getvalue()
            finally:
                if tmp_wav.exists():
                    try:
                        tmp_wav.unlink()
                    except OSError:
                        pass

        _report("Saving voice to Google Drive...")
        return self.save_custom_voice(
            "designed.wav",
            wav_bytes,
            display_name=clean_name,
            description=f"AI-designed: {clean_desc[:90]}",
        )

    def delete_custom_voice(self, voice_id: str) -> bool:
        """Delete a user-uploaded custom voice (starter voices cannot be deleted)."""
        starter_ids = {v["id"] for v in self._load_starter_voices()}
        if voice_id in starter_ids:
            raise VoiceValidationError("Built-in starter voices cannot be deleted.")

        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", voice_id)
        wav_path = self.custom_voices_dir / f"{safe_id}.wav"
        meta_path = self.custom_voices_dir / f"{safe_id}.json"
        preview_path = self.previews_dir / f"{safe_id}.wav"

        existed = wav_path.exists() or meta_path.exists()
        for path in (wav_path, meta_path, preview_path):
            if path.exists():
                path.unlink()

        self._conds_cache = {k: v for k, v in self._conds_cache.items() if k[0] != str(wav_path)}
        if self._active_conds_key and self._active_conds_key[0] == str(wav_path):
            self._active_conds_key = None

        return existed
