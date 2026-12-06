"""
scripts/design_voice_qwen.py — Standalone CLI worker for Qwen3-TTS VoiceDesign.

Runs inside an isolated subprocess venv so `qwen-tts`'s pinned `transformers` version
never conflicts with Chatterbox Turbo in the main server process, and all GPU VRAM is
reclaimed by the OS as soon as this script exits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel  # type: ignore


DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
DEFAULT_TEXT = (
    "Hey there, I'm so glad you called tonight. Take a slow breath, get comfortable, "
    "and tell me everything that's on your mind."
)


def _load_qwen_model(model_id: str, device_map: str, dtype: Any) -> Any:
    """Load Qwen3TTSModel handling minor `dtype` vs `torch_dtype` kwarg differences."""
    common_kwargs = {
        "device_map": device_map,
        "attn_implementation": "sdpa",
    }
    try:
        return Qwen3TTSModel.from_pretrained(model_id, dtype=dtype, **common_kwargs)
    except TypeError:
        return Qwen3TTSModel.from_pretrained(model_id, torch_dtype=dtype, **common_kwargs)


def _synthesize_with_model(model: Any, text: str, language: str, instruct: str) -> tuple[np.ndarray, int]:
    with torch.no_grad():
        wavs, sr = model.generate_voice_design(
            text=text,
            language=language,
            instruct=instruct,
        )
    if not wavs:
        raise RuntimeError("Qwen3-TTS VoiceDesign returned empty audio.")
    audio = np.asarray(wavs[0], dtype=np.float32).squeeze()
    if audio.ndim > 1:
        audio = np.mean(audio, axis=0).astype(np.float32)
    if audio.size == 0:
        raise RuntimeError("Qwen3-TTS VoiceDesign produced zero audio samples.")
    return audio, int(sr or 24000)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a WAV voice sample from a text prompt.")
    parser.add_argument("--instruct", required=True, help="Natural language voice description.")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Sample sentence to speak.")
    parser.add_argument("--language", default="English", help="Language name (default: English).")
    parser.add_argument("--output", required=True, help="Destination WAV file path.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID.")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    model = None

    if use_cuda:
        gpu_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        try:
            model = _load_qwen_model(args.model, device_map="cuda:0", dtype=gpu_dtype)
            audio, sr = _synthesize_with_model(model, args.text, args.language, args.instruct)
        except torch.cuda.OutOfMemoryError:
            print("CUDA out of memory for Qwen3-TTS; retrying on CPU (float32)...", file=sys.stderr, flush=True)
            model = None
            torch.cuda.empty_cache()
            model = _load_qwen_model(args.model, device_map="cpu", dtype=torch.float32)
            audio, sr = _synthesize_with_model(model, args.text, args.language, args.instruct)
    else:
        model = _load_qwen_model(args.model, device_map="cpu", dtype=torch.float32)
        audio, sr = _synthesize_with_model(model, args.text, args.language, args.instruct)

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        target_peak = 10.0 ** (-3.0 / 20.0)
        audio = np.clip(audio * (target_peak / peak), -1.0, 1.0)

    sf.write(out_path, audio, sr, subtype="PCM_16")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
