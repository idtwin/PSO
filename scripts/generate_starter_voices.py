"""
scripts/generate_starter_voices.py — Generate the curated 6-voice starter pack under `voices/`.

Synthesizes 6 distinct 6-10 second 24kHz mono PCM16 WAV reference clips using Kokoro-82M ONNX
so Chatterbox TTS Turbo can clone each voice cleanly out of the box.

Model weights are cached inside the OS temporary directory (`%TEMP%/pso_kokoro_cache` or
`/tmp/pso_kokoro_cache`) — NEVER inside the project folder so the git repo stays lightweight.

Usage:
  python scripts/generate_starter_voices.py
  python scripts/generate_starter_voices.py --force
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

BASE_DIR = Path(__file__).resolve().parent.parent
VOICES_DIR = BASE_DIR / "voices"
CACHE_DIR = Path(tempfile.gettempdir()) / "pso_kokoro_cache"

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

STARTER_VOICES: list[dict[str, Any]] = [
    {
        "id": "velvet",
        "name": "Velvet",
        "description": "Warm, low, sultry late-night tone",
        "kokoro_voice": "af_nicole",
        "lang": "en-us",
        "speed": 0.90,
        "ref_text": (
            "Hey there, I'm so glad you called tonight. Close your eyes and listen to my voice "
            "while we unwind."
        ),
        "preview_text": "Hey there [sigh], I've been thinking about you all evening. Come keep me company.",
    },
    {
        "id": "honey",
        "name": "Honey",
        "description": "Sweet, tender, affectionate girlfriend vibe",
        "kokoro_voice": "af_heart",
        "lang": "en-us",
        "speed": 0.96,
        "ref_text": (
            "Hi baby, I really missed talking to you today. Tell me everything about your day, "
            "because I love just curling up and hearing your voice."
        ),
        "preview_text": "Hey baby [chuckle], I missed your voice today. Tell me how your night is going.",
    },
    {
        "id": "spark",
        "name": "Spark",
        "description": "Playful, bright, teasing energy",
        "kokoro_voice": "af_bella",
        "lang": "en-us",
        "speed": 1.03,
        "ref_text": (
            "Well look who finally decided to call me. Don't tell me you thought you could keep me waiting "
            "all night without getting teased a little bit."
        ),
        "preview_text": "Well look who finally showed up [laugh]. Think you can handle me tonight?",
    },
    {
        "id": "scarlett",
        "name": "Scarlett",
        "description": "Confident, smooth, commanding presence",
        "kokoro_voice": "af_river:0.7+af_sarah:0.3",
        "lang": "en-us",
        "speed": 0.94,
        "ref_text": (
            "Take a slow, deep breath and relax for me. Tonight you don't have to overthink a single thing, "
            "just stay right here with me."
        ),
        "preview_text": "Take a slow breath and listen closely [shush]. You're all mine tonight.",
    },
    {
        "id": "whisper",
        "name": "Whisper",
        "description": "Soft, gentle, breathy closeness",
        "kokoro_voice": "af_nicole:0.75+af_sky:0.25",
        "lang": "en-us",
        "speed": 0.91,
        "ref_text": (
            "Hey, I was just lying here in the quiet hoping you'd call me. Keep your voice soft "
            "and stay on the line with me for a while."
        ),
        "preview_text": "Hey [sigh]... I was hoping you'd call. Stay close on the line with me.",
    },
    {
        "id": "chloe",
        "name": "Chloe",
        "description": "Warm British velvet, poised & flirty",
        "kokoro_voice": "bf_emma:0.7+bf_isabella:0.3",
        "lang": "en-gb",
        "speed": 0.95,
        "ref_text": (
            "Hello darling, it's lovely hearing you tonight. Pour yourself a drink, settle in, "
            "and let's catch up properly just the two of us."
        ),
        "preview_text": "Hello darling [chuckle], it's lovely hearing you. Tell me what you're up to.",
    },
]


def _download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {dest.name} into temp cache ({dest.parent})...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "PSO-Voice-Generator/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 256)
    tmp.replace(dest)


def resolve_kokoro_voice(kokoro: Kokoro, voice_spec: str):
    """Resolve a single Kokoro voice ID or weighted blend (e.g., 'af_river:0.7+af_sarah:0.3')."""
    if "+" not in voice_spec:
        return voice_spec
    blend = None
    parts = voice_spec.split("+")
    for part in parts:
        name, weight = part.split(":", 1) if ":" in part else (part, 1.0 / len(parts))
        style = kokoro.get_voice_style(name.strip())
        weighted = style * float(weight)
        blend = weighted if blend is None else blend + weighted
    return blend


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate starter Voice Gallery WAVs.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing WAV files.")
    args = parser.parse_args()

    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    model_path = CACHE_DIR / "kokoro-v1.0.onnx"
    voices_path = CACHE_DIR / "voices-v1.0.bin"

    _download_if_missing(KOKORO_MODEL_URL, model_path)
    _download_if_missing(KOKORO_VOICES_URL, voices_path)

    kokoro = Kokoro(str(model_path), str(voices_path))
    catalog: list[dict[str, Any]] = []

    for entry in STARTER_VOICES:
        filename = f"{entry['id']}.wav"
        out_path = VOICES_DIR / filename

        if out_path.exists() and not args.force:
            data, sr = sf.read(out_path, dtype="float32")
            dur = float(len(data)) / float(sr or 24000)
            rms = float(np.sqrt(np.mean(data * data))) if len(data) else 0.0
            print(f"[SKIP] {filename} ({dur:.2f}s, {sr} Hz, RMS={rms:.4f})")
        else:
            voice_input = resolve_kokoro_voice(kokoro, entry["kokoro_voice"])
            audio, sr = kokoro.create(
                text=entry["ref_text"],
                voice=voice_input,
                speed=entry["speed"],
                lang=entry["lang"],
            )
            audio = np.asarray(audio, dtype=np.float32).squeeze()
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > 0:
                audio = np.clip(audio * (0.708 / peak), -1.0, 1.0)
            sf.write(out_path, audio, sr, subtype="PCM_16")
            dur = float(len(audio)) / float(sr or 24000)
            rms = float(np.sqrt(np.mean(audio * audio))) if len(audio) else 0.0
            print(f"[OK]   {filename} ({dur:.2f}s, {sr} Hz, RMS={rms:.4f})")

        catalog.append(
            {
                "id": entry["id"],
                "name": entry["name"],
                "description": entry["description"],
                "filename": filename,
                "preview_text": entry["preview_text"],
                "duration_s": round(dur, 2),
            }
        )

    catalog_path = VOICES_DIR / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {catalog_path} ({len(catalog)} starter voices).")


if __name__ == "__main__":
    main()
