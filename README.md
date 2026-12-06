# AI Voice Companion (Google Colab + Mobile Web UI)

A mobile-first, real-time voice companion web app designed to run on Google Colab's free T4 GPU, serving a phone-friendly HTML/JS interface directly from FastAPI over WebSockets (with optional Daily.co WebRTC upgrade).

## Architecture

| File | Purpose |
|---|---|
| `app.py` | FastAPI HTTP + WebSocket server, PIN/token auth, REST API, and voice loop |
| `config.py` | Colab secrets loader, Google Drive paths, provider presets, tunable constants |
| `persona.py` | Core girlfriend personality, live intensity directives (`SWEET` -> `UNFILTERED`), spoken rules |
| `llm.py` | Streaming OpenAI-compatible LLM client, sentence splitter, Chatterbox tag sanitizer |
| `stt.py` | `faster-whisper` speech-to-text (`small.en` default on T4) with silence guard |
| `tts.py` | `ChatterboxTurboTTS` (350M) synthesis, speaker conditioning cache, and voice clone validator |
| `memory_store.py` | Atomic Google Drive persistence (`chat_log.jsonl`, `memory.json`, `settings.json`) |
| `transport_daily.py` | Optional Daily.co WebRTC room + `daily-python` audio bridge |
| `tunnel.py` | Selectable `cloudflared` / `ngrok` tunnel + scannable QR code launcher |
| `ui/index.html` | Single-file mobile-first frontend with Silero VAD WASM and instant barge-in |
| `voices/` | 6 curated English starter reference WAV clips + `catalog.json` |
| `colab_launch.ipynb` | 4-cell Google Colab notebook (GPU check + Drive mount, clone, install, launch) |

---

## Colab Quick Start ($0 Zero-Subscription Setup)

**No paid LLM API subscriptions required.** The default setup installs and runs **Ollama** directly inside your Google Colab VM (nothing is installed on your PC or phone) and auto-picks an uncensored GGUF model sized to your Colab GPU:

| Colab GPU | VRAM | Auto-Selected Uncensored Model | Context |
|---|---|---|---|
| **T4 (Free)** | 15 GB | `hf.co/bartowski/L3-8B-Stheno-v3.2-GGUF:Q4_K_M` | 4096 |
| **L4 (AI Pro)** | 24 GB | `hf.co/bartowski/Rocinante-12B-v1.1-GGUF:Q4_K_M` | 8192 |
| **A100 (AI Pro)** | 40 GB | `hf.co/bartowski/cognitivecomputations_Dolphin-Mistral-24B-Venice-Edition-GGUF:Q4_K_M` | 8192 |

1. Open **`colab_launch.ipynb`** in Google Colab.
2. Switch runtime to GPU: **Runtime -> Change runtime type -> T4 GPU** (or **L4 / A100** with AI Pro).
3. All **Secrets** (left sidebar key icon) are **optional**:

| Secret | Required? | Purpose |
|---|---|---|
| `HF_TOKEN` | Recommended (free) | Prevents Hugging Face download rate limits for Chatterbox & GGUF pulls |
| `DAILY_API_KEY` | Optional (10k free mins/mo) | Upgrades transport to Daily.co WebRTC |
| `NGROK_AUTHTOKEN` | Optional (free tier) | Enables `ngrok` tunnel if Colab throttles `cloudflared` |
| `APP_PIN` | Optional | Custom 6-digit unlock PIN (random 6-digit PIN generated if omitted) |
| `GITHUB_PAT` | Optional | Personal access token if your GitHub repo is private |
| `GEMINI_API_KEY` | Optional (SFW only) | Free AI Studio fallback for `SWEET` / `FLIRTY` modes |
| `OPENROUTER_API_KEY` / `VENICE_API_KEY` | Optional | Cloud uncensored APIs if you ever choose not to run Ollama on Colab |

4. Run the 4 cells in order.
5. Scan the printed QR code or tap the `?token=...` link on your phone to unlock immediately.

---

## Persistent Data on Google Drive

All companion data lives under `/MyDrive/AI_Companion/`:

- `chat_log.jsonl` — timestamped per-session transcript, flushed + fsynced after every turn
- `memory.json` — structured relationship memory (user name, preferences, inside jokes, emotional notes, milestones, ongoing threads), updated every 6 turns and on call end
- `settings.json` — persona name, pet name, backstory, extra instructions, intensity, selected voice, VAD settings
- `custom_voices/` — uploaded 3–15s WAV/MP3 custom voice clones normalized to 24kHz mono WAV
- `voice_previews/` — cached Voice Gallery preview samples

---

## Regenerating Starter Voices or Running Local Tests

```bash
# Regenerate the 6 starter clips in voices/ (downloads Kokoro ONNX into OS temp dir)
python scripts/generate_starter_voices.py --force

# Run unit and WebSocket pipeline tests
pytest -v tests/test_app.py
```

To tweak defaults such as Whisper model size (`small.en` vs. `large-v3-turbo`), memory summary cadence, or default provider models, edit `config.py` and `persona.py`.
