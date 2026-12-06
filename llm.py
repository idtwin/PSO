"""
llm.py — Streaming OpenAI-compatible LLM client, text sanitizer, and early sentence splitter.

Supports OpenRouter (default uncensored RP), Venice.ai (zero-retention uncensored RP),
and optional Google Gemini (SFW modes + free memory summarization).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlparse

from openai import AsyncOpenAI

from config import AppConfig, PROVIDER_PRESETS
from persona import build_memory_extraction_messages

# Exact non-verbal sound tags supported by Chatterbox TTS Turbo.
# Any other [bracketed] text from an LLM will be stripped cleanly before TTS.
ALLOWED_CHATTERBOX_TAGS = frozenset(
    {
        "laugh",
        "chuckle",
        "sigh",
        "cough",
        "clear throat",
        "gasp",
        "sniff",
        "groan",
        "shush",
    }
)

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)
_ACTION_RE = re.compile(r"\*[^*]+\*|\([^)]*\)")
_LABEL_PREFIX_RE = re.compile(
    r"^(?:Assistant|Companion|AI|Her|Woman)\s*:\s*",
    flags=re.IGNORECASE,
)


class LLMError(RuntimeError):
    """Human-readable error raised when an LLM call fails or lacks a key."""


def normalize_spoken_text(text: str, persona_name: str = "") -> str:
    """
    Sanitize LLM output for crisp spoken TTS playback.

    - Strips <think>...</think> reasoning blocks, *stage actions*, (asides), and markdown.
    - Strips leading speaker prefixes like "Luna:" or "Assistant:".
    - Preserves ONLY valid Chatterbox Turbo tags ([laugh], [sigh], etc.).
    """
    if not text:
        return ""

    clean = _THINK_RE.sub("", text)
    clean = _ACTION_RE.sub("", clean)
    clean = clean.replace("**", "").replace("__", "").replace("`", "")
    clean = clean.replace('"', "").replace("“", "").replace("”", "")

    if persona_name:
        escaped = re.escape(persona_name.strip())
        clean = re.sub(rf"^{escaped}\s*:\s*", "", clean, flags=re.IGNORECASE)
    clean = _LABEL_PREFIX_RE.sub("", clean)

    def _filter_tag(match: re.Match[str]) -> str:
        inner = match.group(1).strip().lower()
        if inner in ALLOWED_CHATTERBOX_TAGS:
            return f"[{inner}]"
        return ""

    clean = _BRACKET_RE.sub(_filter_tag, clean)
    clean = re.sub(r"\.{4,}", "...", clean)
    clean = re.sub(r"!{2,}", "!", clean)
    clean = re.sub(r"\?{2,}", "?", clean)
    clean = re.sub(r"\s+", " ", clean)
    return clean.strip()


class SentenceSplitter:
    """
    Incremental clause/sentence splitter for low-latency TTS streaming.

    Splits the very first clause early (at .?! >= 12 chars or pause punctuation >= 40 chars)
    so the companion starts speaking quickly, then splits subsequent sentences cleanly.
    Never splits inside an open `[tag]`.
    """

    _SENTENCE_END = re.compile(r"[.?!]+(?:\s+|$)")
    _CLAUSE_PAUSE = re.compile(r"(?:[,;—–]+|\.{3})\s+")

    def __init__(self) -> None:
        self._buffer = ""
        self._first_emitted = False

    def _is_inside_bracket(self, pos: int) -> bool:
        prefix = self._buffer[:pos]
        return prefix.count("[") > prefix.count("]")

    def _find_split(self, pattern: re.Pattern[str], min_chars: int) -> int | None:
        search_pos = 0
        while True:
            match = pattern.search(self._buffer, search_pos)
            if not match:
                return None
            end_idx = match.end()
            candidate = self._buffer[:end_idx].strip()
            if len(candidate) >= min_chars and not self._is_inside_bracket(end_idx):
                return end_idx
            search_pos = end_idx

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buffer += delta
        ready: list[str] = []

        while True:
            # Don't cut if the buffer currently ends inside a partial `<think>` block.
            lower_buf = self._buffer.lower()
            if "<think>" in lower_buf and "</think>" not in lower_buf:
                break

            min_sentence = 12 if not self._first_emitted else 45
            split_idx = self._find_split(self._SENTENCE_END, min_sentence)

            if split_idx is None and not self._first_emitted and len(self._buffer) >= 40:
                split_idx = self._find_split(self._CLAUSE_PAUSE, 24)

            if split_idx is None:
                break

            chunk = self._buffer[:split_idx].strip()
            self._buffer = self._buffer[split_idx:].lstrip()
            if chunk:
                ready.append(chunk)
                self._first_emitted = True

        return ready

    def flush(self) -> list[str]:
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._first_emitted = True
            return [tail]
        return []


CHATML_TEMPLATE = (
    "{{- range .Messages }}<|im_start|>{{ .Role }}\n"
    "{{ .Content }}<|im_end|>\n"
    "{{ end }}<|im_start|>assistant\n"
)
CHATML_STOPS = ["<|im_start|>", "<|im_end|>", "</s>"]

LLAMA3_TEMPLATE = (
    "{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n"
    "{{ .Content }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n"
)
LLAMA3_STOPS = ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]


def _ollama_show_model(root_url: str, model: str, timeout_s: float = 5.0) -> dict[str, Any]:
    try:
        payload = json.dumps({"name": model}).encode("utf-8")
        req = urllib.request.Request(
            f"{root_url.rstrip('/')}/api/show",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _select_ollama_template_fix(
    model: str, existing_template: str
) -> tuple[str, str, list[str]] | None:
    low = (model or "").lower()
    tpl = existing_template or ""
    if any(k in low for k in ("rocinante", "magnum", "dolphin")):
        if "<|im_start|>" in tpl and ".Messages" in tpl:
            return None
        return ("ChatML", CHATML_TEMPLATE, list(CHATML_STOPS))
    if any(k in low for k in ("stheno", "llama-3", "llama3", "l3-")):
        if "<|start_header_id|>" in tpl and ".Messages" in tpl:
            return None
        return ("Llama-3", LLAMA3_TEMPLATE, list(LLAMA3_STOPS))
    if (
        low.startswith("hf.co/")
        and ".Messages" not in tpl
        and not any(tok in tpl for tok in ("<|im_start|>", "<|start_header_id|>", "[INST]"))
    ):
        return ("ChatML", CHATML_TEMPLATE, list(CHATML_STOPS))
    return None


def _ollama_create_templated_alias(
    root_url: str,
    base_model: str,
    template: str,
    stop_tokens: list[str],
    timeout_s: float = 30.0,
) -> str:
    digest = hashlib.sha1(f"{base_model}|{template}".encode("utf-8")).hexdigest()[:8]
    alias = f"pso-rp-{digest}"
    payload = json.dumps(
        {
            "model": alias,
            "from": base_model,
            "template": template,
            "parameters": {
                "stop": stop_tokens,
                "repeat_penalty": 1.1,
            },
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{root_url.rstrip('/')}/api/create",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            resp.read()
        return alias
    except Exception:
        if not shutil.which("ollama"):
            raise

    lines = [
        f"FROM {base_model}",
        f'TEMPLATE """{template}"""',
        "PARAMETER repeat_penalty 1.1",
    ]
    for tok in stop_tokens:
        lines.append(f'PARAMETER stop "{tok}"')
    modelfile_body = "\n".join(lines) + "\n"

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".Modelfile", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(modelfile_body)
            tmp_path = tmp.name
        subprocess.run(["ollama", "create", alias, "-f", tmp_path], check=True)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return alias


def _ollama_root_url(base_url: str) -> str | None:
    """Return `scheme://host:port` when `base_url` targets local Ollama, else None."""
    raw = (base_url or "").strip()
    if not raw:
        return None
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return None
    scheme = parsed.scheme or "http"
    return f"{scheme}://{parsed.netloc}"


def _ollama_is_reachable(root_url: str, timeout_s: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(f"{root_url.rstrip('/')}/api/tags")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


OLLAMA_LOG_PATH = Path(tempfile.gettempdir()) / "ollama.log"


def _tail_ollama_log(max_lines: int = 15) -> str:
    try:
        if not OLLAMA_LOG_PATH.exists():
            return ""
        lines = OLLAMA_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def _ollama_warmup_request(root_url: str, model: str, timeout_s: float = 45.0) -> None:
    payload = json.dumps(
        {
            "model": model,
            "prompt": "",
            "stream": False,
            "keep_alive": -1,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{root_url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        resp.read()


def _ollama_ps_models(root_url: str, timeout_s: float = 3.0) -> list[dict[str, Any]]:
    try:
        req = urllib.request.Request(f"{root_url.rstrip('/')}/api/ps")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models")
        return models if isinstance(models, list) else []
    except Exception:
        return []


def _cuda_info() -> tuple[bool, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, 0.0
        total_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
        return True, total_gb
    except Exception:
        return False, 0.0


def _release_torch_cuda_cache() -> None:
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _restart_ollama_with_nvidia_libs(root_url: str, vram_gb: float = 0.0) -> bool:
    """Restart local Ollama daemon on Linux/Colab with clean NVIDIA driver env and log output."""
    if not sys.platform.startswith("linux") or not shutil.which("ollama"):
        return False

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "").strip()
    parts = [
        p for p in existing_ld.split(":")
        if p and p.rstrip("/") != "/usr/local/cuda/lib64"
    ]
    if Path("/usr/lib64-nvidia").exists() and "/usr/lib64-nvidia" not in parts:
        parts.insert(0, "/usr/lib64-nvidia")
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts)
    else:
        env.pop("LD_LIBRARY_PATH", None)

    parsed = urlparse(root_url)
    env.setdefault("OLLAMA_HOST", parsed.netloc or "127.0.0.1:11434")
    env["OLLAMA_KEEP_ALIVE"] = "-1"
    env.setdefault("OLLAMA_CONTEXT_LENGTH", "8192" if vram_gb >= 20.0 else "4096")
    if 0.0 < vram_gb < 18.0:
        env["OLLAMA_FLASH_ATTENTION"] = "1"
        env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"
    else:
        env.pop("OLLAMA_FLASH_ATTENTION", None)
        env.pop("OLLAMA_KV_CACHE_TYPE", None)

    subprocess.run(["pkill", "-x", "ollama"], check=False)
    for _ in range(12):
        if not _ollama_is_reachable(root_url, timeout_s=0.5):
            break
        time.sleep(0.25)

    with open(OLLAMA_LOG_PATH, "ab") as log_f:
        subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=log_f,
            stderr=log_f,
        )
    for _ in range(40):
        if _ollama_is_reachable(root_url, timeout_s=0.5):
            return True
        time.sleep(0.5)
    return False


class LLMClient:
    """Async OpenAI-compatible client supporting local Ollama, OpenRouter, Venice.ai, and Gemini."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._clients: dict[str, AsyncOpenAI] = {}
        self._warmup_task: asyncio.Task[Any] | None = None
        self._ollama_model_aliases: dict[str, str] = {}

    def is_configured(self, provider: str) -> bool:
        preset = PROVIDER_PRESETS.get(provider)
        if preset and not preset.get("requires_api_key", True):
            return True
        return bool(self.config.provider_api_key(provider))

    def _get_client(self, provider: str) -> tuple[AsyncOpenAI, dict[str, Any]]:
        if provider not in PROVIDER_PRESETS:
            raise LLMError(f"Unknown LLM provider '{provider}'.")

        preset = PROVIDER_PRESETS[provider]
        requires_key = bool(preset.get("requires_api_key", True))
        api_key = self.config.provider_api_key(provider)
        if requires_key and not api_key:
            env_name = preset["env_key"]
            raise LLMError(
                f"No API key configured for {preset['label']}. "
                f"Add `{env_name}` in Colab Secrets (or switch to Local Colab GPU / Ollama in Persona settings)."
            )

        base_url = self.config.ollama_base_url if provider == "ollama" else preset["base_url"]
        if provider not in self._clients:
            extra_headers = {}
            if provider == "openrouter":
                extra_headers = {
                    "HTTP-Referer": "https://github.com/idtwin/PSO",
                    "X-Title": "AI Voice Companion",
                }
            self._clients[provider] = AsyncOpenAI(
                api_key=api_key or "ollama",
                base_url=base_url,
                default_headers=extra_headers or None,
                timeout=90.0 if provider == "ollama" else 45.0,
            )

        return self._clients[provider], preset

    def _resolve_provider_and_model(self, settings: dict[str, Any]) -> tuple[str, str]:
        provider = str(settings.get("llm_provider") or "ollama").lower()
        if provider not in PROVIDER_PRESETS:
            provider = "ollama"
        model = str(settings.get("llm_model") or "").strip()
        if not model:
            model = self.config.ollama_model if provider == "ollama" else PROVIDER_PRESETS[provider]["default_model"]
        if provider == "ollama":
            model = self._ollama_model_aliases.get(model, model)
        return provider, model

    async def ensure_ollama_gpu_ready(self, model: str | None = None) -> dict[str, Any]:
        """
        Pre-warm local Ollama model, fix missing/mismatched HF chat templates, and verify GPU offload.

        - Many `hf.co/...` RP GGUFs (e.g. Rocinante-12B-v1.1) lack an Ollama chat template or
          default to Mistral `[INST]` formatting, which causes the model to output training text
          or code fragments. Creating a zero-copy templated alias fixes multi-turn RP chat.
        - On Google Colab, `ollama serve` can silently fall back to CPU (`size_vram == 0`)
          unless `/usr/lib64-nvidia` is on `LD_LIBRARY_PATH`. When detected on Linux with CUDA
          present, restarts Ollama with NVIDIA library paths and re-warms the model.
        """
        root = _ollama_root_url(self.config.ollama_base_url)
        if not root:
            return {"status": "skipped"}
        if not await asyncio.to_thread(_ollama_is_reachable, root):
            return {"status": "unreachable"}

        target_model = (model or self.config.ollama_model).strip()
        _release_torch_cuda_cache()

        show_data = await asyncio.to_thread(_ollama_show_model, root, target_model)
        fix = _select_ollama_template_fix(target_model, str(show_data.get("template") or ""))
        active_model = target_model
        template_fixed = False
        if fix is not None:
            family, tpl, stops = fix
            try:
                alias = await asyncio.to_thread(
                    _ollama_create_templated_alias,
                    root,
                    target_model,
                    tpl,
                    stops,
                )
                self._ollama_model_aliases[target_model] = alias
                active_model = alias
                template_fixed = True
                print(
                    f"[ollama] Applied {family} chat template alias '{alias}' for {target_model}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ollama] Could not apply {family} template alias ({exc})", flush=True)

        cuda_available, vram_gb = await asyncio.to_thread(_cuda_info)
        restarted = False
        t0 = time.perf_counter()

        try:
            await asyncio.to_thread(_ollama_warmup_request, root, active_model, 45.0)
        except Exception as warm_exc:
            if sys.platform.startswith("linux") and cuda_available:
                print(
                    f"[ollama] Warmup failed/timed out ({warm_exc}); restarting ollama with clean driver env "
                    f"(log: {OLLAMA_LOG_PATH})...",
                    flush=True,
                )
                restarted = await asyncio.to_thread(_restart_ollama_with_nvidia_libs, root, vram_gb)
                if restarted:
                    _release_torch_cuda_cache()
                    try:
                        await asyncio.to_thread(_ollama_warmup_request, root, active_model, 60.0)
                    except Exception as retry_exc:
                        tail = _tail_ollama_log()
                        print(f"[ollama] Warmup failed after restart ({retry_exc}).", flush=True)
                        if tail:
                            print(f"[ollama] Recent log:\n{tail}", flush=True)
                        return {
                            "status": "error",
                            "model": target_model,
                            "active_model": active_model,
                            "template_fixed": template_fixed,
                            "restarted": restarted,
                            "error": str(retry_exc),
                        }
                else:
                    tail = _tail_ollama_log()
                    print("[ollama] Could not restart ollama daemon during warmup recovery.", flush=True)
                    if tail:
                        print(f"[ollama] Recent log:\n{tail}", flush=True)
                    return {
                        "status": "error",
                        "model": target_model,
                        "active_model": active_model,
                        "template_fixed": template_fixed,
                        "restarted": restarted,
                        "error": str(warm_exc),
                    }
            else:
                tail = _tail_ollama_log()
                print(f"[ollama] Warmup skipped ({warm_exc}).", flush=True)
                if tail:
                    print(f"[ollama] Recent log:\n{tail}", flush=True)
                return {
                    "status": "error",
                    "model": target_model,
                    "active_model": active_model,
                    "template_fixed": template_fixed,
                    "restarted": restarted,
                    "error": str(warm_exc),
                }

        ps_models = await asyncio.to_thread(_ollama_ps_models, root)

        def _extract_stats(entries: list[dict[str, Any]]) -> tuple[int, int]:
            chosen = None
            for entry in entries:
                name = str(entry.get("name") or entry.get("model") or "")
                if active_model and (name == active_model or active_model in name or name in active_model):
                    chosen = entry
                    break
            if chosen is None and entries:
                chosen = entries[0]
            if not isinstance(chosen, dict):
                return 0, 0
            return int(chosen.get("size") or 0), int(chosen.get("size_vram") or 0)

        size, size_vram = _extract_stats(ps_models)

        if (
            not restarted
            and sys.platform.startswith("linux")
            and cuda_available
            and size > 0
            and size_vram == 0
        ):
            print(
                "[ollama] WARNING: Model loaded 100% on CPU despite CUDA GPU! "
                "Restarting ollama with LD_LIBRARY_PATH=/usr/lib64-nvidia...",
                flush=True,
            )
            restarted = await asyncio.to_thread(_restart_ollama_with_nvidia_libs, root, vram_gb)
            if restarted:
                _release_torch_cuda_cache()
                try:
                    await asyncio.to_thread(_ollama_warmup_request, root, active_model, 60.0)
                except Exception as exc:
                    tail = _tail_ollama_log()
                    print(f"[ollama] Re-warmup failed after CPU-fallback restart ({exc}).", flush=True)
                    if tail:
                        print(f"[ollama] Recent log:\n{tail}", flush=True)
                    return {
                        "status": "error",
                        "model": target_model,
                        "active_model": active_model,
                        "template_fixed": template_fixed,
                        "restarted": restarted,
                        "error": str(exc),
                    }
                ps_models = await asyncio.to_thread(_ollama_ps_models, root)
                size, size_vram = _extract_stats(ps_models)

        elapsed = time.perf_counter() - t0
        gpu_pct = (100.0 * size_vram / size) if size > 0 else 0.0
        print(
            f"[ollama] Ready: {active_model} — GPU offload: {gpu_pct:.0f}% "
            f"({size_vram / 1e9:.2f}/{size / 1e9:.2f} GB VRAM) in {elapsed:.1f}s",
            flush=True,
        )
        if cuda_available and size > 0 and gpu_pct < 95.0:
            print(
                "[ollama] Tip: Part of the model spilled off GPU VRAM. Switching Colab runtime to L4 (24GB) "
                "or shortening context keeps 100% of layers on GPU.",
                flush=True,
            )

        return {
            "status": "ready",
            "model": target_model,
            "active_model": active_model,
            "template_fixed": template_fixed,
            "size": size,
            "size_vram": size_vram,
            "gpu_pct": gpu_pct,
            "restarted": restarted,
        }

    def start_background_ollama_warmup(self, model: str | None = None) -> asyncio.Task[Any]:
        """Schedule `ensure_ollama_gpu_ready` in the background so FastAPI binds immediately."""
        if self._warmup_task is not None and not self._warmup_task.done():
            return self._warmup_task

        async def _runner() -> Any:
            try:
                return await self.ensure_ollama_gpu_ready(model)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[ollama] Warmup skipped: {exc}", flush=True)
                return {"status": "error", "error": str(exc)}

        self._warmup_task = asyncio.create_task(_runner())
        return self._warmup_task

    async def _await_warmup_if_running(self, provider: str) -> None:
        """Wait for any in-flight background Ollama warmup/restart so turns never collide with it."""
        if provider != "ollama":
            return
        task = self._warmup_task
        if task is None or task.done():
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def close(self) -> None:
        """Cancel and await any background Ollama warmup task during app shutdown."""
        task = self._warmup_task
        self._warmup_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def stream_reply(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
        max_tokens: int = 110,
        temperature: float = 0.88,
    ) -> AsyncIterator[str]:
        """Yield streamed token deltas, stopping immediately on `cancel_event`."""
        provider, _ = self._resolve_provider_and_model(settings)
        await self._await_warmup_if_running(provider)
        provider, model = self._resolve_provider_and_model(settings)
        client, preset = self._get_client(provider)

        try:
            stream = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            emitted_any = False
            async for chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    break
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta_obj = getattr(choices[0], "delta", None)
                text_piece = getattr(delta_obj, "content", None)
                if text_piece:
                    emitted_any = True
                    yield text_piece

            if (
                not emitted_any
                and (cancel_event is None or not cancel_event.is_set())
                and not preset["supports_unfiltered"]
            ):
                raise LLMError(
                    "Gemini returned an empty response (likely blocked by safety filters). "
                    "Switch to OpenRouter or Venice.ai in Persona settings for SPICY/UNFILTERED."
                )
        except LLMError:
            raise
        except Exception as exc:
            if provider == "ollama":
                raise LLMError(
                    f"Could not reach local Ollama server at {self.config.ollama_base_url}. "
                    f"Make sure Colab Cell 4 started Ollama and pulled '{model}'. ({exc})"
                ) from exc
            raise LLMError(f"{preset['label']} error ({model}): {exc}") from exc

    async def complete_once(
        self,
        messages: list[dict[str, str]],
        settings: dict[str, Any],
        max_tokens: int = 160,
        temperature: float = 0.85,
    ) -> str:
        """Run a non-streaming completion call."""
        provider, _ = self._resolve_provider_and_model(settings)
        await self._await_warmup_if_running(provider)
        provider, model = self._resolve_provider_and_model(settings)
        client, preset = self._get_client(provider)
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
            )
            content = resp.choices[0].message.content or ""
            return content.strip()
        except Exception as exc:
            if provider == "ollama":
                raise LLMError(
                    f"Could not reach local Ollama server at {self.config.ollama_base_url}. "
                    f"Make sure Colab Cell 4 started Ollama and pulled '{model}'. ({exc})"
                ) from exc
            raise LLMError(f"{preset['label']} error ({model}): {exc}") from exc

    async def summarize_memory(
        self,
        current_memory: dict[str, Any],
        recent_turns: list[dict[str, Any]],
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Ask the LLM to extract durable facts and merge them into `current_memory`.

        If parsing fails or the call errors, safely preserves `current_memory` without losing data.
        """
        if not recent_turns:
            return current_memory

        messages = build_memory_extraction_messages(current_memory, recent_turns)
        raw = await self.complete_once(
            messages=messages,
            settings=settings,
            max_tokens=500,
            temperature=0.2,
        )

        # Strip markdown fences like ```json ... ``` if the model wrapped the payload.
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return current_memory

        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return current_memory

        if not isinstance(parsed, dict):
            return current_memory

        merged = dict(current_memory)
        if isinstance(parsed.get("user_name"), str) and parsed["user_name"].strip():
            merged["user_name"] = parsed["user_name"].strip()
        if isinstance(parsed.get("last_session_summary"), str) and parsed["last_session_summary"].strip():
            merged["last_session_summary"] = parsed["last_session_summary"].strip()

        list_keys = (
            "preferences",
            "inside_jokes",
            "emotional_notes",
            "relationship_milestones",
            "ongoing_threads",
        )
        for key in list_keys:
            existing = list(merged.get(key) or [])
            incoming = parsed.get(key)
            if isinstance(incoming, list):
                seen = {str(x).strip().lower() for x in existing}
                for item in incoming:
                    text = str(item).strip()
                    if text and text.lower() not in seen:
                        seen.add(text.lower())
                        existing.append(text)
            merged[key] = existing[-25:]

        return merged
