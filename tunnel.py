"""
tunnel.py — Zero-account Colab tunnel launcher with automatic failover + QR banner.

Tries providers in order when `provider="auto"`:
  1. `ngrok` (only if `NGROK_AUTHTOKEN` is provided)
  2. `cloudflared` (free Cloudflare Quick Tunnel)
  3. `localhost.run` (free SSH HTTPS/WSS fallback if Cloudflare returns 429)
  4. `pinggy` (free SSH HTTPS/WSS backup)

Prints a clickable `?token=...` URL, manual 6-digit PIN, and a scannable QR code.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_LOCALHOST_RUN_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.(?:life|rocks)")
_PINGGY_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:a\.pinggy\.(?:link|io)|free\.pinggy\.io)")


class TunnelError(RuntimeError):
    """Raised when starting a public tunnel fails."""


@dataclass
class TunnelHandle:
    provider: str
    public_url: str
    _closer: Callable[[], None]
    _is_alive: Callable[[], bool] | None = None

    def is_alive(self) -> bool:
        if self._is_alive is None:
            return True
        try:
            return bool(self._is_alive())
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._closer()
        except Exception:
            pass


def _ensure_cloudflared_binary() -> str:
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    system = platform.system().lower()
    if system != "linux":
        raise TunnelError(
            "cloudflared is not installed on PATH. Install cloudflared or switch TUNNEL_PROVIDER."
        )

    dest = Path(tempfile.gettempdir()) / "cloudflared"
    if not dest.exists() or dest.stat().st_size < 1_000_000:
        print("Downloading cloudflared binary...")
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(CLOUDFLARED_LINUX_URL, timeout=90) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dest)
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return str(dest)


def _start_process_tunnel(
    provider: str,
    cmd: list[str],
    url_regex: re.Pattern[str],
    timeout_s: float = 18.0,
    fail_substrings: tuple[str, ...] = (),
    ready_substrings: tuple[str, ...] = (),
    post_ready_sleep_s: float = 0.0,
) -> TunnelHandle:
    """
    Launch a subprocess tunnel, capture its public URL from stdout, and keep draining output.

    Draining stdout in a background thread prevents the subprocess pipe buffer from filling
    up on long voice calls and lets us detect rate-limit failures (like Cloudflare 429) immediately.
    """
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    done_event = threading.Event()
    closed_by_user = threading.Event()
    recent_lines: list[str] = []
    public_url: str | None = None
    failure_reason: str | None = None
    ready_seen = not bool(ready_substrings)

    def _reader() -> None:
        nonlocal public_url, failure_reason, ready_seen
        assert proc.stdout is not None
        try:
            for raw_line in iter(proc.stdout.readline, ""):
                line = raw_line.rstrip()
                if not done_event.is_set():
                    if line:
                        recent_lines.append(line)
                        if len(recent_lines) > 25:
                            recent_lines.pop(0)
                    lower = line.lower()
                    if fail_substrings and any(sub in lower for sub in fail_substrings):
                        failure_reason = line
                        done_event.set()
                        continue
                    match = url_regex.search(line)
                    if match and public_url is None:
                        public_url = match.group(0)
                        if ready_seen:
                            done_event.set()
                    if ready_substrings and not ready_seen and any(sub in lower for sub in ready_substrings):
                        ready_seen = True
                        if public_url:
                            done_event.set()
        finally:
            done_event.set()
            if public_url and ready_seen and not closed_by_user.is_set():
                print(f"\n[tunnel] {provider} disconnected unexpectedly (exit={proc.poll()}).")

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    done_event.wait(timeout=timeout_s)

    if not public_url or failure_reason or not ready_seen:
        closed_by_user.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        tail = "\n".join(recent_lines[-8:])
        detail = failure_reason or tail or f"timed out after {timeout_s:.0f}s"
        raise TunnelError(f"{provider} failed to return a ready public URL: {detail}")

    if post_ready_sleep_s > 0 and proc.poll() is None:
        time.sleep(post_ready_sleep_s)

    def _close() -> None:
        closed_by_user.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    return TunnelHandle(
        provider=provider,
        public_url=public_url,
        _closer=_close,
        _is_alive=lambda: proc.poll() is None,
    )


def _start_cloudflared(port: int, timeout_s: float = 25.0) -> TunnelHandle:
    binary = _ensure_cloudflared_binary()
    return _start_process_tunnel(
        provider="cloudflared",
        cmd=[
            binary,
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--url",
            f"http://127.0.0.1:{port}",
        ],
        url_regex=_TRYCLOUDFLARE_RE,
        timeout_s=timeout_s,
        fail_substrings=("status 429", "failed with status", "tunnelstore request failed"),
        ready_substrings=("registered tunnel connection",),
        post_ready_sleep_s=2.5,
    )


def _start_localhost_run(port: int, timeout_s: float = 18.0) -> TunnelHandle:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise TunnelError("ssh client not found on PATH for localhost.run fallback.")
    return _start_process_tunnel(
        provider="localhost.run",
        cmd=[
            ssh_bin,
            "-T",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={os.devnull}",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            "-R",
            f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ],
        url_regex=_LOCALHOST_RUN_RE,
        timeout_s=timeout_s,
    )


def _start_pinggy(port: int, timeout_s: float = 18.0) -> TunnelHandle:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        raise TunnelError("ssh client not found on PATH for pinggy fallback.")
    return _start_process_tunnel(
        provider="pinggy",
        cmd=[
            ssh_bin,
            "-p",
            "443",
            "-T",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={os.devnull}",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            f"-R0:127.0.0.1:{port}",
            "free.pinggy.io",
        ],
        url_regex=_PINGGY_RE,
        timeout_s=timeout_s,
    )


def _start_ngrok(port: int, ngrok_token: str) -> TunnelHandle:
    if not ngrok_token:
        raise TunnelError(
            "NGROK_AUTHTOKEN is required when using ngrok. Add it in Colab Secrets or choose auto."
        )
    try:
        from pyngrok import ngrok  # type: ignore
    except ImportError as exc:
        raise TunnelError("pyngrok is not installed. Run `pip install pyngrok`.") from exc

    ngrok.set_auth_token(ngrok_token)
    tunnel = ngrok.connect(addr=port, proto="http", bind_tls=True)
    public_url = str(tunnel.public_url).replace("http://", "https://", 1)

    def _close() -> None:
        ngrok.disconnect(tunnel.public_url)

    return TunnelHandle(provider="ngrok", public_url=public_url, _closer=_close)


def _verify_public_health(
    public_url: str,
    health_path: str = "/api/health",
    timeout_s: float = 25.0,
) -> bool:
    """Confirm the public tunnel URL actually reaches FastAPI (catches Cloudflare Error 1033)."""
    target = f"{public_url.rstrip('/')}{health_path}"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(target, headers={"User-Agent": "PSO-HealthCheck/1.0"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.75)
    return False


def start_tunnel(
    port: int,
    provider: str = "auto",
    ngrok_token: str = "",
    verify_health: bool = True,
) -> TunnelHandle:
    """
    Start a public HTTPS/WSS tunnel pointing to local port `port`.

    - `provider="auto"` tries `ngrok` (if token set), then `cloudflared`, then `localhost.run`,
      then `pinggy` — automatically recovering from Cloudflare 429 / Error 1033 on Colab.
    """
    chosen = provider.strip().lower()

    if chosen == "auto":
        candidates = ["cloudflared", "localhost.run", "pinggy"]
        if ngrok_token:
            candidates.insert(0, "ngrok")

        errors: list[str] = []
        for idx, cand in enumerate(candidates):
            try:
                return start_tunnel(
                    port=port,
                    provider=cand,
                    ngrok_token=ngrok_token,
                    verify_health=verify_health,
                )
            except TunnelError as exc:
                errors.append(f"{cand}: {exc}")
                if idx + 1 < len(candidates):
                    print(
                        f"Tunnel '{cand}' unavailable ({exc}); trying {candidates[idx + 1]}..."
                    )
        raise TunnelError("All tunnel providers failed:\n" + "\n".join(errors))

    if chosen == "ngrok":
        handle = _start_ngrok(port, ngrok_token)
    elif chosen == "cloudflared":
        handle = _start_cloudflared(port)
    elif chosen == "localhost.run":
        handle = _start_localhost_run(port)
    elif chosen == "pinggy":
        handle = _start_pinggy(port)
    else:
        raise TunnelError(
            f"Unknown tunnel provider '{provider}'. "
            "Use 'auto', 'cloudflared', 'localhost.run', 'pinggy', or 'ngrok'."
        )

    if verify_health and not _verify_public_health(handle.public_url):
        handle.close()
        raise TunnelError(
            f"{handle.provider} tunnel opened ({handle.public_url}) but failed public "
            "/api/health check (e.g., Error 1033)"
        )

    return handle


def print_launch_banner(
    public_url: str,
    session_token: str,
    app_pin: str,
    provider: str = "",
) -> str:
    """
    Print the clickable tokenized URL, manual PIN, and a scannable QR code.

    Inside Google Colab / Jupyter, renders a crisp PNG QR code inline via IPython.display;
    outside notebooks, prints a terminal-friendly ASCII QR code.
    """
    clean_base = public_url.rstrip("/")
    auth_url = f"{clean_base}/?token={session_token}"

    print("\n" + "=" * 68)
    print("  AI COMPANION IS LIVE" + (f" ({provider})" if provider else ""))
    print("=" * 68)
    print(f"  Instant Phone Link (auto-unlocked): {auth_url}")
    print(f"  Base URL:                           {clean_base}")
    print(f"  Manual Unlock PIN:                  {app_pin}")
    print("=" * 68 + "\n")

    try:
        import io
        import qrcode  # type: ignore

        qr = qrcode.QRCode(border=2, box_size=6)
        qr.add_data(auth_url)
        qr.make(fit=True)

        displayed_rich = False
        if "COLAB_RELEASE_TAG" in os.environ or "JPY_PARENT_PID" in os.environ:
            try:
                from IPython.display import Image, display  # type: ignore

                img = qr.make_image(fill_color="black", back_color="white")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                display(Image(data=buf.getvalue()))
                displayed_rich = True
            except Exception:
                displayed_rich = False

        if not displayed_rich:
            qr.print_ascii(invert=True)
    except Exception:
        pass

    return auth_url
