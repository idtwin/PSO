"""
tunnel.py — Selectable Colab tunnel launcher (`cloudflared` or `ngrok`) + QR banner.

Provides zero-account `cloudflared` quick tunnels by default, with automatic or
selectable `ngrok` support if `NGROK_AUTHTOKEN` is provided or Colab throttles quick tunnels.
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
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CLOUDFLARED_LINUX_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


class TunnelError(RuntimeError):
    """Raised when starting a public tunnel fails."""


@dataclass
class TunnelHandle:
    provider: str
    public_url: str
    _closer: Callable[[], None]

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
            "cloudflared is not installed on PATH. Install cloudflared or switch TUNNEL_PROVIDER='ngrok'."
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


def _start_cloudflared(port: int, timeout_s: float = 35.0) -> TunnelHandle:
    binary = _ensure_cloudflared_binary()
    proc = subprocess.Popen(
        [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    deadline = time.monotonic() + timeout_s
    recent_lines: list[str] = []
    public_url: str | None = None

    assert proc.stdout is not None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.1)
            continue
        recent_lines.append(line.rstrip())
        if len(recent_lines) > 25:
            recent_lines.pop(0)
        match = _TRYCLOUDFLARE_RE.search(line)
        if match:
            public_url = match.group(0)
            break

    if not public_url:
        proc.terminate()
        tail = "\n".join(recent_lines[-8:])
        raise TunnelError(
            f"cloudflared failed to return a public URL within {timeout_s:.0f}s.\n{tail}"
        )

    def _close() -> None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    return TunnelHandle(provider="cloudflared", public_url=public_url, _closer=_close)


def _start_ngrok(port: int, ngrok_token: str) -> TunnelHandle:
    if not ngrok_token:
        raise TunnelError(
            "NGROK_AUTHTOKEN is required when using ngrok. Add it in Colab Secrets or choose cloudflared."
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


def start_tunnel(
    port: int,
    provider: str = "auto",
    ngrok_token: str = "",
) -> TunnelHandle:
    """
    Start a public HTTPS/WSS tunnel pointing to local port `port`.

    - `provider="auto"` uses `ngrok` if `ngrok_token` is set, otherwise `cloudflared`.
    - `provider="cloudflared"` starts a zero-account Cloudflare Quick Tunnel.
    - `provider="ngrok"` starts a pyngrok HTTPS tunnel.
    """
    chosen = provider.strip().lower()
    if chosen == "auto":
        chosen = "ngrok" if ngrok_token else "cloudflared"

    if chosen == "ngrok":
        return _start_ngrok(port, ngrok_token)
    if chosen == "cloudflared":
        return _start_cloudflared(port)
    raise TunnelError(f"Unknown tunnel provider '{provider}'. Use 'auto', 'cloudflared', or 'ngrok'.")


def print_launch_banner(public_url: str, session_token: str, app_pin: str) -> str:
    """
    Print the clickable tokenized URL, manual PIN, and a scannable QR code.

    Inside Google Colab / Jupyter, renders a crisp PNG QR code inline via IPython.display;
    outside notebooks, prints a terminal-friendly ASCII QR code.
    """
    clean_base = public_url.rstrip("/")
    auth_url = f"{clean_base}/?token={session_token}"

    print("\n" + "=" * 68)
    print("  AI COMPANION IS LIVE")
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
