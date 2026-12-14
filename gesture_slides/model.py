"""Find or download MediaPipe's hand landmark model (about 7.5 MB)."""

from __future__ import annotations

import logging
import os
import shutil
import ssl
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_FILENAME = "hand_landmarker.task"
_MIN_SIZE = 1_000_000  # anything smaller is a broken download


def default_model_path() -> Path:
    """Next to the project if a models/ folder exists, else the user cache."""
    local = Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME
    if local.exists():
        return local
    base = os.environ.get("XDG_CACHE_HOME") or (
        os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
    )
    cache = Path(base) if base else Path.home() / ".cache"
    return cache / "gesture-slides" / MODEL_FILENAME


def _ssl_context() -> ssl.SSLContext:
    # python.org builds on macOS ship without CA certificates; certifi comes
    # in with mediapipe, so use it when it is there.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def ensure_model(path: Path | None = None) -> Path:
    path = Path(path) if path else default_model_path()
    if path.exists() and path.stat().st_size >= _MIN_SIZE:
        return path

    log.info("Downloading the hand model to %s (one time, about 7.5 MB)", path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(
            MODEL_URL, context=_ssl_context(), timeout=60
        ) as resp:
            shutil.copyfileobj(resp, out)
        if Path(tmp).stat().st_size < _MIN_SIZE:
            raise RuntimeError("The hand model download looks incomplete.")
        os.replace(tmp, path)
    except Exception as exc:
        Path(tmp).unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the hand model ({exc}). Download it yourself from\n"
            f"  {MODEL_URL}\nand pass its path with --model."
        ) from exc
    return path
