"""Vercel Serverless / Fluid Compute Python ASGI entrypoint for CVI Lab FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Ensure Vercel serverless runtime defaults writable stores to /tmp
os.environ.setdefault("CVI_ARTIFACT_DIR", "/tmp/cvi_artifacts")
os.environ.setdefault("CVI_TWIN_DB", "/tmp/cvi_twin.db")
os.environ.setdefault("CVI_PLATFORM_DB", "/tmp/cvi_platform.db")

from backend.app import app

__all__ = ["app"]
