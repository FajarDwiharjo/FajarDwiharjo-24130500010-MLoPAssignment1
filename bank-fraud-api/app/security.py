"""Static API-key security for POST /predict.

The key is read from the ``API_KEY`` environment variable (see
:mod:`app.config`). It is compared with :func:`secrets.compare_digest` to
avoid timing attacks. Missing or wrong key returns ``401``.
"""
import secrets
from typing import Optional

from fastapi import Header, HTTPException

from .config import API_KEY

__all__ = ["verify_api_key"]


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="x-api-key")) -> str:
    """Return the key if valid, otherwise raise ``HTTPException(401)``."""
    if not API_KEY:
        # Startup is supposed to refuse to run without API_KEY; this is a
        # defensive fallback so a misconfigured server never opens /predict.
        raise HTTPException(status_code=500, detail="API key not configured on server")
    if x_api_key is None or not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key
