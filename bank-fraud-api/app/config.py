"""Configuration for the Fraud Scoring API.

Reads settings from environment variables. A local ``.env`` file is loaded
automatically if present (never committed). Defaults work for local development.
"""
import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _PROJECT_ROOT / ".env"


def _load_env() -> None:
    """Load a simple ``KEY=value`` .env file without python-dotenv."""
    if not _ENV_PATH.exists():
        return
    for raw in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env()

# Required. Checked in the ``x-api-key`` header on POST /predict.
API_KEY = os.environ.get("API_KEY", "")

# Paths are relative to the project root so both the server and the tests can
# run from the bank-fraud-api/ folder.
MODEL_PATH = os.environ.get("MODEL_PATH", "models/fraud_model.joblib")
THRESHOLD_PATH = os.environ.get("THRESHOLD_PATH", "models/threshold.json")
VERSION_PATH = os.environ.get("VERSION_PATH", "models/model_version.txt")

# Value returned in ``model_name``. Kept in one place so docs/tests/response
# can never disagree.
MODEL_NAME = os.environ.get("MODEL_NAME", "fraud-hgb")

__all__ = ["API_KEY", "MODEL_PATH", "THRESHOLD_PATH", "VERSION_PATH", "MODEL_NAME"]
