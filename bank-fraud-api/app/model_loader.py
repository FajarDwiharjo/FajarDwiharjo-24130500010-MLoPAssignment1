"""Load the model, threshold, and version exactly once at application startup.

The joblib file, threshold, and version are loaded in a FastAPI ``lifespan``
handler and cached in a module-level bundle. They are never re-read per
request. If the model file is missing or fails to load, startup raises a
clear error and the application refuses to start.
"""
import hashlib
import json
import logging
import threading
from pathlib import Path

import joblib

# Explicit import so the unpickling environment is unambiguous (task Section 4.2).
import sklearn  # noqa: F401  (ensures scikit-learn is importable in this process)

from .config import MODEL_PATH, THRESHOLD_PATH, VERSION_PATH

logger = logging.getLogger("fraud_api")

__all__ = ["ModelBundle", "bundle", "load_bundle", "get_model", "get_threshold", "get_model_version"]


class ModelBundle:
    def __init__(self) -> None:
        self.model = None
        self.threshold: float | None = None
        self.model_version: str | None = None
        self.loaded = False


bundle = ModelBundle()
_lock = threading.Lock()


def _model_version_from_file(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    # Fallback: hash the model file bytes so the same file always yields the
    # same version (task Section 2.2).
    return hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest()[:12]


def load_model_once():
    """Load model + threshold + version from disk. Raises RuntimeError on failure."""
    model_path = Path(MODEL_PATH)
    threshold_path = Path(THRESHOLD_PATH)

    if not model_path.exists():
        raise RuntimeError(f"Model file not found: {model_path.resolve()}")
    if not threshold_path.exists():
        raise RuntimeError(f"Threshold file not found: {threshold_path.resolve()}")

    model = joblib.load(model_path)
    with open(threshold_path) as fh:
        threshold = float(json.load(fh)["threshold"])

    version_path = Path(VERSION_PATH)
    model_version = _model_version_from_file(version_path)

    return model, threshold, model_version


def load_bundle() -> ModelBundle:
    """Idempotent: load once and cache. Safe to call from lifespan."""
    with _lock:
        if bundle.loaded:
            return bundle
        model, threshold, model_version = load_model_once()
        bundle.model = model
        bundle.threshold = threshold
        bundle.model_version = model_version
        bundle.loaded = True
        logger.info(
            "Model loaded once at startup: path=%s version=%s threshold=%s sklearn=%s",
            MODEL_PATH, model_version, threshold, sklearn.__version__,
        )
        return bundle


def get_model():
    if not bundle.loaded:
        load_bundle()
    return bundle.model


def get_threshold() -> float:
    if not bundle.loaded:
        load_bundle()
    assert bundle.loaded and bundle.threshold is not None
    return bundle.threshold


def get_model_version() -> str:
    if not bundle.loaded:
        load_bundle()
    assert bundle.loaded and bundle.model_version is not None
    return bundle.model_version
