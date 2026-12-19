"""FastAPI application for the Fraud Scoring API.

Endpoints:
- POST /predict  (protected by x-api-key) -> fraud score
- GET  /health   (public) -> status + model version

Swagger UI is available at /docs and the OpenAPI schema at /openapi.json.
"""
import logging
import threading
import time
from contextlib import asynccontextmanager

from typing import Union

import pandas as pd
import mlflow
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .config import (
    API_KEY,
    MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_PASSWORD,
    MLFLOW_TRACKING_URI,
    MLFLOW_TRACKING_USERNAME,
)
from .model_loader import (
    bundle,
    get_feature_importance,
    get_model,
    get_model_version,
    get_threshold,
    load_bundle,
)
from .security import verify_api_key
from .schemas import (
    ExplainResponse,
    FeatureImportance,
    PredictRequest,
    PredictResponse,
)

logger = logging.getLogger("fraud_api")


class _NoOpSpan:
    """Span tiruan yang tidak melakukan apa-apa, digunakan saat MLflow tidak tersedia."""

    def set_attribute(self, key: str, value) -> None:  # noqa: ANN001
        pass

    def set_inputs(self, inputs) -> None:  # noqa: ANN001
        pass

    def set_outputs(self, outputs) -> None:  # noqa: ANN001
        pass
    _experiment_ready = False

def _ensure_experiment() -> None:
    """Point MLflow traces at MLFLOW_EXPERIMENT_NAME (once, lazily)."""
    global _experiment_ready
    if not _experiment_ready:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        _experiment_ready = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:  # noqa: ANN001
        return False


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Startup: refuse to run without API_KEY or a loadable model. Load once."""
    if not API_KEY:
        raise RuntimeError(
            "API_KEY environment variable is required. "
            "Copy .env.example to .env and set API_KEY before starting."
        )

    # Setup MLflow tracking URI (dengan basic auth jika username/password diisi).
    # Hanya set_tracking_uri (tidak melakukan koneksi jaringan). set_experiment
    # sengaja dipanggil di dalam span (lazy) agar tidak hang saat server MLflow
    # belum running (mis. saat test atau sebelum mlflow server dijalankan).
    try:
        tracking_uri = MLFLOW_TRACKING_URI
        if MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD:
            host_part = tracking_uri.split("://", 1)[1] if "://" in tracking_uri else tracking_uri
            tracking_uri = f"http://{MLFLOW_TRACKING_USERNAME}:{MLFLOW_TRACKING_PASSWORD}@{host_part}"

        mlflow.set_tracking_uri(tracking_uri)
    except Exception:  # pragma: no cover
        logger.warning("MLflow tracking URI tidak dapat diatur saat startup.")

    logger.info("MLflow tracking URI=%s (experiment diset saat pertama span dibuat)", MLFLOW_TRACKING_URI)

    # Load the joblib model, threshold, and version once at startup.
    # Raises a clear error if the model file is missing or unreadable.
    load_bundle()
    yield
    # Shutdown: nothing to close (no DB/queue/cache in scope).
    bundle.loaded = False


app = FastAPI(
    title="Fraud Scoring API",
    version="1.0.0",
    description=(
        "Returns a fraud score for one bank account-opening application. "
        "POST /predict is protected by a static API key sent in the "
        "``x-api-key`` header."
    ),
    contact={"name": "MLOps Assignment"},
    lifespan=lifespan,
)


@app.post(
    "/predict",
    response_model=Union[PredictResponse, ExplainResponse],
    dependencies=[Depends(verify_api_key)],
    summary="Score one application for fraud",
    response_description="The five-field fraud scoring response, plus top_features when ?explain=true.",
)
async def predict(
    request: Request,
    req: PredictRequest,
    explain: bool = Query(False, description="Jika true, sertakan top 8 fitur penting dengan confidence score."),
) -> Union[PredictResponse, ExplainResponse]:
    """Score a single application.

    Converts the request body to a one-row DataFrame keyed by the training
    column names, calls ``model.predict_proba(df)[:, 1]``, applies the saved
    threshold, and returns the contract response.

    When ``explain=true``, also returns the top 8 most important features
    with a confidence score (importance divided by the highest importance,
    range 0-1; the top feature is 1.00).

    Setiap pemanggilan dicatat sebagai MLflow span (trace) dengan atribut
    endpoint, latency, score, is_fraud, client IP, user-agent, dan metadata.
    """
    start_time = time.time()

    # Buka span MLflow secara manual (tanpa with-statement) agar __exit__
    # tidak menunda response klien saat MLflow server tidak terjangkau.
    try:
        _ensure_experiment()
        span_cm = mlflow.start_span(name="predict")
        span = span_cm.__enter__()
    except Exception:  # pragma: no cover - MLflow server tidak tersedia
        span = _NoOpSpan()

    try:
        span.set_attribute("endpoint", "/predict")
        span.set_attribute("method", "POST")
        span.set_attribute("client_ip", request.client.host if request.client else "unknown")
        span.set_attribute("user_agent", request.headers.get("user-agent", "unknown"))
        span.set_attribute("metadata", str(req.metadata) if req.metadata else "")
        span.set_inputs({
            "endpoint": "/predict",
            "method": "POST",
            "body": req.model_dump(),
            "metadata": req.metadata,
        })

        try:
            model = get_model()
            threshold = get_threshold()
            df = pd.DataFrame([req.model_dump()])
            score = float(model.predict_proba(df)[:, 1][0])
        except HTTPException:
            raise
        except Exception:  # pragma: no cover - defensive; logged server-side only
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail="Prediction failed")

        latency_ms = (time.time() - start_time) * 1000
        is_fraud = bool(score >= threshold)

        span.set_attribute("fraud_score", score)
        span.set_attribute("is_fraud", is_fraud)
        span.set_attribute("latency_ms", round(latency_ms, 2))
        span.set_attribute("model_version", get_model_version())
        span.set_attribute("threshold", threshold)

        logger.info(
            "prediction model_version=%s fraud_score=%.6f is_fraud=%s explain=%s latency_ms=%.2f",
            get_model_version(), score, is_fraud, explain, latency_ms,
        )

        base = PredictResponse(
            model_name=MODEL_NAME,
            model_version=get_model_version(),
            fraud_score=score,
            is_fraud=is_fraud,
            threshold=threshold,
        )

        if not explain:
            # Kirim output ke MLflow di background agar response tidak diblokir
            # saat MLflow server lambat atau tidak tersedia.
            threading.Thread(
                target=lambda: _flush_span(span, base.model_dump()),
                daemon=True,
            ).start()
            return base

        # Mode explain: hitung top 8 fitur dengan confidence score.
        raw_importance = get_feature_importance()
        if not raw_importance:
            explain_empty = ExplainResponse(
                model_name=base.model_name,
                model_version=base.model_version,
                fraud_score=base.fraud_score,
                is_fraud=base.is_fraud,
                threshold=base.threshold,
                top_features=[],
            )
            threading.Thread(
                target=lambda: _flush_span(span, explain_empty.model_dump()),
                daemon=True,
            ).start()
            return explain_empty

        max_imp = max(imp for _feat, imp in raw_importance)
        ranked = sorted(raw_importance, key=lambda x: x[1], reverse=True)[:8]
        top_features = [
            FeatureImportance(
                feature=feat,
                importance=imp,
                confidence=round(imp / max_imp, 4) if max_imp else 0.0,
            )
            for feat, imp in ranked
        ]

        explain_full = ExplainResponse(
            model_name=base.model_name,
            model_version=base.model_version,
            fraud_score=base.fraud_score,
            is_fraud=base.is_fraud,
            threshold=base.threshold,
            top_features=top_features,
        )
        threading.Thread(
            target=lambda: _flush_span(span, explain_full.model_dump()),
            daemon=True,
        ).start()
        return explain_full

    except HTTPException:
        raise
    except Exception:  # pragma: no cover - defensive
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


def _flush_span(span, outputs):
    """Kirim output dan akhiri span di background thread, tanpa menunda response klien."""
    try:
        if outputs is not None:
            span.set_outputs(outputs)
        span.__exit__(None, None, None)
    except Exception:  # pragma: no cover - MLflow tidak terjangkau
        pass


@app.get("/health", summary="Health check", response_description="Service status and model version.")
async def health() -> dict:
    """Public health check. Confirms the model loaded without an API key."""
    model_ready = bundle.loaded and get_model() is not None
    return {
        "status": "ok" if model_ready else "loading",
        "model_version": get_model_version() if model_ready else None,
    }


@app.exception_handler(Exception)
async def unhandled_exception(request, exc):  # noqa: ARG001
    """Never leak stack traces or file paths to the client."""
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Prediction failed"})
