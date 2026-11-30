"""FastAPI application for the Fraud Scoring API.

Endpoints:
- POST /predict  (protected by x-api-key) -> fraud score
- GET  /health   (public) -> status + model version

Swagger UI is available at /docs and the OpenAPI schema at /openapi.json.
"""
import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .config import API_KEY, MODEL_NAME
from .model_loader import bundle, get_model, get_model_version, get_threshold, load_bundle
from .security import verify_api_key
from .schemas import PredictRequest, PredictResponse

logger = logging.getLogger("fraud_api")


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Startup: refuse to run without API_KEY or a loadable model. Load once."""
    if not API_KEY:
        raise RuntimeError(
            "API_KEY environment variable is required. "
            "Copy .env.example to .env and set API_KEY before starting."
        )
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
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
    summary="Score one application for fraud",
    response_description="The five-field fraud scoring response.",
)
async def predict(req: PredictRequest) -> PredictResponse:
    """Score a single application.

    Converts the request body to a one-row DataFrame keyed by the training
    column names, calls ``model.predict_proba(df)[:, 1]``, applies the saved
    threshold, and returns the contract response.
    """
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

    is_fraud = bool(score >= threshold)
    logger.info(
        "prediction model_version=%s fraud_score=%.6f is_fraud=%s",
        get_model_version(), score, is_fraud,
    )
    return PredictResponse(
        model_name=MODEL_NAME,
        model_version=get_model_version(),
        fraud_score=score,
        is_fraud=is_fraud,
        threshold=threshold,
    )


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
