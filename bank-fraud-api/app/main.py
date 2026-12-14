"""FastAPI application for the Fraud Scoring API.

Endpoints:
- POST /predict  (protected by x-api-key) -> fraud score
- GET  /health   (public) -> status + model version

Swagger UI is available at /docs and the OpenAPI schema at /openapi.json.
"""
import logging
from contextlib import asynccontextmanager

from typing import Union

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from .config import API_KEY, MODEL_NAME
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
    response_model=Union[PredictResponse, ExplainResponse],
    dependencies=[Depends(verify_api_key)],
    summary="Score one application for fraud",
    response_description="The five-field fraud scoring response, plus top_features when ?explain=true.",
)
async def predict(req: PredictRequest, explain: bool = Query(False, description="Jika true, sertakan top 8 fitur penting dengan confidence score.")) -> Union[PredictResponse, ExplainResponse]:
    """Score a single application.

    Converts the request body to a one-row DataFrame keyed by the training
    column names, calls ``model.predict_proba(df)[:, 1]``, applies the saved
    threshold, and returns the contract response.

    When ``explain=true``, also returns the top 8 most important features
    with a confidence score (importance divided by the highest importance,
    range 0-1; the top feature is 1.00).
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
        "prediction model_version=%s fraud_score=%.6f is_fraud=%s explain=%s",
        get_model_version(), score, is_fraud, explain,
    )

    base = PredictResponse(
        model_name=MODEL_NAME,
        model_version=get_model_version(),
        fraud_score=score,
        is_fraud=is_fraud,
        threshold=threshold,
    )

    if not explain:
        return base

    # Mode explain: hitung top 8 fitur dengan confidence score.
    raw_importance = get_feature_importance()
    if not raw_importance:
        return ExplainResponse(
            model_name=base.model_name,
            model_version=base.model_version,
            fraud_score=base.fraud_score,
            is_fraud=base.is_fraud,
            threshold=base.threshold,
            top_features=[],
        )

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

    return ExplainResponse(
        model_name=base.model_name,
        model_version=base.model_version,
        fraud_score=base.fraud_score,
        is_fraud=base.is_fraud,
        threshold=base.threshold,
        top_features=top_features,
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
