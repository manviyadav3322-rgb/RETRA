"""FastAPI application for the RTOShield customer-return prototype."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from rto.experimental import RtoExperimentalService
from rto.router import create_rto_router
from rto.service import RtoPredictionService

from .config import settings as default_settings
from .model_service import ModelService
from .schemas import (
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
)

APP_DESCRIPTION = (
    "Prototype API for customer product-return risk. "
    "It predicts customer returns, not COD RTO. "
    "The model is not production-validated. "
    "Scores are experimental and are not verified calibrated probabilities."
)


def create_app(
    service: ModelService | None = None,
    rto_service: RtoPredictionService | None = None,
    experimental_service: RtoExperimentalService | None = None,
) -> FastAPI:
    """Create the API. Tests can pass a custom service."""
    service = service or ModelService(default_settings)
    rto_service = rto_service or RtoPredictionService()
    experimental_service = experimental_service or RtoExperimentalService()
    app = FastAPI(
        title="RTOShield customer-return risk API (prototype)",
        description=APP_DESCRIPTION,
        version="0.1.0",
    )
    app.state.service = service
    app.state.rto_service = rto_service
    app.state.rto_experimental_service = experimental_service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=service.settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Report whether the API is up and the saved model is loaded."""
        loaded = service.is_loaded
        return HealthResponse(
            status="ok" if loaded else "degraded",
            api="ok",
            model_loaded=loaded,
            model_file=service.settings.model_path.name,
            detail=service.load_error,
        )

    @app.get(
        "/model-info",
        response_model=ModelInfoResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["system"],
    )
    def model_info() -> ModelInfoResponse:
        """Describe the model, features, threshold, and limitations."""
        if not service.is_loaded:
            raise HTTPException(
                status_code=503,
                detail=f"Model is not loaded. {service.load_error or ''}".strip(),
            )
        return ModelInfoResponse(**service.model_info())

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={422: {"description": "Invalid input"}, 503: {"model": ErrorResponse}},
        tags=["prediction"],
    )
    def predict(
        order: PredictionRequest,
        threshold: float = Query(
            default=service.settings.default_threshold,
            gt=0.0,
            lt=1.0,
            description=(
                "Score cutoff from 0 to 1 (exclusive). Scores at or above it "
                "predict returned = 1. Default 0.4 flags many false positives; "
                "raise it to reduce false positives."
            ),
        ),
    ) -> PredictionResponse:
        """Predict customer return risk for one order. All 13 features are required."""
        if not service.is_loaded:
            raise HTTPException(
                status_code=503,
                detail=f"Model is not loaded. {service.load_error or ''}".strip(),
            )
        result = service.predict(order, threshold)
        return PredictionResponse(**result)

    # Isolated RTO subsystem. These routes never share schemas, services or
    # model artefacts with the product-return API above.
    app.include_router(create_rto_router(rto_service, experimental_service))

    return app


app = create_app()
