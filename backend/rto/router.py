"""Isolated FastAPI routes for the RTO subsystem.

All errors from these routes use the RTO error envelope
``{detail, error_code, request_id}``. Existing product-return routes and their
error format are untouched because the custom route class is used only here.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from .config import RtoExperimentalSettings
from .exceptions import RtoError
from .experimental import RtoExperimentalService
from .schemas import (
    RtoErrorResponse,
    RtoExperimentalHealthResponse,
    RtoExperimentalPredictionResponse,
    RtoHealthResponse,
    RtoModelInfoResponse,
    RtoPredictionRequest,
    RtoPredictionResponse,
)
from .service import RtoPredictionService

logger = logging.getLogger("retra.rto")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_MAX_REQUEST_ID_HEADER = "X-Request-ID"


def _request_id_for(request: Request) -> str:
    supplied = request.headers.get("x-request-id")
    if supplied and _REQUEST_ID_RE.fullmatch(supplied):
        return supplied
    return f"req_{uuid.uuid4().hex}"


def _error_response(
    status_code: int,
    error_code: str,
    detail: str | list[dict[str, Any]],
    request_id: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    response_headers = {_MAX_REQUEST_ID_HEADER: request_id}
    if headers:
        response_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": detail,
            "error_code": error_code,
            "request_id": request_id,
        },
        headers=response_headers,
    )


def _validation_issues(exc: RequestValidationError) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for error in exc.errors():
        location = [
            item if isinstance(item, int) else str(item)
            for item in error.get("loc", [])
        ]
        issues.append(
            {
                "loc": location,
                "msg": str(error.get("msg", "Invalid value.")),
                "type": str(error.get("type", "value_error")),
            }
        )
    return issues


class RtoRoute(APIRoute):
    """Route class that renders RTO errors with request IDs and enforces body limits."""

    def get_route_handler(self):
        original_route_handler = super().get_route_handler()

        async def route_handler(request: Request) -> Any:
            request_id = _request_id_for(request)
            request.state.rto_request_id = request_id
            started = time.perf_counter()
            settings = request.app.state.rto_service.settings

            if request.method == "POST":
                media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
                if media_type != "application/json":
                    return _error_response(
                        415,
                        "UNSUPPORTED_MEDIA_TYPE",
                        "Content-Type must be application/json.",
                        request_id,
                    )
                content_length = request.headers.get("content-length")
                if content_length is not None:
                    try:
                        declared = int(content_length)
                    except ValueError:
                        declared = None
                    if declared is not None and declared > settings.max_body_bytes:
                        return _error_response(
                            413,
                            "REQUEST_TOO_LARGE",
                            "Request body is too large.",
                            request_id,
                        )
                body = await request.body()
                if len(body) > settings.max_body_bytes:
                    return _error_response(
                        413,
                        "REQUEST_TOO_LARGE",
                        "Request body is too large.",
                        request_id,
                    )

            try:
                response = await original_route_handler(request)
            except RequestValidationError as exc:
                if any(error.get("type") == "json_invalid" for error in exc.errors()):
                    return _error_response(
                        400,
                        "MALFORMED_REQUEST",
                        "Malformed JSON request body.",
                        request_id,
                    )
                return _error_response(
                    422,
                    "VALIDATION_ERROR",
                    _validation_issues(exc),
                    request_id,
                )
            except RtoError as exc:
                return _error_response(
                    exc.status_code,
                    exc.error_code,
                    exc.detail,
                    request_id,
                    headers=exc.headers,
                )
            except Exception:
                logger.exception("rto_unhandled_error request_id=%s", request_id)
                return _error_response(
                    500,
                    "INTERNAL_ERROR",
                    "An internal error occurred.",
                    request_id,
                )

            response.headers[_MAX_REQUEST_ID_HEADER] = request_id
            duration_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "rto_request method=%s path=%s status=%s request_id=%s duration_ms=%.1f",
                request.method,
                request.url.path,
                response.status_code,
                request_id,
                duration_ms,
            )
            return response

        return route_handler


def create_rto_router(
    rto_service: RtoPredictionService,
    experimental_service: RtoExperimentalService | None = None,
) -> APIRouter:
    """Create RTO-only routes without touching product-return routes."""

    if experimental_service is None:
        experimental_service = RtoExperimentalService(
            RtoExperimentalSettings(enabled=False)
        )
    router = APIRouter(route_class=RtoRoute, tags=["rto"])

    @router.post(
        "/predict/rto",
        response_model=RtoPredictionResponse,
        responses={
            400: {"model": RtoErrorResponse, "description": "Malformed JSON request body."},
            413: {"model": RtoErrorResponse, "description": "Request body too large."},
            415: {"model": RtoErrorResponse, "description": "Unsupported content type."},
            422: {"model": RtoErrorResponse, "description": "Invalid request or unsupported category."},
            503: {
                "model": RtoErrorResponse,
                "description": "RTO serving is disabled or no approved RTO model is available.",
            },
        },
    )
    def predict_rto(
        order: RtoPredictionRequest, request: Request
    ) -> RtoPredictionResponse:
        """Score one COD order at placement when an approved RTO model is enabled."""
        return rto_service.predict(order, request.state.rto_request_id)

    @router.get(
        "/rto/health",
        response_model=RtoHealthResponse,
        responses={200: {"description": "RTO subsystem health and serving availability."}},
    )
    def rto_health() -> RtoHealthResponse:
        """Report RTO subsystem health independently from /health."""
        return rto_service.health_snapshot()

    @router.get(
        "/rto/model-info",
        response_model=RtoModelInfoResponse,
        responses={
            503: {
                "model": RtoErrorResponse,
                "description": "RTO serving is disabled or no approved RTO model is loaded.",
            }
        },
    )
    def rto_model_info() -> RtoModelInfoResponse:
        """Describe the loaded RTO model, target definition and feature contract."""
        return rto_service.model_info()

    @router.get(
        "/rto/experimental/health",
        response_model=RtoExperimentalHealthResponse,
        responses={
            200: {
                "description": (
                    "Experimental RTO path health. Separate from production RTO status."
                )
            }
        },
    )
    def rto_experimental_health() -> RtoExperimentalHealthResponse:
        """Report whether the opt-in experimental historical-isRTO model is loaded."""
        return experimental_service.health_snapshot()

    @router.post(
        "/predict/rto/experimental",
        response_model=RtoExperimentalPredictionResponse,
        responses={
            400: {"model": RtoErrorResponse, "description": "Malformed JSON request body."},
            413: {"model": RtoErrorResponse, "description": "Request body too large."},
            415: {"model": RtoErrorResponse, "description": "Unsupported content type."},
            422: {"model": RtoErrorResponse, "description": "Invalid request or unsupported category."},
            503: {
                "model": RtoErrorResponse,
                "description": "Experimental RTO mode is disabled or the saved artifact is unavailable.",
            },
        },
    )
    def predict_rto_experimental(
        order: RtoPredictionRequest, request: Request
    ) -> RtoExperimentalPredictionResponse:
        """Score one COD order with the opt-in exploratory historical-isRTO model."""
        return experimental_service.predict(order, request.state.rto_request_id)

    return router
