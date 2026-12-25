"""Errors raised inside the RTO subsystem and rendered in the RTO error envelope."""

from __future__ import annotations

from typing import Any


class RtoError(Exception):
    """An expected RTO error with a contract error code.

    ``detail`` is either a short human-readable string or a list of
    ``{loc, msg, type}`` field errors for 422 responses. It must never contain
    personal data, secrets or filesystem paths.
    """

    def __init__(
        self,
        status_code: int,
        error_code: str,
        detail: str | list[dict[str, Any]],
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(f"{status_code} {error_code}")
        self.status_code = status_code
        self.error_code = error_code
        self.detail = detail
        self.headers = headers or {}
