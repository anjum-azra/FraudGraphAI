"""Request correlation ID, request size guard, and structured access logging middleware."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.logging import request_id_ctx

logger = logging.getLogger("app.http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach X-Request-ID, enforce max body size, and emit structured timing logs."""

    def __init__(self, app: object, *, max_request_body_bytes: int) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.max_request_body_bytes = max_request_body_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:16]}"
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        client_ip = request.client.host if request.client else None

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_request_body_bytes:
                    duration_ms = round((time.perf_counter() - start) * 1000, 2)
                    logger.warning(
                        "Request payload rejected as too large",
                        extra={
                            "request_id": req_id,
                            "method": request.method,
                            "path": request.url.path,
                            "status_code": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            "duration_ms": duration_ms,
                            "client_ip": client_ip,
                        },
                    )
                    request_id_ctx.reset(token)
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        headers={"X-Request-ID": req_id},
                        content={
                            "error": {
                                "code": "PAYLOAD_TOO_LARGE",
                                "message": "Request body exceeds maximum allowed size.",
                                "details": [],
                                "request_id": req_id,
                            }
                        },
                    )
            except ValueError:
                pass

        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_ip": client_ip,
            },
        )
        request_id_ctx.reset(token)
        return response

