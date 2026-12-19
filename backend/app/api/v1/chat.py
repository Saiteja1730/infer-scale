from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import Container, RateLimit, get_container, get_current_user
from app.core.errors import AppError
from app.core.logging import get_logger
from app.database.models import User
from app.inference.sse import format_sse
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])
log = get_logger("app.api.chat")

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # nginx: do not buffer the stream
}


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:24]}"


@router.post(
    "/completions",
    response_model=ChatResponse,
    summary="Chat completion (non-streaming)",
    dependencies=[Depends(RateLimit("chat"))],
)
async def create_completion(
    payload: ChatRequest,
    request: Request,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> ChatResponse:
    return await container.service.complete(
        user=user, payload=payload, request_id=_request_id(request)
    )


@router.post(
    "/stream",
    summary="Chat completion streamed as Server-Sent Events",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": (
                "Events: `meta` (provider, model, simulated flag), `delta` (text), "
                "`usage` (token counts, latency, tokens/second), then `done`, "
                "`cancelled` or `error`. Cancel with POST /api/v1/requests/{id}/cancel "
                "using the id from the meta event or the X-Request-ID header."
            ),
        }
    },
    dependencies=[Depends(RateLimit("chat:stream", stream=True))],
)
async def stream_completion(
    payload: ChatRequest,
    request: Request,
    user: User = Depends(get_current_user),
    container: Container = Depends(get_container),
) -> StreamingResponse:
    request_id = _request_id(request)
    # Validate before opening the stream so failures keep their HTTP status.
    await container.service.preflight(user, payload)

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event, data in container.service.stream_events(
                user=user,
                payload=payload,
                request_id=request_id,
                is_disconnected=request.is_disconnected,
            ):
                yield format_sse(event, data)
        except AppError as exc:
            yield format_sse(
                "error",
                {
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "details": exc.details,
                        "request_id": request_id,
                    }
                },
            )
        except asyncio.CancelledError:  # client went away
            log.info("stream_client_disconnected", extra={"request_id": request_id})
            raise
        except Exception:  # noqa: BLE001
            log.exception("stream_unhandled", extra={"request_id": request_id})
            yield format_sse(
                "error",
                {
                    "error": {
                        "code": "internal_error",
                        "message": "Internal error while streaming",
                        "details": None,
                        "request_id": request_id,
                    }
                },
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            **SSE_HEADERS,
            "X-Request-ID": request_id,
            "X-Inference-Request-ID": request_id,
        },
    )
