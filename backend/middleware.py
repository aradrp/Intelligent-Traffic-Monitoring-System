from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.config import settings

UPLOAD_PATH = "/api/v1/videos/upload"


class LimitUploadBody:
    """Bound bytes before the multipart parser spools the file."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != UPLOAD_PATH:
            await self.app(scope, receive, send)
            return

        limit = settings().max_upload_mb * 1024**2 + 65_536
        headers = Headers(scope=scope)
        content_length = headers.get("content-length", "")
        error = "Video exceeds the upload limit"
        if content_length.isdigit() and int(content_length) > limit:
            await JSONResponse({"detail": error}, status_code=413)(scope, receive, send)
            return

        total = 0

        async def bounded_receive() -> Message:
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, error)
            return message

        await self.app(scope, bounded_receive, send)
