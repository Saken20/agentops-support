"""Web channel: demo page at ``/widget`` and the static widget assets under ``/static``."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

WEB_STATIC_DIR = Path(__file__).resolve().parent / "static"


def build_web_router() -> APIRouter:
    router = APIRouter(tags=["web"])

    @router.get("/widget", include_in_schema=False)
    async def widget_page() -> FileResponse:
        return FileResponse(WEB_STATIC_DIR / "widget.html", media_type="text/html")

    return router
