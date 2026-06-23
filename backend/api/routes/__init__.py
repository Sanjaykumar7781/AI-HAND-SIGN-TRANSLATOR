# backend/api/routes/__init__.py
from fastapi import APIRouter

from backend.api.routes.image   import router as image_router
from backend.api.routes.live    import router as live_router
from backend.api.routes.video   import router as video_router
from backend.api.routes.speech  import router as speech_router
from backend.api.routes.history import router as history_router
from backend.api.routes.ai      import router as ai_router

__all__ = [
    "image_router",
    "live_router",
    "video_router",
    "speech_router",
    "history_router",
    "ai_router",
]
