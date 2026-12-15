"""Detecto API entry point.

Run from the `backend/` folder:

    uvicorn main:app --reload

Then open http://localhost:8000/docs to see the interactive API docs.

Step 1 only has a /health endpoint. The detection and history routes are
added in the next steps.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings

settings = get_settings()

app = FastAPI(
    title="Detecto API",
    description="Real-time person detection and counting with YOLOv8.",
    version="0.1.0",
)

# CORS lets the React app (served on another port by Vite) call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["system"])
def health():
    """Simple check that the server is running, plus the active settings."""
    return {
        "status": "ok",
        "model_path": settings.model_path,
        "conf_threshold": settings.conf_threshold,
        "device": settings.device,
    }
