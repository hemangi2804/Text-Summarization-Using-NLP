"""FastAPI application: serves the web UI and the summarisation API.

Run locally with::

    uvicorn app:app --reload

or simply ``python app.py``.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Make ``src`` importable when running from a source checkout without install.
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402

from textSummarizer import __version__  # noqa: E402
from textSummarizer.api.routes import router  # noqa: E402
from textSummarizer.config.configuration import ConfigurationManager  # noqa: E402
from textSummarizer.logging import logger  # noqa: E402
from textSummarizer.pipeline.prediction import get_prediction_pipeline  # noqa: E402

app_config = ConfigurationManager().get_app_config()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Optionally pre-load the model so the first request is not slow.

    Set ``TS_WARMUP=1`` in production. Left off by default so local startup and
    the test suite stay fast.
    """
    if os.environ.get("TS_WARMUP", "0") == "1":
        logger.info("TS_WARMUP=1 - pre-loading the summarisation model ...")
        get_prediction_pipeline().warmup()
    else:
        logger.info("Startup complete. Model will load on first request.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title=app_config.title,
    description=app_config.description,
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=app_config.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request):
    """Serve the single-page web UI."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "title": app_config.title,
            "description": app_config.description,
            "version": __version__,
            "max_upload_mb": app_config.max_upload_mb,
        },
    )


@app.exception_handler(500)
async def internal_error_handler(_: Request, exc: Exception) -> JSONResponse:
    """Never leak a stack trace to the browser."""
    logger.exception("Unhandled server error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Check the logs."},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=app_config.host,
        port=app_config.port,
        reload=bool(os.environ.get("TS_RELOAD")),
    )
