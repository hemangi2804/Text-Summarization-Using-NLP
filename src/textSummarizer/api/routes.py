"""HTTP routes for the summarisation API."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from textSummarizer import __version__
from textSummarizer.api.schemas import (
    HealthResponse,
    SummarizeRequest,
    SummarizeResponse,
)
from textSummarizer.components.document_loader import DocumentError, extract_text
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.constants import MAX_UPLOAD_BYTES, SUPPORTED_EXTENSIONS
from textSummarizer.logging import logger
from textSummarizer.pipeline.prediction import get_prediction_pipeline

router = APIRouter()

_app_config = ConfigurationManager().get_app_config()
_max_upload_bytes = min(_app_config.max_upload_mb * 1024 * 1024, MAX_UPLOAD_BYTES)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Report which engines this instance can serve. Used by Docker healthchecks."""
    pipeline = get_prediction_pipeline()
    return HealthResponse(**pipeline.health(), version=__version__)


@router.get("/config", tags=["system"])
def runtime_config() -> dict:
    """Expose the options the UI needs to render its controls."""
    return {
        "length_presets": ["short", "medium", "long"],
        "engines": ["auto", "abstractive", "extractive"],
        "output_formats": ["paragraph", "bullets"],
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_mb": round(_max_upload_bytes / (1024 * 1024)),
        "version": __version__,
    }


@router.post("/summarize", response_model=SummarizeResponse, tags=["summarize"])
def summarize_text(request: SummarizeRequest) -> SummarizeResponse:
    """Summarise pasted text."""
    pipeline = get_prediction_pipeline()
    try:
        result = pipeline.predict(
            text=request.text,
            length=request.length,
            engine=request.engine,
            output_format=request.output_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - unexpected runtime failure
        logger.exception("Summarisation failed")
        raise HTTPException(
            status_code=500, detail=f"Summarisation failed: {exc}"
        ) from exc

    return SummarizeResponse(**result.to_dict())


@router.post("/summarize/file", response_model=SummarizeResponse, tags=["summarize"])
async def summarize_file(
    file: UploadFile = File(..., description="A .txt, .md, .pdf or .docx file."),
    length: str = Form("medium"),
    engine: str = Form("auto"),
    output_format: str = Form("paragraph"),
) -> SummarizeResponse:
    """Extract text from an uploaded document, then summarise it."""
    if length not in {"short", "medium", "long"}:
        raise HTTPException(status_code=422, detail=f"Invalid length: {length}")
    if engine not in {"auto", "abstractive", "extractive"}:
        raise HTTPException(status_code=422, detail=f"Invalid engine: {engine}")
    if output_format not in {"paragraph", "bullets"}:
        raise HTTPException(
            status_code=422, detail=f"Invalid output_format: {output_format}"
        )

    data = await file.read()
    if len(data) > _max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File is {len(data) / 1024 / 1024:.1f} MB, over the "
                f"{_max_upload_bytes / 1024 / 1024:.0f} MB limit."
            ),
        )

    try:
        document = extract_text(data, file.filename or "upload")
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipeline = get_prediction_pipeline()
    try:
        result = pipeline.predict(
            text=document.text,
            length=length,
            engine=engine,
            output_format=output_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("Summarisation failed for %s", file.filename)
        raise HTTPException(
            status_code=500, detail=f"Summarisation failed: {exc}"
        ) from exc

    payload = result.to_dict()
    payload["source"] = document.to_dict()
    return SummarizeResponse(**payload)


@router.post("/extract", tags=["summarize"])
async def extract_only(file: UploadFile = File(...)) -> dict:
    """Return a document's text without summarising - useful for previewing."""
    data = await file.read()
    if len(data) > _max_upload_bytes:
        raise HTTPException(status_code=413, detail="File too large.")
    try:
        document = extract_text(data, file.filename or "upload")
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"text": document.text, "source": document.to_dict()}
