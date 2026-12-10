"""FastAPI app.

Endpoints
    POST /ask            {"question": "..."} -> {"answer": "...", "sources": [...]}   (task format)
    POST /ask/detailed   same + retrieved chunks, tool calls, timing, tokens          (used by the web page)
    POST /ingest         upload a PDF (or none = re-read the default book) and rebuild the index
    GET  /health         is the index loaded, is an LLM configured
    GET  /               small web page for chatting with the book
    GET  /figures/...    rendered figure images

Run:  uvicorn app.api.main:app --reload
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.schemas import AskDetailedResponse, AskRequest, AskResponse, ErrorResponse
from app.config import ROOT_DIR, settings
from app.ingest.build_index import build_index, load_or_build
from app.ingest.extract import PDFReadError
from app.llm.client import GeminiClient, LLMError
from app.qa.pipeline import AnswerResult, QAPipeline
from app.retrieval.index import Embedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

WEB_DIR = ROOT_DIR / "app" / "web"


class State:
    """Everything the endpoints need. Filled at startup; may hold an error instead."""

    pipeline: QAPipeline | None = None
    embedder: Embedder | None = None
    index_error: str | None = None
    llm_error: str | None = None
    lock = threading.Lock()  # one rebuild at a time


state = State()


def make_llm():
    try:
        return GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.llm_temperature,
                            settings.llm_timeout_s, settings.llm_max_retries,
                            fallback_models=settings.gemini_fallback_models), None
    except LLMError as exc:
        log.error("LLM not available: %s", exc)
        return None, str(exc)


def startup() -> None:
    state.embedder = Embedder(settings.embedding_model)
    llm, state.llm_error = make_llm()
    try:
        index = load_or_build(state.embedder)
        index.search("warm-up query", 1)  # load the embedding model now, not on the first question
        state.pipeline = QAPipeline(index, llm, top_k=settings.top_k)
        state.index_error = None
    except PDFReadError as exc:
        state.index_error = str(exc)
        log.error("Could not read the PDF: %s", exc)
    except Exception as exc:  # keep the API up so /health can explain the problem
        state.index_error = f"Index could not be built: {exc}"
        log.exception("Index build failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    startup()
    yield


app = FastAPI(
    title="Machine Learning Essentials - PDF chatbot",
    description="Answers questions using only the book, with sections, pages, tables and figures as sources.",
    version="1.0.0",
    lifespan=lifespan,
)
settings.figures_dir.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=settings.figures_dir), name="figures")


# ----------------------------------------------------------------------------
# Error handling: always a JSON {"detail": "..."} with a helpful message
# ----------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    messages = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err.get("loc", []) if p != "body")
        if err.get("type") == "json_invalid":
            messages.append("The request body is not valid JSON")
            continue
        msg = err.get("msg", "invalid value").removeprefix("Value error, ")
        messages.append(f"{where}: {msg}" if where else msg)
    return JSONResponse(status_code=422, content={"detail": "; ".join(messages) or "Invalid request"})


@app.exception_handler(LLMError)
async def llm_error(_: Request, exc: LLMError):
    log.error("LLM error: %s", exc)
    return JSONResponse(status_code=502, content={"detail": f"The language model failed: {exc}"})


@app.exception_handler(Exception)
async def unexpected_error(_: Request, exc: Exception):
    log.exception("Unexpected error")
    return JSONResponse(status_code=500, content={"detail": "Internal error. Check the server log."})


def require_pipeline() -> QAPipeline:
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail=state.index_error or "The book index is not ready yet.")
    if state.pipeline.llm is None:
        raise HTTPException(status_code=503, detail=state.llm_error or "No LLM configured.")
    return state.pipeline


def answer(question: str) -> AnswerResult:
    return require_pipeline().ask(question)


ERRORS = {422: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
@app.post("/ask", response_model=AskResponse, responses=ERRORS)
def ask(req: AskRequest) -> AskResponse:
    result = answer(req.question)
    return AskResponse(answer=result.answer, sources=[s.__dict__ for s in result.sources])


@app.post("/ask/detailed", response_model=AskDetailedResponse, responses=ERRORS)
def ask_detailed(req: AskRequest) -> AskDetailedResponse:
    result = answer(req.question)
    d = result.debug
    return AskDetailedResponse(
        answer=result.answer, sources=[s.__dict__ for s in result.sources], found=result.found,
        retrieved=d.get("retrieved", []), tool_calls=d.get("tool_calls", []), timing_s=d.get("timing_s", {}),
        tokens=d.get("tokens", {}), model=d.get("model", ""),
    )


@app.post("/ingest", responses={400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def ingest(file: UploadFile | None = File(default=None)):
    """Rebuild the index. With no file, the configured book is re-read. With a file, it must
    be a readable PDF; it replaces the current knowledge base (only if it builds successfully)."""
    if state.embedder is None:
        raise HTTPException(status_code=503, detail="Server is still starting")
    if not state.lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An index rebuild is already running")
    tmp_dir = Path(tempfile.mkdtemp(prefix="upload_"))
    try:
        pdf_path = settings.pdf_path
        if file is not None:
            name = Path(file.filename or "upload.pdf").name
            if not name.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only .pdf files are accepted")
            pdf_path = tmp_dir / name
            with open(pdf_path, "wb") as out:
                shutil.copyfileobj(file.file, out)
            size_mb = pdf_path.stat().st_size / 1e6
            if size_mb == 0:
                raise HTTPException(status_code=400, detail="The uploaded file is empty")
            if size_mb > settings.max_upload_mb:
                raise HTTPException(status_code=400, detail=f"File too large ({size_mb:.1f} MB > {settings.max_upload_mb} MB)")
        started = time.perf_counter()
        try:
            index = build_index(pdf_path, settings.index_dir, state.embedder)
        except PDFReadError as exc:
            raise HTTPException(status_code=400, detail=f"Cannot read the PDF: {exc}")
        llm = state.pipeline.llm if state.pipeline else make_llm()[0]
        state.pipeline = QAPipeline(index, llm, top_k=settings.top_k)
        state.index_error = None
        return {"status": "ok", "pdf": pdf_path.name, "seconds": round(time.perf_counter() - started, 1), **index.meta}
    finally:
        state.lock.release()
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/health")
def health():
    p = state.pipeline
    return {
        "status": "ok" if p is not None and p.llm is not None else "degraded",
        "index_loaded": p is not None,
        "index": p.index.meta if p else None,
        "index_error": state.index_error,
        "llm_configured": bool(p and p.llm),
        "llm_model": settings.gemini_model,
        "llm_fallback_models": list(settings.gemini_fallback_models),
        "llm_error": state.llm_error,
        "embedding_model": settings.embedding_model,
    }


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")
