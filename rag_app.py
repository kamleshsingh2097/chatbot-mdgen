"""
FastAPI multi-portal Documentation Chatbot backend (Phase 1).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ai_client import create_llm_client
from config import ALLOWED_PORTALS, settings
from logger_config import get_logger, log_chat_interaction
from models import ChatRequest, ChatResponse
from pii_masker import mask_history, mask_pii
from rate_limiter import enforce_rate_limit
from security import verify_portal_access, verify_sync_key
from store import PortalRegistry

logger = get_logger(__name__)

registry = PortalRegistry()
llm_client = create_llm_client()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.AUTO_SYNC:
        try:
            summary = registry.sync_all()
            logger.info("Startup multi-portal sync complete: %s", summary)
        except Exception:
            logger.exception("Startup sync failed")
    yield


app = FastAPI(
    title="Multi-Portal Documentation Chatbot",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Portal-Key", "X-Sync-Key"],
)

if registry.static_root.is_dir():
    app.mount("/static", StaticFiles(directory=str(registry.static_root)), name="static")
else:
    logger.warning("Static folder not found at %s", registry.static_root)


@app.get("/api/v1/health")
def health():
    return {
        "status": "ok",
        "llm_provider": settings.LLM_PROVIDER,
        "embedding_model": settings.EMBEDDING_MODEL,
        "retrieval_mode": settings.RETRIEVAL_MODE,
        "portals": {
            pid: {
                "documents": len(registry.get_store(pid).manifest),
                "chunks": len(registry.get_store(pid).records),
            }
            for pid in ALLOWED_PORTALS
        },
    }


@app.post("/api/v1/sync", dependencies=[Depends(verify_sync_key)])
def sync_portals(portal_id: str | None = Query(default=None)):
    """Incrementally sync one portal or all portals from docusaurus/docs/."""
    if portal_id and portal_id not in ALLOWED_PORTALS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid portal_id '{portal_id}'. Allowed: {list(ALLOWED_PORTALS)}",
        )
    return registry.sync_all(portal_id=portal_id)


@app.post("/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(enforce_rate_limit)])
async def chat(
    request: ChatRequest,
    x_portal_key: str | None = Header(default=None, alias="X-Portal-Key"),
):
    # 1. Strict server-side portal isolation check
    verified_portal = verify_portal_access(request.portal_id, x_portal_key)

    # 2. GovCon PII masking BEFORE logging, retrieval, or LLM calls
    masked_question, redacted_types = mask_pii(request.question)
    if redacted_types:
        logger.info("[%s] Masked PII categories in query: %s", verified_portal, redacted_types)

    raw_history = [{"role": t.role, "content": t.content} for t in request.history]
    masked_history = mask_history(raw_history)

    # 3. Route strictly to that portal's isolated FAISS + BM25 index
    portal_store = registry.get_store(verified_portal)

    response = await llm_client.generate_answer(
        retriever=portal_store,
        portal_id=verified_portal,
        history=masked_history,
        question=masked_question,
        static_root=registry.static_root,
    )

    # 4. Log PII-masked query, reply, mode, and citations
    log_chat_interaction(
        logger=logger,
        portal_id=verified_portal,
        masked_question=masked_question,
        answer=response.answer,
        mode=response.mode,
        citation_urls=[src.url for src in response.sources if src.url],
        pii_redacted=redacted_types,
    )

    return response