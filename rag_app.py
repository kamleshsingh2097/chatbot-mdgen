import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException ,UploadFile,File,Form,status
from fastapi.staticfiles import StaticFiles
from models import AskApiResponse,AskRequest
from store import KnowledgeStore,RagPipeline,RETRIEVAL_MODE
from logger_config import get_logger

logger=get_logger(__name__)

store = KnowledgeStore()
pipeline = RagPipeline(store)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """On startup, index docusaurus/docs/<portal>/** (only new / changed / deleted files do any work)."""
    if os.getenv("AUTO_SYNC", "true").lower() in ("1", "true", "yes"):
        if store.docs_root.is_dir():
            try:
                summary = store.sync_docusaurus()
                logger.info("Startup sync finished: %s", summary)
            except Exception:
                logger.exception("Startup docusaurus sync failed")
        else:
            logger.warning("Docs folder %s not found, skipping startup sync. Set DOCUSAURUS_DIR.", store.docs_root)
    yield


app = FastAPI(title="AI Knowledge Assistant", version="2.0", lifespan=lifespan)

# docusaurus/static is served at /static, so a screenshot written as /img/admin/login.png in the MDX
# is reachable at /static/img/admin/login.png. Answers return those URLs in sources[].images.
if store.static_root.is_dir():
    app.mount("/static", StaticFiles(directory=str(store.static_root)), name="static")
else:
    logger.warning("Static folder %s not found, screenshots will not be served.", store.static_root)



@app.get("/")
def root():
    return {"app": "AI Knowledge Assistant", "version": "2.0",
            "mode": "live",
            "retrieval": RETRIEVAL_MODE,
            "portals": store.portals(),
            "documents": len(store.documents), "chunks": len(store.records)}


@app.get("/documents")
def list_documents(portal: str | None = None):
    portal = portal.strip().lower() if portal else None
    return [{"name": name, "chunks": count,
             "portal": store.doc_meta.get(name, {}).get("portal", ""),
             "title": store.doc_meta.get(name, {}).get("title", name)}
            for name, count in store.documents.items()
            if not portal or store.doc_meta.get(name, {}).get("portal", "") == portal]


@app.post("/documents", status_code=201)
async def add_document(file: UploadFile=File(...), portal: str | None = Form(None)):
    if file.filename.lower().endswith((".docx",".md",".mdx",".txt",".pdf")):
        if file.filename in store.documents:
            raise HTTPException(status_code=409,
                                detail="Document '" + file.filename + "' already exists.")
        try:
            raw_bytes = await file.read()
            text_content = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            logger.error("Failed to decode uploaded file '%s' as UTF-8", file.filename)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File could not be parsed. Please upload a valid UTF-8 text file.")
        added = store.add_document(file.filename,text_content,portal=portal)
        logger.info("Uploaded and processed file '%s' (%d chunks)", file.filename, added)
        return {"document": file.filename, "chunks_stored": added,
                "total_chunks": len(store.records)}

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="only docx,md,mdx,txt,pdf files are allowed"
    )


@app.post("/sync")
def sync_documents():
    """
    Re-scan docusaurus/docs after the MDX generator has produced new pages.
    Adds new files, re-indexes changed ones, removes deleted ones. (Plain `def` so FastAPI runs it in a
    worker thread and the server keeps answering while the embeddings are computed.)
    """
    if not store.docs_root.is_dir():
        raise HTTPException(status_code=404, detail=f"Docs folder not found: {store.docs_root}")
    return store.sync_docusaurus()


chat_history=[]
@app.post("/ask", response_model=AskApiResponse)
async def ask(request: AskRequest):
    if request.portal and request.portal not in store.portals():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown portal '{request.portal}'. Available portals: {store.portals()}")

    result = await pipeline.answer(request.question, history=chat_history, portal=request.portal)

    chat_history.append({"role": "user", "content": request.question})
    chat_history.append({"role": "assistant", "content": result.answer})
    logger.info("chat history right now after the request: "+str(chat_history))

    return result
