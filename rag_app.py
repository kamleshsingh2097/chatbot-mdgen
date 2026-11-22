import os 
from fastapi import FastAPI, HTTPException ,UploadFile,File,status
from models import AskResponse,AskRequest
from store import KnowledgeStore,RagPipeline
from logger_config import get_logger

logger=get_logger(__name__)
 
app = FastAPI(title="AI Knowledge Assistant", version="1.0") 
store = KnowledgeStore() 
pipeline = RagPipeline(store) 
 

 
@app.get("/") 
def root(): 
    return {"app": "AI Knowledge Assistant", "version": "1.0", 
            "mode": "live", 
            "documents": len(store.documents), "chunks": len(store.records)} 
 
 
@app.get("/documents") 
def list_documents(): 
    return [{"name": name, "chunks": count} 
            for name, count in store.documents.items()] 
 
 
@app.post("/documents", status_code=201) 
async def add_document(file: UploadFile=File(...)): 
    if file.filename.endswith((".docx",".md",".txt",".pdf")):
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
        added = store.add_document(file.filename,text_content) 
        logger.info("Uploaded and processed file '%s' (%d chunks)", file.filename, added)
        return {"document": file.filename, "chunks_stored": added, 
                "total_chunks": len(store.records)} 
    
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="only docx,md,txt,pdf files are allowed"
    ) 

chat_history=[]
@app.post("/ask", response_model=AskResponse) 
async def ask(request: AskRequest): 
    result = await pipeline.answer(request.question, history=chat_history)

    chat_history.append({"role": "user", "content": request.question})
    chat_history.append({"role": "assistant", "content": result.answer})
    logger.info("chat history right now after the request: "+str(chat_history))
    
    return AskResponse(question=request.question, answer=result.answer,sources=result.sources, mode=result.mode)

