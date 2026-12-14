import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse,StreamingResponse
from rag_app.config import BASE_DIR
from rag_app.generator import ask, ask_stream
from rag_app.ingest import SUPPORTED_EXTS, ingest_file
from rag_app.retriever import HybridRetriever
from rag_app.store import MilvusStore

UPLOAD_DIR=BASE_DIR /"docs"
UPLOAD_DIR.mkdir(parents=True,exist_ok=True)

@asynccontextmanager
async def lifespan(app:FastAPI):
    t0=time.perf_counter()
    store=MilvusStore()
    retriever=HybridRetriever(store=store)
    app.state.store=store
    app.state.retriever=retriever
    print(f"[API] 启动预热完成，耗时 {time.perf_counter() - t0:.2f}s，当前文档：{store.list_docs()}")
    yield
    print("[API] 服务已安全关闭")

app=FastAPI(title="Personal RAG Service",lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_request_time(request:Request,call_next):
    t0=time.perf_counter()
    response = await call_next(request)
    cost_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-Ms"] = f"{cost_ms:.1f}"
    print(f"[HTTP] {request.method} {request.url.path} -> {response.status_code} ({cost_ms:.1f}ms)")
    return response

@app.get("/")
def index():
    return FileResponse(BASE_DIR/"static"/"index.html")
@app.get("/health")
def health():
    return {"status": "ok"}
@app.get("/docs_list")
def docs_list(request:Request):
    return {"docs":request.app.state.store.list_docs()}
@app.post("/upload")
async def upload_doc(request:Request,file:UploadFile=File(...)):
    filename=Path(file.filename or "").name
    suffix= Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        raise HTTPException(status_code=400,detail=f"仅支持{SUPPORTED_EXTS}文件")
    save_path=UPLOAD_DIR /filename
    content=await file.read()
    save_path.write_bytes(content)
    store=request.app.state.store
    chunks_count=ingest_file(save_path,store=store)
    request.app.state.retriever.refresh_index()
    return {"source": filename, "chunks": chunks_count}
@app.delete("/docs/{source}")
def delete_doc(source:str,request:Request):
    store=request.app.state.store
    store.delete_document(source)
    request.app.state.retriever.refresh_index()
    return {"deleted": source, "remaining": store.list_docs()}

class ChatRequest(BaseModel):
    query:str = Field(...,min_length=1,description="用户问题")
    session_id:str = Field(default="default",description="会话ID，用于多轮记忆")

@app.post("/chat")
def chat(req:ChatRequest,request:Request):
    retriever = request.app.state.retriever
    return ask(req.query,retriever=retriever,session_id=req.session_id)

@app.post("/chat/stream")
def chat_stream(req:ChatRequest,request:Request):
    retriever = request.app.state.retriever

    def event_generator():
        try:
            for event in ask_stream(req.query,retriever=retriever,session_id=req.session_id):
                yield f"data: {json.dumps(event,ensure_ascii=False)}\n\n"
        except Exception as e:
            err_event={"type":"error","message":str(e)}
            yield f"data: {json.dumps(err_event,ensure_ascii=False)}\n\n"
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )