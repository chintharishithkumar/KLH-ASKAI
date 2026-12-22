"""Local API and web portal; run python app.py."""
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import (
    Index, ask, ollama, OllamaError, ProviderError,
    MODEL, EMBED_MODEL, SEMANTIC, OLLAMA_ENABLED, DEFAULT_RETRIEVAL_MODE,
    KEEP_ALIVE, NUM_CTX, NUM_PREDICT, RETRIEVE_LIMIT,
    DEFAULT_PROVIDER, GROQ_MODEL, GROQ_REASONING_EFFORT, groq_configured,
)

ROOT=Path(__file__).resolve().parent
RATE_LIMIT_PER_MIN=max(0,int(os.getenv("RATE_LIMIT_PER_MIN","12")))
_rate_buckets=defaultdict(deque)
_rate_lock=threading.Lock()
index=Index()

def _check_rate_limit(client_ip: str):
    if RATE_LIMIT_PER_MIN<=0:
        return None
    now=time.monotonic()
    cutoff=now-60.0
    with _rate_lock:
        bucket=_rate_buckets[client_ip]
        while bucket and bucket[0]<cutoff:
            bucket.popleft()
        if len(bucket)>=RATE_LIMIT_PER_MIN:
            retry_after=max(1,int(bucket[0]+60.0-now)+1)
            return retry_after
        bucket.append(now)
    return None

@asynccontextmanager
async def lifespan(_app):
    # Preload cached embeddings and keep Ollama warm in the background only when local Ollama is enabled.
    if OLLAMA_ENABLED and os.getenv("WARMUP_ON_START","1")!="0":
        threading.Thread(target=index.warmup_models,daemon=True).start()
    yield

app=FastAPI(title="KLH AskAI",version="1.0.0",lifespan=lifespan)
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")

class Question(BaseModel):
    question: str=Field(min_length=2,max_length=1500)
    provider: Optional[Literal["groq","ollama"]]=None

@app.get("/")
def home():
    return FileResponse(ROOT/"static"/"index.html")

@app.get("/document")
def document():
    return FileResponse(ROOT/"data"/"KLH_Document.pdf",media_type="application/pdf",
                        filename="KLH_Document.pdf",content_disposition_type="inline")

@app.get("/healthz")
def healthz():
    """Fast, dependency-free liveness endpoint for Render health checks."""
    return {
        "status":"ok",
        "provider":DEFAULT_PROVIDER,
        "groq_configured":groq_configured(),
        "retrieval_mode":DEFAULT_RETRIEVAL_MODE,
        "ollama_enabled":OLLAMA_ENABLED,
    }

@app.get("/api/health")
def health():
    if OLLAMA_ENABLED:
        try:
            names=[m["name"] for m in ollama("/api/tags",timeout=3).get("models",[])]
            def installed(name): return name in names or name+":latest" in names
            ready=installed(MODEL)
            embed_ready=installed(EMBED_MODEL)
            connected=True
        except OllamaError:
            ready=embed_ready=connected=False
    else:
        ready=embed_ready=connected=False
    return {"ollama":connected,"ollama_enabled":OLLAMA_ENABLED,
            "chat_ready":ready,"embedding_ready":embed_ready,
            "embedding_cached":index.vectors is not None,"model":MODEL,"embedding_model":EMBED_MODEL,
            "default_provider":DEFAULT_PROVIDER,
            "groq_configured":groq_configured(),"groq_model":GROQ_MODEL,
            "groq_reasoning_effort":GROQ_REASONING_EFFORT,
            "semantic_enabled":SEMANTIC,"retrieval_mode":DEFAULT_RETRIEVAL_MODE,
            "pages":index.payload["pages"],"chunks":len(index.chunks),
            "retrieve_limit":RETRIEVE_LIMIT,"num_ctx":NUM_CTX,"num_predict":NUM_PREDICT,"keep_alive":KEEP_ALIVE}

@app.post("/api/ask")
def answer(body:Question,request:Request):
    q=body.question.strip()
    if len(q)<2: raise HTTPException(422,"Enter a question.")
    forwarded=request.headers.get("x-forwarded-for","").split(",")[0].strip()
    client_ip=forwarded or (request.client.host if request.client else "local")
    retry_after=_check_rate_limit(client_ip)
    if retry_after is not None:
        return JSONResponse(
            status_code=429,
            headers={"Retry-After":str(retry_after)},
            content={"detail":f"Too many requests. Please wait {retry_after}s before asking another question."},
        )
    try:
        return ask(index,q,provider=body.provider)
    except ProviderError as e:
        headers={}
        ra=getattr(e,"retry_after",None)
        if ra:
            headers["Retry-After"]=str(ra)
        return JSONResponse(status_code=e.status_code,headers=headers,content={"detail":str(e)})

@app.post("/api/search")
def search(body:Question):
    # Diagnostics only: actual answer generation occurs at /api/ask.
    chunks,mode,warning=index.retrieve(body.question)
    return {"chunks":chunks,"mode":mode,"warning":warning}

if __name__=="__main__":
    import uvicorn
    host=os.environ.get("HOST","127.0.0.1")
    port=int(os.environ.get("PORT","8000"))
    uvicorn.run(app,host=host,port=port)
