"""FastAPI service.  Run: uvicorn app.api:app --reload"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "src"))

import json
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag.ingestion.loaders import SUPPORTED
from rag.pipeline import RAGPipeline

app = FastAPI(title="RAG API", version="1.0")
rag = RAGPipeline()


class Query(BaseModel):
    question: str
    history: list[dict] = []
    stream: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": rag.store.count()}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)):
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            if Path(f.filename).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"Unsupported file: {f.filename}")
            dest = Path(tmp) / Path(f.filename).name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            total += rag.ingest(dest)
    return {"chunks_added": total, "chunks_indexed": rag.store.count()}


@app.post("/query")
def query(q: Query):
    if not q.stream:
        return rag.answer(q.question, q.history)

    r = rag.retrieve(q.question, q.history)

    def events():  # Server-Sent Events: sources first, then answer tokens
        sources = [{"id": i, "score": round(s.score, 4), **s.chunk.metadata} for i, s in enumerate(r.chunks, 1)]
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        for tok in rag.stream_answer(q.question, r, q.history):
            yield f"data: {json.dumps(tok)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.delete("/index")
def reset():
    rag.reset()
    return {"status": "cleared"}
