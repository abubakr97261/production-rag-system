# 📚 Production-Style RAG System

A RAG (Retrieval-Augmented Generation) system with everything a production pipeline needs:
**hybrid retrieval, rank fusion, cross-encoder re-ranking, query rewriting, cited and streamed answers, evaluation, a REST API, and a chat UI.**

## Architecture

```mermaid
flowchart LR
  subgraph Indexing
    A[PDF / MD / TXT / HTML] --> B[Loaders + metadata]
    B --> C[Token-aware recursive chunker]
    C --> D[BGE embeddings]
    D --> E[(ChromaDB - HNSW)]
    C --> F[(BM25 index)]
  end
  subgraph Query
    Q[User question + chat history] --> R[LLM query rewriting<br/>multi-query]
    R --> S1[Dense search]
    R --> S2[BM25 search]
    E --> S1
    F --> S2
    S1 --> T[Reciprocal Rank Fusion]
    S2 --> T
    T --> U[Cross-encoder re-ranker]
    U --> V[Grounded prompt with numbered sources]
    V --> W[LLM - OpenAI / Ollama Cloud / Claude<br/>streamed answer with citations]
  end
```

| Component | Choice | Why |
|---|---|---|
| Loading | pypdf, BeautifulSoup | Keeps page numbers so citations can point to a page |
| Chunking | Recursive, token-aware, with overlap | Splits at paragraph/sentence boundaries first; overlap keeps context across chunks |
| Embeddings | `BAAI/bge-small-en-v1.5` (local) | Strong retrieval quality, runs locally for free; uses BGE's query instruction prefix |
| Vector DB | ChromaDB (cosine, HNSW) | Stored on disk; upserts are idempotent because chunk IDs are deterministic |
| Sparse search | BM25+ | Catches exact terms (codes, names, numbers) that embeddings miss |
| Fusion | Reciprocal Rank Fusion (k=60) | Merges ranked lists whose scores aren't on the same scale |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` cross-encoder | High-precision scoring, run only on the top 20 candidates |
| Query transform | LLM multi-query rewrite | Finds more relevant passages for vague or multi-part questions; uses chat history |
| Generation | OpenAI ChatGPT API (`gpt-5-mini`), switchable to Ollama Cloud or Claude, streaming | Answers only from the context, with inline `[n]` citations, and says when it doesn't know |
| Evaluation | Hit@k, MRR + LLM-as-judge | Measures retrieval and generation separately (faithfulness, relevance, correctness) |
| Serving | FastAPI (SSE streaming) + Streamlit | REST API plus a demo UI |

## Demo

Indexed a 50-page Master's thesis (73 chunks) and asked about its methodology and results tables. Every claim is cited back to its source chunk.

![Architecture](Results/linkedin/01_architecture.png)
![Demo: methodology question](Results/linkedin/02_demo_methodology.png)
![Demo: results-table question](Results/linkedin/03_demo_results.png)

## Quickstart (bring your own API key)

Requires **Python 3.10+**. Embeddings and re-ranking run locally, so you only need a key for the LLM. Pick **one** provider:

| Provider | Get a key | `.env` settings |
|---|---|---|
| **OpenAI** (default) | https://platform.openai.com/api-keys | `RAG_LLM_PROVIDER=openai` · `OPENAI_API_KEY=...` · `RAG_LLM_MODEL=gpt-5-mini` |
| **Ollama Cloud** (free tier) | https://ollama.com/settings/keys | `RAG_LLM_PROVIDER=ollama` · `OLLAMA_API_KEY=...` · `RAG_LLM_MODEL=gpt-oss:120b` |
| **Anthropic Claude** | https://console.anthropic.com | `RAG_LLM_PROVIDER=anthropic` · `ANTHROPIC_API_KEY=...` · `RAG_LLM_MODEL=claude-opus-5-5` |

```bash
git clone https://github.com/abubakr97261/production-rag-system.git && cd production-rag-system
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env
# edit .env: set your provider, model and API key

python list_models.py           # optional: shows which models your key can call
python ingest.py data/sample --reset
streamlit run app/streamlit_app.py
```

Open http://localhost:8501, then upload your own PDFs from the sidebar or click **Load sample docs**.
The first run downloads the embedding and re-ranker models (~150 MB).

**REST API:** `uvicorn app.api:app --reload`, then open http://localhost:8000/docs
- `POST /ingest` (multipart files) · `POST /query` `{"question": "...", "stream": true}` · `GET /health` · `DELETE /index`

**Docker:**
```bash
docker build -t rag-system .
docker run -p 8000:8000 --env-file .env rag-system
```

> Your `.env` is git-ignored. Never commit API keys.

## Evaluation

```powershell
$env:PYTHONPATH="src"; python -m rag.evaluation.run_eval --no-judge   # retrieval only, free
$env:PYTHONPATH="src"; python -m rag.evaluation.run_eval              # + LLM judge
```

## Tests
```powershell
python -m pytest
```

## Project layout
```
src/rag/
  ingestion/   loaders.py, chunker.py
  retrieval/   embeddings.py, vector_store.py, bm25.py, fusion.py, reranker.py
  generation/  llm.py, query_transform.py, prompts.py
  evaluation/  metrics.py, run_eval.py
  pipeline.py  config.py  models.py
app/           api.py (FastAPI), streamlit_app.py
eval/          eval_set.jsonl
```

## Ideas for extending it
Semantic caching · metadata filters / multi-tenant collections · parent-document retrieval · GraphRAG · agentic tool-calling retrieval · OpenTelemetry tracing.
