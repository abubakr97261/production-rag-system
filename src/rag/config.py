"""Central configuration (env-driven, prefix RAG_)."""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # LLM provider: "openai" (ChatGPT API), "ollama" (Ollama Cloud/local) or "anthropic" (Claude)
    llm_provider: str = "openai"
    llm_model: str = "gpt-5-mini"
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    # https://ollama.com = Ollama Cloud (needs OLLAMA_API_KEY); http://localhost:11434 = local Ollama
    ollama_host: str = "https://ollama.com"
    ollama_api_key: str = Field(default="", validation_alias="OLLAMA_API_KEY")

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Chunking
    chunk_size: int = 500        # tokens
    chunk_overlap: int = 80      # tokens

    # Retrieval
    candidate_k: int = 20        # per retriever, before fusion
    top_k: int = 5               # after re-ranking, sent to LLM
    rrf_k: int = 60              # Reciprocal Rank Fusion constant
    use_query_rewrite: bool = True
    use_reranker: bool = True

    # Storage
    storage_dir: Path = Path("storage")
    collection: str = "documents"


settings = Settings()
