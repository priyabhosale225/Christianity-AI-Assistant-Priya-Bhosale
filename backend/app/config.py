from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False)

    groq_api_key: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str = "bible_verses"
    bm25_index_path: str = "./bm25_storage/bm25_index.pkl"
    redis_url: str = "redis://localhost:6379"
    redis_ttl_seconds: int = 3600
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_model_small: str = "llama-3.1-8b-instant"
    moderation_model: str = "llama-guard-3-8b"
    top_k_initial: int = 20
    top_k_final: int = 6
    confidence_threshold: float = 0.5
    rrf_k: int = 60
    log_level: str = "INFO"


settings = Settings()