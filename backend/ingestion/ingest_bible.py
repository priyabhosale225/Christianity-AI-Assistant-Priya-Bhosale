import logging
import pickle
import re
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi

from app.config import settings
from app.logging_config import setup_logging
from ingestion.bible_loader import load_kjv, group_into_passages

setup_logging(settings.log_level)
log = logging.getLogger("ingest.main")


BIBLE_FILE = Path(__file__).parent / "data" / "bible_data.json"
BATCH_SIZE = 64


def tokenize(text: str) -> list[str]:
    """Simple tokenizer for BM25: lowercase, alphanumeric only."""
    return re.findall(r"[a-z0-9]+", text.lower())


def main():
    log.info("[Ingest] Starting Bible ingestion pipeline")

    if not BIBLE_FILE.exists():
        log.error("[Ingest] Bible file not found: %s", BIBLE_FILE)
        return

    # Step 1: Load
    verses = list(load_kjv(BIBLE_FILE))
    log.info("[Ingest] Loaded %d total verses", len(verses))

    # Step 2: Chunk
    passages = group_into_passages(verses, window=4)

    # Step 3: Embeddings
    log.info("[Ingest] Loading embedding model: %s", settings.embedding_model)
    embedder = HuggingFaceEmbeddings(model_name=settings.embedding_model)

    # Step 4: Qdrant collection
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    collections = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection in collections:
        log.info("[Ingest] Recreating existing collection: %s", settings.qdrant_collection)
        client.delete_collection(settings.qdrant_collection)

    sample = embedder.embed_query("test")
    dim = len(sample)
    log.info("[Ingest] Creating Qdrant collection (dim=%d)", dim)
    client.create_collection(
        collection_name=settings.qdrant_collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    # Step 5: Embed + upload + collect BM25 corpus
    log.info("[Ingest] Embedding and uploading %d passages in batches of %d", len(passages), BATCH_SIZE)
    bm25_corpus = []
    bm25_payloads = []
    total = 0
    for i in range(0, len(passages), BATCH_SIZE):
        batch = passages[i:i + BATCH_SIZE]
        texts = [p["text"] for p in batch]
        vectors = embedder.embed_documents(texts)

        points = []
        for p, vec in zip(batch, vectors):
            payload = {
                "book": p["book"],
                "chapter": p["chapter"],
                "verse_start": p["verse_start"],
                "verse_end": p["verse_end"],
                "reference": p["reference"],
                "text": p["text"],
                "translation": p["translation"],
                "deuterocanonical": p["deuterocanonical"],
            }
            points.append(PointStruct(id=str(uuid.uuid4()), vector=vec, payload=payload))
            bm25_corpus.append(tokenize(p["text"]))
            bm25_payloads.append(payload)

        client.upsert(collection_name=settings.qdrant_collection, points=points)
        total += len(points)
        log.info("[Ingest] Uploaded batch %d-%d (%d/%d)", i, i + len(batch), total, len(passages))

    log.info("[Ingest] Building BM25 index over %d passages", len(bm25_corpus))
    bm25 = BM25Okapi(bm25_corpus)

    bm25_path = Path(settings.bm25_index_path)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "payloads": bm25_payloads}, f)
    log.info("[Ingest] Saved BM25 index to %s", bm25_path)

    log.info("[Ingest] Done. %d passages indexed (dense + sparse)", total)


if __name__ == "__main__":
    main()