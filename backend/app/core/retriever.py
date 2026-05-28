import logging
import pickle
import re
from pathlib import Path
from typing import Any
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue, PayloadSchemaType
from rank_bm25 import BM25Okapi
from app.config import settings

log = logging.getLogger("app.retriever")


BOOK_ALIASES = {
    "matt": "Matthew", "mt": "Matthew",
    "mk": "Mark", "mrk": "Mark",
    "lk": "Luke", "luk": "Luke",
    "jn": "John", "joh": "John",
    "rom": "Romans",
    "1 cor": "1 Corinthians", "1cor": "1 Corinthians",
    "2 cor": "2 Corinthians", "2cor": "2 Corinthians",
    "gal": "Galatians",
    "eph": "Ephesians",
    "phil": "Philippians",
    "col": "Colossians",
    "heb": "Hebrews",
    "rev": "Revelation",
    "gen": "Genesis",
    "ex": "Exodus", "exo": "Exodus",
    "lev": "Leviticus",
    "num": "Numbers",
    "deut": "Deuteronomy",
    "ps": "Psalms", "psa": "Psalms", "psalm": "Psalms",
    "prov": "Proverbs",
    "isa": "Isaiah",
    "jer": "Jeremiah",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def normalize_book(name: str) -> str:
    n = name.strip().lower()
    if n in BOOK_ALIASES:
        return BOOK_ALIASES[n]
    return name.strip().title()


class BibleRetriever:
    def __init__(self) -> None:
        self.embeddings: HuggingFaceEmbeddings | None = None
        self.reranker: CrossEncoder | None = None
        self.client: QdrantClient | None = None
        self.bm25: BM25Okapi | None = None
        self.bm25_payloads: list[dict] = []

    def load(self) -> None:
        log.info("[Retriever] Loading embedding model: %s", settings.embedding_model)
        self.embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)

        log.info("[Retriever] Loading reranker: %s", settings.reranker_model)
        self.reranker = CrossEncoder(settings.reranker_model)

        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        log.info("[Retriever] Connected to Qdrant Cloud at %s", settings.qdrant_url.split("//")[1].split(":")[0])

        self._ensure_payload_indexes()

        bm25_path = Path(settings.bm25_index_path)
        if bm25_path.exists():
            log.info("[Retriever] Loading BM25 index from %s", bm25_path)
            with open(bm25_path, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.bm25_payloads = data["payloads"]
            log.info("[Retriever] BM25 loaded (%d passages)", len(self.bm25_payloads))
        else:
            log.warning("[Retriever] BM25 index not found at %s — hybrid search disabled", bm25_path)

    def _ensure_payload_indexes(self) -> None:
        """Qdrant Cloud requires a payload index on any field used in filters.
        The reference-lookup path filters by `book` + `chapter`; the protestant
        denomination filter uses `deuterocanonical`. Only create what's missing."""
        assert self.client
        required = [
            ("book", PayloadSchemaType.KEYWORD),
            ("chapter", PayloadSchemaType.INTEGER),
            ("deuterocanonical", PayloadSchemaType.BOOL),
        ]
        try:
            info = self.client.get_collection(settings.qdrant_collection)
            existing = set((info.payload_schema or {}).keys())
        except Exception as e:
            log.warning("[Retriever] Could not read existing payload schema: %s", e)
            existing = set()

        for field, schema in required:
            if field in existing:
                log.info("[Retriever] Payload index already present: %s", field)
                continue
            try:
                self.client.create_payload_index(
                    collection_name=settings.qdrant_collection,
                    field_name=field,
                    field_schema=schema,
                )
                log.info("[Retriever] Created payload index: %s (%s)", field, schema.value)
            except Exception as e:
                log.warning("[Retriever] Failed to create payload index for '%s': %s", field, e)

    def _denomination_filter(self, denomination: str) -> Filter | None:
        if denomination == "protestant":
            return Filter(must=[FieldCondition(key="deuterocanonical", match=MatchValue(value=False))])
        return None

    def _extract_reference(self, query: str) -> tuple[str, int, int, int | None] | None:
        """Detect 'John 3:16' or '1 Corinthians 13:4-7'. Returns (book, chapter, verse_start, verse_end_or_None)."""
        pattern = r"\b((?:\d\s?)?[A-Za-z]+)\s+(\d+):(\d+)(?:-(\d+))?\b"
        m = re.search(pattern, query)
        if m:
            book = normalize_book(m.group(1))
            chapter = int(m.group(2))
            v_start = int(m.group(3))
            v_end = int(m.group(4)) if m.group(4) else None
            return book, chapter, v_start, v_end
        return None

    def _reference_lookup(self, book: str, chapter: int, v_start: int, v_end: int | None) -> list[dict]:
        """Pure metadata lookup — no embeddings used."""
        assert self.client
        filt = Filter(
            must=[
                FieldCondition(key="book", match=MatchValue(value=book)),
                FieldCondition(key="chapter", match=MatchValue(value=chapter)),
            ]
        )
        points, _ = self.client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=filt,
            limit=50,
            with_payload=True,
        )
        target_end = v_end if v_end else v_start
        results = []
        for p in points:
            payload = p.payload or {}
            ps, pe = payload.get("verse_start", 0), payload.get("verse_end", 0)
            if not (pe < v_start or ps > target_end):
                results.append({
                    "reference": payload.get("reference", "Unknown"),
                    "text": payload.get("text", ""),
                    "book": payload.get("book", ""),
                    "chapter": payload.get("chapter", 0),
                    "verse_start": payload.get("verse_start", 0),
                    "translation": payload.get("translation", "KJV"),
                    "score": 1.0,
                    "method": "reference_lookup",
                })
        log.info("[Retriever] Reference lookup returned %d exact matches", len(results))
        return results

    def _semantic_search(self, query: str, denomination: str, limit: int) -> list[dict]:
        assert self.client and self.embeddings
        qvec = self.embeddings.embed_query(query)
        hits = self.client.search(
            collection_name=settings.qdrant_collection,
            query_vector=qvec,
            query_filter=self._denomination_filter(denomination),
            limit=limit,
        )
        results = []
        for h in hits:
            p = h.payload or {}
            results.append({
                "reference": p.get("reference", "Unknown"),
                "text": p.get("text", ""),
                "book": p.get("book", ""),
                "chapter": p.get("chapter", 0),
                "verse_start": p.get("verse_start", 0),
                "translation": p.get("translation", "KJV"),
                "score": float(h.score),
                "method": "semantic",
            })
        return results

    def _bm25_search(self, query: str, denomination: str, limit: int) -> list[dict]:
        if not self.bm25:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit * 2]
        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            p = self.bm25_payloads[idx]
            if denomination == "protestant" and p.get("deuterocanonical"):
                continue
            results.append({
                "reference": p.get("reference", "Unknown"),
                "text": p.get("text", ""),
                "book": p.get("book", ""),
                "chapter": p.get("chapter", 0),
                "verse_start": p.get("verse_start", 0),
                "translation": p.get("translation", "KJV"),
                "score": float(scores[idx]),
                "method": "bm25",
            })
            if len(results) >= limit:
                break
        return results

    def _reciprocal_rank_fusion(self, lists: list[list[dict]], k: int = 60) -> list[dict]:
        """Merge multiple ranked lists using Reciprocal Rank Fusion."""
        scores: dict[str, float] = {}
        seen: dict[str, dict] = {}
        for results in lists:
            for rank, item in enumerate(results):
                key = item["reference"]
                scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
                if key not in seen:
                    seen[key] = item
        fused = []
        for ref, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            item = seen[ref].copy()
            item["rrf_score"] = rrf_score
            fused.append(item)
        return fused

    def _rerank(self, query: str, candidates: list[dict], top_n: int) -> list[dict]:
        if not self.reranker or not candidates:
            return candidates[:top_n]
        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.reranker.predict(pairs)
        for c, s in zip(candidates, ce_scores):
            c["rerank_score"] = float(s)
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        log.info("[Retriever] Reranked %d → top %d (best score=%.3f)",
                 len(candidates), top_n, reranked[0]["rerank_score"] if reranked else 0.0)
        return reranked[:top_n]

    def retrieve(self, query: str, denomination: str = "non-denominational", top_k: int | None = None) -> list[dict[str, Any]]:
        final_k = top_k or settings.top_k_final
        initial_k = settings.top_k_initial

        # Path 1: Reference detected → direct metadata lookup
        ref = self._extract_reference(query)
        if ref:
            book, chapter, v_start, v_end = ref
            log.info("[Retriever] Reference detected: %s %d:%d%s — direct lookup",
                     book, chapter, v_start, f"-{v_end}" if v_end else "")
            results = self._reference_lookup(book, chapter, v_start, v_end)
            if results:
                return results[:final_k]
            log.info("[Retriever] Reference lookup empty, falling back to hybrid")

        # Path 2: Hybrid search (semantic + BM25 + RRF + rerank)
        log.info("[Retriever] Hybrid search for: '%s' (initial=%d, final=%d, denom=%s)",
                 query[:60], initial_k, final_k, denomination)

        semantic = self._semantic_search(query, denomination, initial_k)
        bm25 = self._bm25_search(query, denomination, initial_k)
        log.info("[Retriever] Semantic=%d, BM25=%d candidates", len(semantic), len(bm25))

        fused = self._reciprocal_rank_fusion([semantic, bm25], k=settings.rrf_k)
        log.info("[Retriever] RRF fused → %d unique candidates", len(fused))

        reranked = self._rerank(query, fused[:initial_k], final_k)

        for r in reranked[:3]:
            log.info("[Retriever]   → %s (rerank=%.3f, method=%s)",
                     r["reference"], r.get("rerank_score", 0.0), r.get("method", "fused"))
        return reranked


retriever = BibleRetriever()