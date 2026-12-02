"""RAG híbrido: BM25 + denso fusionados con RRF, re-ranking con cross-encoder.

Las unidades recuperables son oraciones de los papers (doc_id = paper_id, loc = índice de la oración).
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings


@dataclass
class Chunk:
    doc_id: str
    text: str
    loc: int


@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings()["rag"]["embedding_model"])


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings()["rag"]["reranker_model"])


def embed(texts: list[str]) -> np.ndarray:
    return embedder().encode(texts, normalize_embeddings=True)


def tokenize(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(t) > 1]


def rrf(rankings: list[list[int]], k: int) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


# ponytail: búsqueda densa por fuerza bruta en numpy; un proyecto tiene miles de oraciones.
# Pasar a FAISS/HNSW si el corpus pasa los ~100k chunks.
@dataclass
class Index:
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    bm25: BM25Okapi | None = None

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vecs = embed([c.text for c in chunks])
        self.vectors = vecs if self.vectors is None else np.vstack([self.vectors, vecs])
        self.chunks += chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def rankings(self, query: str, doc_ids: list[str] | None = None) -> dict[str, list[int]]:
        """Rankings por separado (para evaluar BM25 vs denso vs RRF)."""
        allowed = [i for i, c in enumerate(self.chunks) if not doc_ids or c.doc_id in doc_ids]
        if not allowed:
            return {"bm25": [], "dense": [], "rrf": []}
        bm25 = self.bm25.get_scores(tokenize(query))[allowed]
        dense = self.vectors[allowed] @ embed([query])[0]
        by_bm25 = [allowed[i] for i in np.argsort(-bm25)]
        by_dense = [allowed[i] for i in np.argsort(-dense)]
        return {"bm25": by_bm25, "dense": by_dense, "rrf": rrf([by_bm25, by_dense], settings()["rag"]["rrf_k"])}

    def search(self, query: str, top_k: int, doc_ids: list[str] | None = None) -> list[tuple[Chunk, float]]:
        """RRF -> pool de candidatos -> cross-encoder -> top_k."""
        pool = self.rankings(query, doc_ids)["rrf"][:settings()["rag"]["candidates"]]
        if not pool:
            return []
        scores = reranker().predict([(query, self.chunks[i].text) for i in pool])
        ranked = sorted(zip(pool, scores), key=lambda x: -x[1])[:top_k]
        return [(self.chunks[i], float(s)) for i, s in ranked]
