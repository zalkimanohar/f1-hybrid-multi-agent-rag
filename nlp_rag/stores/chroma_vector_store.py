"""ChromaDB dense vector retrieval and Reciprocal Rank Fusion (RRF) with TF-IDF lexical search."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

# Compatibility shim for older ChromaDB versions running under NumPy >= 2.0
if not hasattr(np, "float_"):
    np.float_ = np.float64  # type: ignore[attr-defined]
if not hasattr(np, "int_"):
    np.int_ = np.int64  # type: ignore[attr-defined]
if not hasattr(np, "uint"):
    np.uint = np.uint64  # type: ignore[attr-defined]

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from nlp_rag.classical_nlp import TfidfLexicalRetriever


class HashingEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic local fallback embedding function when external HF weights are unavailable."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: List[List[float]] = []
        for doc in input:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = doc.lower().split()
            if not tokens:
                vectors.append(vec.tolist())
                continue
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vec[idx] += sign
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
            vectors.append(vec.tolist())
        return vectors


def _build_local_embedding_fn(model_name: str) -> EmbeddingFunction[Documents]:
    try:
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        ef = SentenceTransformerEmbeddingFunction(model_name=model_name)
        _ = ef(["warmup check"])
        return ef
    except Exception:
        return HashingEmbeddingFunction(dim=384)


class ChromaHybridTextStore:
    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "f1_nlp_corpus",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_fn = _build_local_embedding_fn(embedding_model)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )
        self.lexical_retriever: Optional[TfidfLexicalRetriever] = None
        self._chunk_lookup: Dict[str, Dict[str, Any]] = {}

    def index_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        if not chunks:
            return 0
        ids = [str(c["chunk_id"]) for c in chunks]
        docs = [str(c["text"]) for c in chunks]
        metas: List[Dict[str, Any]] = []
        for c in chunks:
            meta = {
                "source_type": str(c.get("source_type", "corpus")),
                "source_file": str(c.get("source_file", "")),
            }
            if c.get("season") is not None:
                meta["season"] = int(c["season"])
            if c.get("circuit"):
                meta["circuit"] = str(c["circuit"])
            metas.append(meta)
            self._chunk_lookup[str(c["chunk_id"])] = c

        self.collection.upsert(ids=ids, documents=docs, metadatas=metas)
        self.lexical_retriever = TfidfLexicalRetriever(ngram_range=(1, 2)).fit_chunks(chunks)
        return len(ids)

    def query_dense(self, query_text: str, n_results: int = 10) -> List[Dict[str, Any]]:
        count = self.collection.count()
        if count == 0:
            return []
        k = min(max(1, int(n_results)), count)
        res = self.collection.query(query_texts=[query_text], n_results=k)
        docs = (res.get("documents") or [[]])[0]
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        items: List[Dict[str, Any]] = []
        for rank, doc in enumerate(docs, start=1):
            cid = ids[rank - 1] if rank - 1 < len(ids) else f"vec_{rank}"
            dist = float(dists[rank - 1]) if rank - 1 < len(dists) and dists[rank - 1] is not None else 1.0
            items.append({
                "id": cid,
                "source": "chroma_dense",
                "dense_rank": rank,
                "dense_score": round(1.0 / (1.0 + max(0.0, dist)), 4),
                "text": doc,
                "metadata": metas[rank - 1] if rank - 1 < len(metas) else {},
            })
        return items

    def query_hybrid_rrf(
        self,
        query_text: str,
        n_results: int = 10,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """Combine dense ChromaDB retrieval and TF-IDF + N-gram lexical retrieval via Reciprocal Rank Fusion."""
        dense_hits = self.query_dense(query_text, n_results=max(n_results * 2, 10))
        lex_hits = (
            self.lexical_retriever.retrieve(query_text, top_k=max(n_results * 2, 10))
            if self.lexical_retriever
            else []
        )

        dw = max(0.0, float(dense_weight))
        lw = max(0.0, float(lexical_weight))
        if dw == 0.0 and lw == 0.0:
            dw, lw = 1.0, 1.0

        fused: Dict[str, Dict[str, Any]] = {}
        for item in dense_hits:
            cid = item["id"]
            rank = item["dense_rank"]
            fused[cid] = {
                "id": cid,
                "source": "hybrid_dense_tfidf",
                "text": item["text"],
                "metadata": item.get("metadata", {}),
                "dense_rank": rank,
                "tfidf_rank": None,
                "rrf_score": dw * (1.0 / (rrf_k + rank)),
            }

        for item in lex_hits:
            cid = item["chunk_id"]
            rank = item["rank"]
            rrf_add = lw * (1.0 / (rrf_k + rank))
            lookup_meta = self._chunk_lookup.get(cid, {})
            fallback_meta = {
                k: lookup_meta[k]
                for k in ("source_type", "source_file", "season", "circuit")
                if k in lookup_meta and lookup_meta[k] is not None
            }
            if cid in fused:
                fused[cid]["tfidf_rank"] = rank
                fused[cid]["rrf_score"] += rrf_add
                if not fused[cid].get("metadata") and fallback_meta:
                    fused[cid]["metadata"] = fallback_meta
            else:
                fused[cid] = {
                    "id": cid,
                    "source": "hybrid_dense_tfidf",
                    "text": item["text"],
                    "metadata": item.get("metadata") or fallback_meta,
                    "dense_rank": None,
                    "tfidf_rank": rank,
                    "rrf_score": rrf_add,
                }

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[:n_results]
        for r in ranked:
            r["rrf_score"] = round(float(r["rrf_score"]), 6)
        return ranked