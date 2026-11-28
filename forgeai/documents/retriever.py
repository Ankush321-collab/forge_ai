"""Hybrid vector + BM25 lexical retrieval with persistent index storage."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from forgeai.llm import LLMProvider
from forgeai.schemas.common import EvidenceRef
from forgeai.schemas.documents import ChunkManifest, ChunkRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical matching."""
    return _TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Combines normalized cosine vector similarity with BM25 lexical fallback."""

    def __init__(
        self,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray | None = None,
        provider: LLMProvider | None = None,
        lexical_weight: float = 0.4,
        vector_weight: float = 0.6,
    ) -> None:
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.provider = provider
        self.lexical_weight = lexical_weight
        self.vector_weight = vector_weight

        # Precompute BM25 structures
        self._doc_tokens: list[list[str]] = [tokenize(c.text) for c in chunks]
        self._doc_tf: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        self._df: Counter[str] = Counter()
        for tf in self._doc_tf:
            for term in tf:
                self._df[term] += 1

        self.embeddings: np.ndarray | None = None
        if embeddings is not None and len(embeddings) == len(chunks) and embeddings.size > 0:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self.embeddings = (embeddings / norms).astype(np.float32)

    @classmethod
    def build(
        cls,
        chunks: list[ChunkRecord],
        provider: LLMProvider | None = None,
        lexical_weight: float = 0.4,
        vector_weight: float = 0.6,
    ) -> HybridRetriever:
        """Construct retriever, computing dense embeddings when a provider is given."""
        emb_array: np.ndarray | None = None
        if provider is not None and chunks:
            try:
                vecs = provider.embed([c.text for c in chunks])
                if vecs and len(vecs) == len(chunks):
                    emb_array = np.asarray(vecs, dtype=np.float32)
            except Exception:
                # Explicit lexical fallback if embeddings fail
                emb_array = None

        return cls(
            chunks=chunks,
            embeddings=emb_array,
            provider=provider,
            lexical_weight=lexical_weight,
            vector_weight=vector_weight,
        )

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0:
            return scores
        q_tokens = tokenize(query)
        if not q_tokens:
            return scores

        for term in q_tokens:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for idx, tf_map in enumerate(self._doc_tf):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + k1 * (1.0 - b + b * (dl / max(self._avgdl, 1e-6)))
                scores[idx] += float(idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6)))

        max_s = float(np.max(scores)) if scores.size else 0.0
        if max_s > 0.0:
            scores = scores / max_s
        return scores

    def _vector_scores(self, query: str) -> np.ndarray | None:
        if self.embeddings is None or self.provider is None or not self.chunks:
            return None
        try:
            q_vecs = self.provider.embed([query])
            if not q_vecs or not q_vecs[0]:
                return None
            q = np.asarray(q_vecs[0], dtype=np.float32)
            norm = float(np.linalg.norm(q))
            if norm == 0.0:
                return None
            q = q / norm
            sims = self.embeddings @ q
            # Map [-1, 1] -> [0, 1]
            sims = np.clip((sims + 1.0) / 2.0, 0.0, 1.0)
            return np.asarray(sims, dtype=np.float32)
        except Exception:
            return None

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.0,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[EvidenceRef]:
        """Retrieve ranked chunks matching query and optional metadata filters."""
        if not self.chunks:
            return []

        lex_scores = self._bm25_scores(query)
        vec_scores = self._vector_scores(query)

        if vec_scores is not None:
            combined = self.lexical_weight * lex_scores + self.vector_weight * vec_scores
        else:
            combined = lex_scores

        # If query had zero lexical matches and no vector scores, combined is all zeros
        candidates: list[tuple[int, float]] = []
        for idx, chunk in enumerate(self.chunks):
            if metadata_filters:
                skip = False
                for fk, fv in metadata_filters.items():
                    chunk_val = getattr(chunk, fk, chunk.metadata.get(fk))
                    if isinstance(fv, list):
                        if chunk_val not in fv:
                            skip = True
                            break
                    elif chunk_val != fv:
                        skip = True
                        break
                if skip:
                    continue

            score = float(combined[idx])
            if score >= min_score and score > 0.0:
                candidates.append((idx, score))

        candidates.sort(key=lambda item: item[1], reverse=True)
        results: list[EvidenceRef] = []
        for idx, score in candidates[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                EvidenceRef(
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    score=round(min(max(score, 0.0), 1.0), 4),
                    location=chunk.location,
                    excerpt=chunk.text[:280],
                )
            )
        return results

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        return self.chunk_by_id.get(chunk_id)

    def save(self, index_dir: Path) -> None:
        """Persist dense embeddings alongside chunk manifest."""
        index_dir.mkdir(parents=True, exist_ok=True)
        if self.embeddings is not None:
            np.savez_compressed(index_dir / "embeddings.npz", embeddings=self.embeddings)

    @classmethod
    def load(
        cls,
        index_dir: Path,
        provider: LLMProvider | None = None,
        lexical_weight: float = 0.4,
        vector_weight: float = 0.6,
    ) -> HybridRetriever:
        """Load persisted chunk manifest and optional embeddings."""
        manifest_path = index_dir / "chunk_manifest.json"
        manifest = ChunkManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        emb_path = index_dir / "embeddings.npz"
        embeddings: np.ndarray | None = None
        if emb_path.exists():
            with np.load(emb_path) as data:
                embeddings = data["embeddings"]
        return cls(
            chunks=manifest.chunks,
            embeddings=embeddings,
            provider=provider,
            lexical_weight=lexical_weight,
            vector_weight=vector_weight,
        )
