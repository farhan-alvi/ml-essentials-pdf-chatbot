"""Step 3: embeddings + FAISS, plus a BM25 keyword index, fused into one ranking.

Why hybrid? Dense embeddings find paraphrases ("slow to scale to big data" ~ "Scales to
big data = slow"), while BM25 is better at exact rare words such as "lasso", "0.45" or
"Table A.1.1". Reciprocal Rank Fusion (RRF) combines the two rankings without having to
calibrate their scores against each other.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.ingest.chunker import Chunk

log = logging.getLogger(__name__)

# bge models expect this instruction in front of queries (not in front of passages)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60
CANDIDATES = 30

STOPWORDS = set(
    "a an the and or of to in on for is are was were be been it its this that these those "
    "what which who whom how why when where does do did with by as at from into than then "
    "there their they them can could should would will shall may might i you we our your "
    "book according says say tell me please about".split()
)
LABEL_RE = re.compile(r"\b(table|figure|fig\.?|equation|eq\.?)\s*\(?([a-z0-9]+\.\d+(?:\.\d+)?)\)?", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Embedder:
    """Local sentence-transformers model (free, runs offline after first download)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("Loading embedding model %s ...", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _prefix(self) -> str:
        return BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        vec = self.model.encode([self._prefix() + text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, dtype="float32")


@dataclass
class Hit:
    chunk: Chunk
    score: float          # fused RRF score (used for ranking)
    vector_score: float   # cosine similarity between question and chunk (0..1)
    keyword_score: float  # BM25 score


class SearchIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder, meta: dict | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self.meta = meta or {}
        self.vectors = vectors
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine on unit vectors
        self.faiss.add(vectors)
        self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks])
        self.by_label = {c.label.lower(): c for c in chunks if c.label and c.kind in ("table", "figure")}

    # -- build / persist ----------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder, meta: dict | None = None) -> "SearchIndex":
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        return cls(chunks, vectors, embedder, meta)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss, str(directory / "faiss.index"))
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (directory / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> "SearchIndex":
        chunks = [Chunk(**d) for d in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        index = faiss.read_index(str(directory / "faiss.index"))
        vectors = index.reconstruct_n(0, index.ntotal)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        return cls(chunks, vectors, embedder, meta)

    # -- search ---------------------------------------------------------------------
    def search(self, query: str, k: int = 8) -> list[Hit]:
        n = len(self.chunks)
        qvec = self.embedder.embed_query(query)
        sims, ids = self.faiss.search(qvec, min(CANDIDATES, n))
        vector_rank = [int(i) for i in ids[0] if i >= 0]
        cosine = {int(i): float(s) for i, s in zip(ids[0], sims[0]) if i >= 0}

        bm25_scores = self.bm25.get_scores(tokenize(query))
        keyword_rank = [int(i) for i in np.argsort(-bm25_scores)[:CANDIDATES] if bm25_scores[i] > 0]

        fused: dict[int, float] = {}
        for ranking in (vector_rank, keyword_rank):
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        # A question that names "Table 3.5.1" or "Figure 7.1.1" always gets that item.
        for kind, number in LABEL_RE.findall(query):
            word = "table" if kind.lower().startswith("tab") else "figure" if kind.lower().startswith("fig") else ""
            chunk = self.by_label.get(f"{word} {number}".lower()) if word else None
            if chunk is not None:
                fused[self.chunks.index(chunk)] = 1.0

        order = sorted(fused, key=fused.get, reverse=True)[:k]
        hits = []
        for idx in order:
            cos = cosine.get(idx)
            if cos is None:
                cos = float(self.vectors[idx] @ qvec[0])
            hits.append(Hit(self.chunks[idx], fused[idx], cos, float(bm25_scores[idx])))
        return hits
