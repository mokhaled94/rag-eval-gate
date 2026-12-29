"""The search pipeline under test. Every setting that can change quality is in Config."""

import re
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

DEPTH = 100  # results taken from each method before fusion


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["bm25", "dense", "hybrid"]
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    query_prefix: str = ""
    chunk_words: int = Field(default=0, ge=0, description="0 embeds each document whole")
    rerank_model: str | None = None
    rerank_top: int = 20


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk(text: str, words: int) -> list[str]:
    """Windows of `words` words that overlap by a fifth."""
    parts = text.split()
    if not words or len(parts) <= words:
        return [text]
    step = max(1, words * 4 // 5)
    return [" ".join(parts[i : i + words]) for i in range(0, len(parts) - words // 5, step)]


def fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion: BM25 scores and cosines share no scale, but ranks do."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


@cache
def _embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@cache
def _reranker(name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def _bm25(docs: dict[str, str], queries: list[str]) -> list[list[str]]:
    ids = list(docs)
    index = BM25Okapi([tokenize(t) for t in docs.values()])
    out = []
    for q in queries:
        scores = index.get_scores(tokenize(q))
        out.append([ids[i] for i in np.argsort(-scores, kind="stable")[:DEPTH]])
    return out


@cache
def _document_vectors(texts: tuple[str, ...], model: str) -> np.ndarray:
    return _embedder(model).encode(list(texts), normalize_embeddings=True, batch_size=64)


def _dense(docs: dict[str, str], queries: list[str], c: Config) -> list[list[str]]:
    owners, chunks = [], []
    for doc, text in docs.items():
        for part in chunk(text, c.chunk_words):
            owners.append(doc)
            chunks.append(part)
    matrix = _document_vectors(tuple(chunks), c.embedding_model)
    prefixed = [c.query_prefix + q for q in queries]
    scores = _embedder(c.embedding_model).encode(prefixed, normalize_embeddings=True) @ matrix.T
    out = []
    for row in scores:
        # Several chunks can come from one document. Its best chunk decides its rank.
        ranked = dict.fromkeys(owners[i] for i in np.argsort(-row, kind="stable")[: DEPTH * 5])
        out.append(list(ranked)[:DEPTH])
    return out


def search(docs: dict[str, str], queries: list[str], c: Config) -> list[list[str]]:
    """Ranked document ids for each query."""
    lists = []
    if c.mode in ("bm25", "hybrid"):
        lists.append(_bm25(docs, queries))
    if c.mode in ("dense", "hybrid"):
        lists.append(_dense(docs, queries, c))
    ranked = [fuse(list(group)) for group in zip(*lists, strict=True)]
    if c.rerank_model:
        model = _reranker(c.rerank_model)
        for i, q in enumerate(queries):
            top, rest = ranked[i][: c.rerank_top], ranked[i][c.rerank_top :]
            scores = model.predict([(q, docs[d]) for d in top])
            ranked[i] = [top[j] for j in np.argsort(-scores, kind="stable")] + rest
    return ranked
