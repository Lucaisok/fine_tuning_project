"""Chunk policy Markdown, embed it, store it in Qdrant, and search with a threshold."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

COLLECTION = "northstar_policies"


@dataclass(frozen=True)
class Chunk:
    doc_id: str  # filename stem, e.g. "refunds"; the ID answers must cite
    title: str  # the document's "# " heading
    position: int  # 0-based paragraph index within the document
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity


def chunk_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    """One chunk per paragraph; the policies are short, self-contained paragraphs."""
    title = doc_id
    chunks: list[Chunk] = []
    for block in re.split(r"\n\s*\n", markdown.strip()):
        block = block.strip()
        if not block:
            continue
        if block.startswith("# "):
            title = block[2:].strip()
            continue
        text = " ".join(line.strip() for line in block.splitlines())
        chunks.append(Chunk(doc_id=doc_id, title=title, position=len(chunks), text=text))
    return chunks


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.stem, path.read_text(encoding="utf-8")))
    return chunks


class Embedder(Protocol):
    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, revision=revision)
        self.dimension = int(self._model.get_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


class HashEmbedder:
    """Deterministic bag-of-words hashing; for tests only, no model download."""

    def __init__(self, dimension: int = 1024) -> None:
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                col = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                out[row, col % self.dimension] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class PolicyIndex:
    """Qdrant-backed vector index (in-memory by default) with source metadata payloads."""

    def __init__(self, embedder: Embedder, storage_path: str | None = None) -> None:
        self.embedder = embedder
        self.client = QdrantClient(path=storage_path) if storage_path else QdrantClient(":memory:")

    def build(self, chunks: list[Chunk]) -> None:
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION, vectors_config=VectorParams(size=self.embedder.dimension, distance=Distance.COSINE)
        )
        vectors = self.embedder.encode([c.text for c in chunks])
        self.client.upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=i,
                    vector=vec.tolist(),
                    payload={"doc_id": c.doc_id, "title": c.title, "position": c.position, "text": c.text},
                )
                for i, (c, vec) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )

    def search(self, query: str, top_k: int) -> list[Hit]:
        vector = self.embedder.encode([query])[0].tolist()
        points = self.client.query_points(COLLECTION, query=vector, limit=top_k, with_payload=True).points
        return [
            Hit(
                chunk=Chunk(
                    doc_id=p.payload["doc_id"],
                    title=p.payload["title"],
                    position=p.payload["position"],
                    text=p.payload["text"],
                ),
                score=float(p.score),
            )
            for p in points
        ]


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[Hit]  # top-k, best first
    min_score: float

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else float("-inf")

    @property
    def supported(self) -> bool:
        """Abstain when even the best match is below the evidence threshold."""
        return self.top_score >= self.min_score

    @property
    def evidence(self) -> list[Hit]:
        """Hits that clear the threshold; only these may be shown to the model and cited."""
        return [h for h in self.hits if h.score >= self.min_score]

    @property
    def evidence_ids(self) -> set[str]:
        return {h.chunk.doc_id for h in self.evidence}


class Retriever:
    def __init__(self, index: PolicyIndex, top_k: int, min_score: float) -> None:
        self.index, self.top_k, self.min_score = index, top_k, min_score

    def retrieve(self, question: str) -> RetrievalResult:
        return RetrievalResult(self.index.search(question, self.top_k), self.min_score)


def build_retriever(kb_dir: Path, embedder: Embedder, top_k: int, min_score: float) -> Retriever:
    index = PolicyIndex(embedder)
    index.build(load_chunks(kb_dir))
    return Retriever(index, top_k, min_score)
