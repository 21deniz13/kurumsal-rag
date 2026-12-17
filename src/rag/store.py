"""ChromaDB üzerinde vektör deposu ve anlamsal arama."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb

from .chunking import Chunk
from .embeddings import Embedder


@dataclass
class SearchResult:
    id: str
    text: str
    source: str
    section: str
    score: float  # 1 - kosinüs uzaklığı; büyük olan daha benzer


class VectorStore:
    def __init__(self, embedder: Embedder, path: str | Path | None = ".chroma", collection: str = "wiki"):
        self.embedder = embedder
        client = chromadb.PersistentClient(path=str(path)) if path else chromadb.EphemeralClient()
        # Farklı embedding modelleri farklı vektör uzayları üretir; karışmasınlar diye
        # koleksiyon adına modelin adını da ekliyoruz.
        safe = "".join(c if c.isalnum() else "_" for c in embedder.name)[:40]
        self.collection = client.get_or_create_collection(
            name=f"{collection}_{safe}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # vektörleri kendimiz veriyoruz
        )

    def index(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        existing = set(self.collection.get(ids=[c.id for c in chunks])["ids"])
        new = [c for c in chunks if c.id not in existing]
        if new:
            self.collection.add(
                ids=[c.id for c in new],
                documents=[c.text for c in new],
                metadatas=[c.to_metadata() for c in new],
                embeddings=self.embedder.embed_documents([c.text for c in new]),
            )
        # Diskten silinmiş dosyalara ait eski parçaları temizle
        keep = {c.id for c in chunks}
        stale = [i for i in self.collection.get()["ids"] if i not in keep]
        if stale:
            self.collection.delete(ids=stale)
        return len(new)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.collection.count() == 0:
            return []
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, self.collection.count()),
        )
        return [
            SearchResult(id=i, text=d, source=m["source"], section=m["section"], score=1 - dist)
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def count(self) -> int:
        return self.collection.count()
