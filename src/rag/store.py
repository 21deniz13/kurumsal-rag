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
        # Her veri seti ve her embedding modeli kendi koleksiyonunda durur. Böylece
        # wiki'den TQuAD'a geçince önceki indeks silinip baştan embed edilmez,
        # farklı modellerin vektörleri de birbirine karışmaz.
        name = f"{collection}_{embedder.name}"
        name = "".join(c if c.isalnum() else "_" for c in name)[:60]
        self.collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # vektörleri kendimiz veriyoruz
        )

    def index(self, chunks: list[Chunk], batch: int = 500, progress: bool = False) -> int:
        if not chunks:
            return 0
        existing = set(self.collection.get(include=[])["ids"])
        new = [c for c in chunks if c.id not in existing]
        # Büyük veri setinde bir hata olursa o ana kadar yapılan iş kaybolmasın diye
        # parça parça kaydediyoruz; tekrar çalıştırınca kaldığı yerden devam eder.
        for i in range(0, len(new), batch):
            part = new[i : i + batch]
            self.collection.add(
                ids=[c.id for c in part],
                documents=[c.text for c in part],
                metadatas=[c.to_metadata() for c in part],
                embeddings=self.embedder.embed_documents([c.text for c in part]),
            )
            if progress:
                print(f"  {min(i + batch, len(new))}/{len(new)} parça indekslendi", flush=True)
        # Diskten silinmiş dosyalara ait eski parçaları temizle
        keep = {c.id for c in chunks}
        stale = [i for i in existing if i not in keep]
        if stale:
            self.collection.delete(ids=stale)
        return len(new)

    def search_vectors(self, vectors: list[list[float]], k: int = 4) -> list[list[SearchResult]]:
        n = self.collection.count()
        if n == 0:
            return [[] for _ in vectors]
        res = self.collection.query(query_embeddings=vectors, n_results=min(k, n))
        return [
            [
                SearchResult(id=i, text=d, source=m["source"], section=m["section"], score=1 - dist)
                for i, d, m, dist in zip(ids, docs, metas, dists)
            ]
            for ids, docs, metas, dists in zip(res["ids"], res["documents"], res["metadatas"], res["distances"])
        ]

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        return self.search_vectors([self.embedder.embed_query(query)], k)[0]

    def count(self) -> int:
        return self.collection.count()
