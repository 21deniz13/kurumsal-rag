"""BM25 (anahtar kelime) araması ve hibrit arama.

Anlamsal arama eş anlamlıları yakalar ("laptop" ~ "dizüstü bilgisayar") ama
özel isimlerde, kodlarda, nadir kelimelerde zayıf kalabilir. BM25 tam tersi.
Hibrit arama ikisinin sıralamasını Reciprocal Rank Fusion (RRF) ile birleştirir:
her sonuç, her listedeki sırasına göre 1 / (60 + sıra) puan alır, puanlar toplanır.
Puanların kendisine değil sıralamaya baktığı için iki yöntemin farklı ölçekteki
skorlarını ayarlamaya gerek kalmaz.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .store import SearchResult, VectorStore

RRF_K = 60
KEYWORD_ONLY = -1.0  # skor yerine konan işaret değeri


def tokenize(text: str) -> list[str]:
    # Türkçe ekleri kabaca yakalamak için kelimenin ilk 5 harfi (basit kök)
    return [t[:5] for t in re.findall(r"\w+", text.lower())]


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[SearchResult]:
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [
            SearchResult(self.chunks[i].id, self.chunks[i].text, self.chunks[i].source, self.chunks[i].section, float(scores[i]))
            for i in top
        ]


def rrf(rankings: list[list[SearchResult]], k: int) -> list[SearchResult]:
    scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}
    for ranking in rankings:
        for rank, r in enumerate(ranking, 1):
            scores[r.id] = scores.get(r.id, 0.0) + 1 / (RRF_K + rank)
            if ranking is rankings[0]:
                best[r.id] = r  # benzerlik puanı anlamsal aramadan gelsin
            elif r.id not in best:
                # Sadece kelime aramasının bulduğu parça: anlamsal benzerliği bilinmiyor
                best[r.id] = SearchResult(r.id, r.text, r.source, r.section, KEYWORD_ONLY)
    order = sorted(scores, key=lambda i: -scores[i])[:k]
    return [best[i] for i in order]


class HybridSearch:
    def __init__(self, store: VectorStore, chunks: list[Chunk], depth: int = 20):
        self.store, self.bm25, self.depth = store, BM25Search(chunks), depth

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        return self.search_with_vector(query, self.store.embedder.embed_query(query), k)

    def search_with_vector(self, query: str, vector: list[float], k: int) -> list[SearchResult]:
        dense = self.store.search_vectors([vector], self.depth)[0]
        return rrf([dense, self.bm25.search(query, self.depth)], k)
