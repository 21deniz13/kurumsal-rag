"""Arama katmanını ölçer: doğru doküman bölümü ilk k sonuç içinde geliyor mu?

- hit@k: doğru bölümün ilk k sonuç içinde bulunduğu soruların oranı
- MRR (Mean Reciprocal Rank): doğru sonuç 1. sıradaysa 1, 2. sıradaysa 1/2 ...
  puan alır; ortalaması alınır. Doğru sonucun ne kadar üstte geldiğini ölçer.

Üç yöntem karşılaştırılır: anlamsal arama, BM25 (anahtar kelime) ve ikisini
birleştiren hibrit arama.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk
from .hybrid import BM25Search, rrf
from .store import SearchResult, VectorStore


@dataclass
class EvalItem:
    question: str
    source: str
    section: str


def load_eval(path: str | Path, limit: int | None = None, seed: int = 42) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(EvalItem(d["question"], d["source"], d["section"]))
    if limit and limit < len(items):
        items = random.Random(seed).sample(items, limit)
    return items


def score(rankings: list[list[SearchResult]], items: list[EvalItem], k: int) -> dict:
    hits1 = hitsk = 0
    rr = 0.0
    misses = []
    for it, results in zip(items, rankings):
        rank = next(
            (i for i, r in enumerate(results[:k], 1) if r.source == it.source and r.section.endswith(it.section)),
            None,
        )
        if rank:
            hitsk += 1
            hits1 += rank == 1
            rr += 1 / rank
        else:
            misses.append(it.question)
    n = len(items)
    return {"n": n, "hit@1": hits1 / n, f"hit@{k}": hitsk / n, "mrr": rr / n, "misses": misses}


def run_all(store: VectorStore, chunks: list[Chunk], items: list[EvalItem], k: int, depth: int = 20) -> dict[str, dict]:
    questions = [it.question for it in items]
    vectors = store.embedder.embed_queries(questions)  # tüm sorular toplu halde embed edilir
    dense = store.search_vectors(vectors, depth)
    bm25 = BM25Search(chunks)
    keyword = [bm25.search(q, depth) for q in questions]
    hybrid = [rrf([d, kw], k) for d, kw in zip(dense, keyword)]
    return {
        f"Anlamsal arama ({store.embedder.name})": score(dense, items, k),
        "BM25 (anahtar kelime)": score(keyword, items, k),
        "Hibrit (anlamsal + BM25, RRF)": score(hybrid, items, k),
    }
