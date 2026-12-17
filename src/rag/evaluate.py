"""Arama katmanını ölçer: doğru wiki bölümü ilk k sonuç içinde geliyor mu?

- hit@k: doğru bölümün ilk k sonuç içinde bulunduğu soruların oranı
- MRR (Mean Reciprocal Rank): doğru sonuç 1. sıradaysa 1, 2. sıradaysa 1/2 ...
  puan alır; ortalaması alınır. Doğru sonucun ne kadar üstte geldiğini ölçer.

Karşılaştırma için klasik anahtar kelime araması BM25 de ölçülür. Anlamsal
aramanın gerçekten fark yaratıp yaratmadığını böyle görürüz.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rank_bm25 import BM25Okapi

from .chunking import Chunk


@dataclass
class EvalItem:
    question: str
    source: str
    section: str


def load_eval(path: str | Path) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(EvalItem(d["question"], d["source"], d["section"]))
    return items


def _tok(text: str) -> list[str]:
    # Türkçe ekleri kabaca yakalamak için kelimenin ilk 5 harfi (basit kök)
    return [t[:5] for t in re.findall(r"\w+", text.lower())]


class BM25Search:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_tok(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[tuple[str, str]]:
        scores = self.bm25.get_scores(_tok(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i].source, self.chunks[i].section) for i in top]


def evaluate(search: Callable[[str, int], list[tuple[str, str]]], items: list[EvalItem], k: int = 4) -> dict:
    hits1 = hitsk = 0
    rr = 0.0
    misses = []
    for it in items:
        results = search(it.question, k)
        rank = next(
            (i for i, (src, sec) in enumerate(results, 1) if src == it.source and sec.endswith(it.section)),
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
