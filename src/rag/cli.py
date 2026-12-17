"""Komut satırı arayüzü.

    python -m rag.cli index            # wiki'yi parçala, embed et, ChromaDB'ye yaz
    python -m rag.cli ask "soru"       # tek soru sor
    python -m rag.cli chat             # sohbet modu
    python -m rag.cli eval             # arama kalitesini ölç (BM25 ile karşılaştırmalı)
"""

from __future__ import annotations

import argparse
import os
import sys

from .chunking import load_directory
from .embeddings import get_embedder
from .evaluate import BM25Search, evaluate, load_eval
from .generator import answer, get_llm
from .store import VectorStore


def _load_dotenv(path: str = ".env") -> None:
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"'))


def _store(args) -> VectorStore:
    return VectorStore(get_embedder(args.embedder), path=args.db)


def cmd_index(args) -> None:
    chunks = load_directory(args.data)
    added = _store(args).index(chunks)
    print(f"{len(chunks)} parça bulundu, {added} yeni parça indekslendi.")


def _ask(store: VectorStore, llm, question: str, k: int, min_score: float) -> None:
    res = answer(question, store.search(question, k), llm, min_score=min_score)
    print(f"\n{res.text}\n")
    for i, s in enumerate(res.sources, 1):
        print(f"  [{i}] {s.source} — {s.section} (benzerlik {s.score:.2f})")
    print()


def cmd_ask(args) -> None:
    _ask(_store(args), get_llm(args.llm), args.question, args.k, args.min_score)


def cmd_chat(args) -> None:
    store, llm = _store(args), get_llm(args.llm)
    print("Wiki asistanı. Çıkmak için boş satır gir.")
    while q := input("> ").strip():
        _ask(store, llm, q, args.k, args.min_score)


def cmd_eval(args) -> None:
    chunks = load_directory(args.data)
    items = load_eval(args.eval_file)
    store = _store(args)
    store.index(chunks)
    bm25 = BM25Search(chunks)
    runs = {
        f"Anlamsal arama ({store.embedder.name})": lambda q, k: [(r.source, r.section) for r in store.search(q, k)],
        "BM25 (anahtar kelime)": bm25.search,
    }
    print(f"{len(items)} soru, {len(chunks)} parça\n")
    print(f"{'Yöntem':<55} {'hit@1':>6} {'hit@' + str(args.k):>6} {'MRR':>6}")
    for name, fn in runs.items():
        r = evaluate(fn, items, args.k)
        print(f"{name:<55} {r['hit@1']:>6.2f} {r[f'hit@{args.k}']:>6.2f} {r['mrr']:>6.2f}")
        if args.verbose and r["misses"]:
            print("   bulunamayanlar:", *r["misses"], sep="\n    - ")


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="rag", description="Kurumsal wiki için RAG asistanı")
    p.add_argument("--data", default="data/wiki", help="Markdown dokümanlarının klasörü")
    p.add_argument("--db", default=".chroma", help="ChromaDB klasörü")
    p.add_argument("--embedder", default=None, help="gemini | local | hash")
    p.add_argument("--llm", default=None, help="gemini | claude")
    p.add_argument("-k", type=int, default=4, help="getirilecek parça sayısı")
    p.add_argument("--min-score", type=float, default=float(os.getenv("RAG_MIN_SCORE", "0.3")))
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index").set_defaults(fn=cmd_index)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.set_defaults(fn=cmd_ask)
    sub.add_parser("chat").set_defaults(fn=cmd_chat)
    e = sub.add_parser("eval")
    e.add_argument("--eval-file", default="eval/questions.jsonl")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(fn=cmd_eval)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
