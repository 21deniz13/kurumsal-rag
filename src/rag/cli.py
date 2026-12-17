"""Komut satırı arayüzü.

    rag index                          # wiki'yi parçala, embed et, ChromaDB'ye yaz
    rag ask "soru"                     # tek soru sor
    rag --hybrid ask "soru"            # anlamsal + anahtar kelime (hibrit) arama ile sor
    rag chat                           # sohbet modu
    rag eval                           # arama kalitesini ölç (3 yöntem karşılaştırmalı)

Başka bir veri seti için:  rag --data data/tquad eval --eval-file eval/tquad.jsonl
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .chunking import load_directory
from .embeddings import get_embedder
from .evaluate import load_eval, run_all
from .generator import answer, get_llm
from .hybrid import KEYWORD_ONLY, HybridSearch
from .store import VectorStore


def _load_dotenv(path: str = ".env") -> None:
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip('"'))


def _store(args) -> VectorStore:
    # Koleksiyon adı veri klasöründen gelir: data/wiki -> "wiki", data/tquad -> "tquad"
    return VectorStore(get_embedder(args.embedder), path=args.db, collection=Path(args.data).name)


def _index(args, store: VectorStore):
    chunks = load_directory(args.data)
    if not chunks:
        sys.exit(f"'{args.data}' klasöründe .md dosyası bulunamadı.")
    added = store.index(chunks, progress=len(chunks) > 500)
    return chunks, added


def cmd_index(args) -> None:
    chunks, added = _index(args, _store(args))
    print(f"{len(chunks)} parça bulundu, {added} yeni parça indekslendi.")


def _searcher(args, store: VectorStore):
    return HybridSearch(store, load_directory(args.data)) if args.hybrid else store


def _ask(searcher, llm, question: str, k: int, min_score: float) -> None:
    res = answer(question, searcher.search(question, k), llm, min_score=min_score)
    print(f"\n{res.text}\n")
    for i, s in enumerate(res.sources, 1):
        how = "anahtar kelime eşleşmesi" if s.score == KEYWORD_ONLY else f"benzerlik {s.score:.2f}"
        print(f"  [{i}] {s.source} — {s.section} ({how})")
    print()


def cmd_ask(args) -> None:
    _ask(_searcher(args, _store(args)), get_llm(args.llm), args.question, args.k, args.min_score)


def cmd_chat(args) -> None:
    searcher, llm = _searcher(args, _store(args)), get_llm(args.llm)
    print("Wiki asistanı. Çıkmak için boş satır gir.")
    while q := input("> ").strip():
        _ask(searcher, llm, q, args.k, args.min_score)


def cmd_eval(args) -> None:
    store = _store(args)
    chunks, _ = _index(args, store)
    items = load_eval(args.eval_file, limit=args.limit)
    print(f"{len(items)} soru, {len(chunks)} parça\n")
    print(f"{'Yöntem':<55} {'hit@1':>6} {'hit@' + str(args.k):>6} {'MRR':>6}")
    for name, r in run_all(store, chunks, items, args.k).items():
        print(f"{name:<55} {r['hit@1']:>6.2f} {r[f'hit@{args.k}']:>6.2f} {r['mrr']:>6.2f}")
        if args.verbose and r["misses"]:
            shown = r["misses"][:15]
            print(f"   bulunamayanlar ({len(r['misses'])}):", *shown, sep="\n    - ")
            if len(r["misses"]) > len(shown):
                print(f"    ... ve {len(r['misses']) - len(shown)} soru daha")


def main(argv: list[str] | None = None) -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(prog="rag", description="Kurumsal wiki için RAG asistanı")
    p.add_argument("--data", default="data/wiki", help="Markdown dokümanlarının klasörü")
    p.add_argument("--db", default=".chroma", help="ChromaDB klasörü")
    p.add_argument("--embedder", default=None, help="gemini | local | hash")
    p.add_argument("--llm", default=None, help="gemini | claude")
    p.add_argument("--hybrid", action="store_true", help="anlamsal + anahtar kelime araması")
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
    e.add_argument("--limit", type=int, default=None, help="rastgele bu kadar soruyla ölç")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(fn=cmd_eval)
    args = p.parse_args(argv)
    try:
        args.fn(args)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
