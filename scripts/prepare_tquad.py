"""TQuAD veri setini RAG asistanının okuyabileceği biçime çevirir.

TQuAD: Teknofest 2018 kapsamında Türk-İslam bilim tarihi üzerine hazırlanmış,
insanların yazdığı Türkçe soru-cevap veri seti.
Kaynak: https://github.com/TQuad/turkish-nlp-qa-dataset

Her makale bir Markdown dosyasına, her paragraf bir "## Paragraf N" bölümüne
dönüşür. Her soru da cevabının geçtiği paragrafla eşleştirilip
eval/tquad.jsonl dosyasına yazılır.

Kullanım:
    python scripts/prepare_tquad.py              # internetten indirir
    python scripts/prepare_tquad.py --n 500      # değerlendirme için 500 soru seç
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/TQuad/turkish-nlp-qa-dataset/master/"
FILES = ["train-v0.1.json", "dev-v0.1.json"]


def slugify(text: str) -> str:
    text = text.lower().replace("ı", "i")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60] or "makale"


def load(source_dir: Path | None) -> list[dict]:
    articles = []
    for name in FILES:
        if source_dir:
            raw = (source_dir / name).read_text(encoding="utf-8")
        else:
            print(f"İndiriliyor: {name}")
            raw = urllib.request.urlopen(BASE + name, timeout=60).read().decode("utf-8")
        articles.extend(json.loads(raw)["data"])
    return articles


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, help="JSON dosyalarını zaten indirdiysen klasörü")
    p.add_argument("--out", type=Path, default=Path("data/tquad"))
    p.add_argument("--eval-out", type=Path, default=Path("eval/tquad.jsonl"))
    p.add_argument("--n", type=int, default=500, help="değerlendirme için seçilecek soru sayısı")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    articles = load(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.md"):
        old.unlink()

    # Aynı başlık hem eğitim hem geliştirme setinde olabilir: başlığa göre birleştir
    by_title: dict[str, list[dict]] = {}
    for a in articles:
        by_title.setdefault(a["title"].strip(), []).extend(a["paragraphs"])

    questions = []
    used_names: set[str] = set()
    for title, paragraphs in by_title.items():
        name = slugify(title)
        while name in used_names:
            name += "-2"
        used_names.add(name)
        filename = f"{name}.md"
        lines = [f"# {title}", ""]
        for i, para in enumerate(paragraphs, 1):
            # Bazı paragraflarda nokta sonrası boşluk eksik; parçalama ve arama için düzelt
            text = re.sub(r"\s+", " ", para["context"]).strip()
            text = re.sub(r"([.!?])(?=[A-ZÇĞİÖŞÜ])", r"\1 ", text)
            lines += [f"## Paragraf {i}", "", text, ""]
            for qa in para["qas"]:
                q = qa["question"].strip()
                if q:
                    questions.append({"question": q, "source": filename, "section": f"Paragraf {i}"})
        (args.out / filename).write_text("\n".join(lines), encoding="utf-8")

    rng = random.Random(args.seed)
    sample = rng.sample(questions, min(args.n, len(questions)))
    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    with args.eval_out.open("w", encoding="utf-8") as f:
        for q in sample:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    n_para = sum(len(p) for p in by_title.values())
    print(f"{len(by_title)} makale, {n_para} paragraf -> {args.out}/")
    print(f"{len(questions)} sorudan {len(sample)} tanesi seçildi -> {args.eval_out}")


if __name__ == "__main__":
    main()
