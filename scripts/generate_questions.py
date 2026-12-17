"""Hazır soru seti olmayan dokümanlar için LLM ile değerlendirme soruları üretir.

Rastgele seçilen her parça için Gemini'den, cevabı o parçada olan ve bir
çalışanın soracağı türden doğal bir soru yazması istenir. Parçadaki kelimeleri
aynen kopyalamaması da istenir; yoksa test kelime aramasına haksız avantaj sağlar.

Uyarı: LLM'in yazdığı sorular insan sorularından daha "temiz" olur. Bir kısmını
elle okuyup kontrol et; anlamsız ya da cevabı parçada olmayan soruları sil.

Kullanım:
    python scripts/generate_questions.py                    # data/gitlab, 150 soru, İngilizce
    python scripts/generate_questions.py --lang tr          # Türkçe soru, İngilizce doküman
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rag.chunking import load_directory  # noqa: E402
from rag.cli import _load_dotenv  # noqa: E402

PROMPT = """Below are {n} numbered passages from a company's internal handbook.
For EACH passage write ONE question that an employee might realistically ask and that
can be answered using only that passage.

Rules:
- Write the question in {language}.
- Phrase it the way a real person would ask, in their own words. Do NOT copy distinctive
  phrases from the passage; use synonyms or describe the situation instead.
- The question must be specific enough that this passage is clearly the best answer.
- If a passage has no answerable content (e.g. only links or a table of contents), return null for it.

Return JSON: a list of objects {{"id": <passage number>, "question": <string or null>}}.

{passages}"""

LANGS = {"en": "English", "tr": "Turkish"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/gitlab"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--lang", choices=LANGS, default="en")
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--min-words", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.out or Path("eval") / f"{args.data.name}{'' if args.lang == 'en' else '-' + args.lang}.jsonl"

    _load_dotenv()
    from google import genai
    from google.genai import types

    client = genai.Client()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    chunks = [c for c in load_directory(args.data) if len(c.text.split()) >= args.min_words]
    rng = random.Random(args.seed)
    picked = rng.sample(chunks, min(args.n, len(chunks)))
    print(f"{len(chunks)} uygun parçadan {len(picked)} tanesi seçildi, sorular üretiliyor ({model})...")

    results = []
    for start in range(0, len(picked), args.batch):
        batch = picked[start : start + args.batch]
        passages = "\n\n".join(f"[{i}]\n{c.text[:2500]}" for i, c in enumerate(batch, 1))
        prompt = PROMPT.format(n=len(batch), language=LANGS[args.lang], passages=passages)
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.7),
                )
                items = json.loads(resp.text)
                break
            except Exception as e:  # hız sınırı veya bozuk JSON: bekle, tekrar dene
                if attempt == 3:
                    print(f"  {start}. gruptan sonra durdu: {e}")
                    items = []
                    break
                time.sleep(2**attempt * 10)
        for it in items:
            idx, q = it.get("id"), it.get("question")
            if q and isinstance(idx, int) and 1 <= idx <= len(batch):
                c = batch[idx - 1]
                results.append({"question": q.strip(), "source": c.source, "section": c.section})
        print(f"  {min(start + args.batch, len(picked))}/{len(picked)} parça işlendi", flush=True)
        time.sleep(2)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(results)} soru -> {out}")
    print("Birkaç tanesini açıp elle kontrol etmeyi unutma.")


if __name__ == "__main__":
    main()
