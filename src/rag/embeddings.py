"""Metinleri vektöre (embedding) çeviren sağlayıcılar.

Embedding: bir metni, anlamını temsil eden sayı dizisine çevirmek. Anlamca
yakın metinlerin vektörleri de birbirine yakın olur; anlamsal arama buna dayanır.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]: ...


class GeminiEmbedder:
    """Google Gemini embedding API'si (ücretsiz katmanı var, Türkçeyi iyi destekler)."""

    def __init__(self, model: str | None = None, batch_size: int = 50):
        from google import genai

        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        self.name = f"gemini:{self.model}"
        self.batch_size = batch_size
        self.client = genai.Client()  # GEMINI_API_KEY ortam değişkenini okur

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            for attempt in range(4):
                try:
                    resp = self.client.models.embed_content(
                        model=self.model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    out.extend(e.values for e in resp.embeddings)
                    break
                except Exception:  # ücretsiz katmanda hız sınırına takılınca bekle
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt * 10)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        # Değerlendirmede yüzlerce soruyu tek tek değil, 50'şerli gruplar halinde gönderir
        return self._embed(texts, "RETRIEVAL_QUERY")


class LocalEmbedder:
    """Bilgisayarda çalışan çok dilli model; API anahtarı gerektirmez."""

    def __init__(self, model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer

        self.name = f"local:{model}"
        self.model = SentenceTransformer(model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)


class HashEmbedder:
    """Testler için: ağ veya model gerektirmeyen, kelime karmasına dayalı basit vektör.

    Anlam anlamaz, sadece ortak kelimeleri yakalar. Gerçek kullanım için değil.
    """

    name = "hash"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            for gram in {tok, tok[:5]}:
                h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def get_embedder(kind: str | None = None) -> Embedder:
    kind = kind or os.getenv("RAG_EMBEDDER", "gemini")
    if kind == "gemini":
        return GeminiEmbedder()
    if kind == "local":
        return LocalEmbedder()
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"Bilinmeyen embedder: {kind} (gemini | local | hash)")
