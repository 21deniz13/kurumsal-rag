"""Getirilen parçaları LLM'e bağlam olarak verip kaynaklı yanıt üretir."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .store import SearchResult

SYSTEM_PROMPT = """Sen bir şirketin iç wiki asistanısın. Yalnızca sana verilen KAYNAKLAR'daki bilgilere dayanarak Türkçe yanıt ver.
Kurallar:
- Her bilginin sonuna kaynağını köşeli parantezle yaz, ör. [1] veya [2].
- Kaynaklarda yanıt yoksa tahmin etme; "Bu bilgi wiki'de bulunamadı." de.
- Kısa ve net ol."""

NO_CONTEXT_ANSWER = "Bu bilgi wiki'de bulunamadı."


def build_prompt(question: str, results: list[SearchResult]) -> str:
    blocks = [f"[{i}] ({r.source} — {r.section})\n{r.text}" for i, r in enumerate(results, 1)]
    return "KAYNAKLAR:\n\n" + "\n\n".join(blocks) + f"\n\nSORU: {question}"


@dataclass
class Answer:
    text: str
    sources: list[SearchResult]


class LLM:
    def complete(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class GeminiLLM(LLM):
    def __init__(self, model: str | None = None):
        from google import genai

        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.client = genai.Client()

    def complete(self, system: str, prompt: str) -> str:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.1),
        )
        return resp.text.strip()


class ClaudeLLM(LLM):
    def __init__(self, model: str | None = None):
        import anthropic

        self.model = model or os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY ortam değişkenini okur

    def complete(self, system: str, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=800,
            temperature=0.1,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


def get_llm(kind: str | None = None) -> LLM:
    kind = kind or os.getenv("RAG_LLM", "gemini")
    if kind == "gemini":
        return GeminiLLM()
    if kind == "claude":
        return ClaudeLLM()
    raise ValueError(f"Bilinmeyen LLM: {kind} (gemini | claude)")


def answer(question: str, results: list[SearchResult], llm: LLM, min_score: float = 0.3) -> Answer:
    # Benzerliği çok düşük parçalar alakasızdır; LLM'e vermek uydurmaya (halüsinasyon) yol açar.
    if not any(r.score >= min_score for r in results):
        return Answer(NO_CONTEXT_ANSWER, [])
    # Hibrit aramada yalnızca kelime eşleşmesiyle gelen parçaların skoru -1'dir; onları da tut
    relevant = [r for r in results if r.score >= min_score or r.score < 0]
    return Answer(llm.complete(SYSTEM_PROMPT, build_prompt(question, relevant)), relevant)
