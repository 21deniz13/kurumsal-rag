from pathlib import Path

from rag.chunking import chunk_markdown, load_directory
from rag.embeddings import HashEmbedder
from rag.generator import NO_CONTEXT_ANSWER, LLM, answer, build_prompt
from rag.store import VectorStore

WIKI = Path(__file__).parent.parent / "data" / "wiki"

MD = """# Sayfa

Giriş metni.

## Bölüm A

A içeriği.

### Alt Bölüm

Alt içerik.

## Bölüm B

```
# bu bir kod yorumu, başlık değil
```
"""


def test_chunks_follow_heading_path():
    chunks = chunk_markdown(MD, "x.md")
    sections = [c.section for c in chunks]
    assert sections == ["Sayfa", "Sayfa > Bölüm A", "Sayfa > Bölüm A > Alt Bölüm", "Sayfa > Bölüm B"]
    assert all(c.title == "Sayfa" for c in chunks)
    assert "bu bir kod yorumu" in chunks[-1].text


def test_long_section_split_with_overlap():
    body = " ".join(f"k{i}" for i in range(500))
    chunks = chunk_markdown(f"# T\n\n{body}", "t.md", max_words=200, overlap=40)
    assert len(chunks) == 3
    assert "k160" in chunks[0].text and "k160" in chunks[1].text  # örtüşme


def test_chunk_ids_are_stable_and_unique():
    a, b = load_directory(WIKI), load_directory(WIKI)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)


def test_index_is_idempotent_and_searchable():
    store = VectorStore(HashEmbedder(), path=None, collection="t1")
    chunks = load_directory(WIKI)
    assert store.index(chunks) == len(chunks)
    assert store.index(chunks) == 0  # ikinci kez eklenmez
    top = store.search("parolalar kaç karakter olmalı", k=1)[0]
    assert top.source == "guvenlik-politikasi.md"


def test_removed_documents_are_deleted_from_index():
    store = VectorStore(HashEmbedder(), path=None, collection="t2")
    chunks = load_directory(WIKI)
    store.index(chunks)
    remaining = [c for c in chunks if c.source != "kod-inceleme.md"]
    store.index(remaining)
    assert store.count() == len(remaining)


class EchoLLM(LLM):
    def __init__(self):
        self.calls = 0

    def complete(self, system, prompt):
        self.calls += 1
        return "yanıt [1]"


def test_low_score_results_do_not_reach_llm():
    store = VectorStore(HashEmbedder(), path=None, collection="t3")
    store.index(load_directory(WIKI))
    llm = EchoLLM()
    res = answer("xyzzy qwerty", store.search("xyzzy qwerty"), llm, min_score=0.3)
    assert res.text == NO_CONTEXT_ANSWER and llm.calls == 0


def test_prompt_numbers_sources():
    store = VectorStore(HashEmbedder(), path=None, collection="t4")
    store.index(load_directory(WIKI))
    results = store.search("VPN", k=2)
    prompt = build_prompt("VPN nasıl kurulur?", results)
    assert "[1] (" in prompt and "[2] (" in prompt and prompt.endswith("SORU: VPN nasıl kurulur?")
