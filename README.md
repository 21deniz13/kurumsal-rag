# Kurumsal Wiki RAG Asistanı

Şirket içi Markdown wiki dokümanları üzerinde doğal dilde soru-cevap yapan, **her yanıtında kaynak gösteren** bir RAG (Retrieval-Augmented Generation) asistanı.

> *A citation-grounded RAG assistant over internal Markdown wikis, built without LangChain: heading-aware chunking, Gemini embeddings, ChromaDB, Gemini/Claude generation, and a retrieval evaluation against a BM25 baseline.*

<!-- Kendi `rag ask` çıktınla değiştir -->
```
$ rag ask "Cuma akşamı canlıya kod çıkabilir miyim?"

Hayır. Cuma günleri production deploy yasaktır; acil düzeltmeler için CTO onayı gerekir [1].

  [1] deploy-sureci.md — Deploy Süreci > Production'a Çıkış (benzerlik 0.xx)
```

## Neden?

Şirket wiki'leri büyüdükçe "izin için ne kadar önce başvurmalıyım?" gibi basit soruların cevabını bulmak zorlaşır. Bu proje, LLM'in yanıtını yalnızca şirketin kendi dokümanlarına dayandırır. Yanıt dokümanlarda yoksa uydurmak yerine bunu söyler.

## Mimari

```mermaid
flowchart LR
    A[Markdown wiki] --> B[Başlık bazlı<br/>parçalama]
    B --> C[Embedding<br/>Gemini]
    C --> D[(ChromaDB)]
    Q[Soru] --> E[Soru embedding'i]
    E --> D
    D -->|en yakın k parça| F{Benzerlik<br/>eşiği}
    F -->|yeterli| G[LLM<br/>Gemini / Claude]
    F -->|yetersiz| H[Wiki'de bulunamadı]
    G --> I[Kaynaklı yanıt]
```

| Adım | Dosya | Ne yapıyor |
|---|---|---|
| Parçalama | `src/rag/chunking.py` | Markdown'ı başlık hiyerarşisine göre böler; uzun bölümleri örtüşmeli olarak tekrar böler; başlık yolunu parçaya ekler |
| Embedding | `src/rag/embeddings.py` | Gemini API, yerel çok dilli model veya test için ağ gerektirmeyen basit embedder |
| Vektör deposu | `src/rag/store.py` | ChromaDB (kosinüs benzerliği); tekrar indekslemede yalnızca yeni parçaları ekler, silinen dokümanları temizler |
| Üretim | `src/rag/generator.py` | Parçaları numaralı kaynak olarak LLM'e verir, `[1]` biçiminde atıf ister; eşik altı sonuçları LLM'e hiç göndermez |
| Değerlendirme | `src/rag/evaluate.py` | hit@k ve MRR ölçer, BM25 anahtar kelime aramasıyla karşılaştırır |

### Tasarım kararları

- **LangChain kullanılmadı.** Hat (pipeline) küçük ve her adımı açık; soyutlama katmanı yerine ne olduğu görülebilen ~400 satır kod.
- **Başlık bazlı parçalama.** Sabit karakter sayısıyla bölmek bir kuralı ortasından keser. Wiki zaten konulara ayrılmış olduğu için başlık sınırları kullanıldı. "Ödeme Zamanı" gibi kısa bölümler bağlamsız kalmasın diye başlık yolu (`Masraf İadesi > Ödeme Zamanı`) parça metnine eklenir.
- **Benzerlik eşiği.** Alakasız parçaları LLM'e vermek uydurma yanıtlara yol açar; eşiğin altında LLM çağrılmaz.
- **Koleksiyon adı embedding modeline bağlı.** Farklı modellerin vektörleri birbirine karışmaz.

## Kurulum

```bash
git clone https://github.com/21deniz13/kurumsal-rag.git
cd kurumsal-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env   # GEMINI_API_KEY değerini gir (https://aistudio.google.com/apikey)
```

## Kullanım

```bash
rag index                                   # wiki'yi indeksle
rag ask "Laptopumu kaybettim, ne yapmalıyım?"
rag chat                                    # sohbet modu
rag --llm claude ask "..."                  # Claude ile yanıt üret (ANTHROPIC_API_KEY gerekir)
rag eval -v                                 # arama kalitesini ölç
```

Kendi dokümanlarını kullanmak için: `rag --data /yol/wiki index`

## Değerlendirme

`eval/questions.jsonl` içinde, her biri doğru wiki bölümüyle eşleştirilmiş 28 soru var. Sorular dokümandaki kelimeleri kasıtlı olarak tekrar etmiyor (ör. dokümanda "yıllık izin" geçerken soru "kaç gün tatil hakkım var?"). Böylece aramanın kelime eşleşmesi değil **anlam** yakalaması ölçülüyor.

<!-- `rag eval` çıktısıyla doldur -->
| Yöntem | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Anlamsal arama (Gemini embedding) | – | – | – |
| BM25 (anahtar kelime) | – | – | – |

## Testler

```bash
pytest
```

Testler ağ veya API anahtarı gerektirmez.

## Veri hakkında

`data/wiki/` altındaki dokümanlar kurgusal bir şirket (Nova Yazılım) için yazılmış örnek verilerdir.

## Yol haritası

- [ ] Hibrit arama (BM25 + anlamsal, Reciprocal Rank Fusion)
- [ ] Yanıt kalitesinin LLM ile değerlendirilmesi (doğruluk, kaynağa sadakat)
- [ ] Basit web arayüzü (FastAPI + Streamlit)
- [ ] Confluence / Notion'dan doküman içe aktarma
