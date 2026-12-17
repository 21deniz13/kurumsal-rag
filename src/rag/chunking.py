"""Markdown dokümanlarını başlık yapısına göre parçalara (chunk) ayırır.

Neden başlık bazlı? Wiki sayfaları zaten konulara bölünmüş durumda. Bir bölümü
ortasından kesmek yerine başlık sınırlarına göre bölmek, her parçanın kendi
içinde anlamlı kalmasını sağlar. Çok uzun bölümler ise kelime sayısına göre,
aralarında biraz örtüşme (overlap) bırakılarak tekrar bölünür.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
SHORTCODE_RE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)  # Hugo kısa kodları: {{< ... >}}
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


def clean_markdown(markdown: str) -> tuple[str, str | None]:
    """Hugo/Jekyll gibi sitelerin eklediği gürültüyü temizler.

    Dönüş: (temiz metin, front matter'daki başlık varsa o başlık)
    """
    title = None
    m = FRONT_MATTER_RE.match(markdown)
    if m:
        t = re.search(r"^title:\s*[\"']?(.*?)[\"']?\s*$", m.group(1), re.M)
        title = t.group(1).strip() if t else None
        markdown = markdown[m.end():]
    markdown = SHORTCODE_RE.sub("", COMMENT_RE.sub("", markdown))
    return markdown, title


@dataclass
class Chunk:
    id: str
    text: str
    source: str  # dosya adı, ör. "izin-politikasi.md"
    title: str  # sayfa başlığı (H1)
    section: str  # başlık yolu, ör. "İzin Politikası > Yıllık İzin"
    metadata: dict = field(default_factory=dict)

    def to_metadata(self) -> dict:
        return {"source": self.source, "title": self.title, "section": self.section, **self.metadata}


def _split_sections(markdown: str) -> list[tuple[list[str], str]]:
    """Metni (başlık yolu, gövde) çiftlerine ayırır."""
    sections: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(([h for _, h in path], body))
        buf.clear()

    in_code = False
    for line in markdown.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING_RE.match(line)
        if m:
            flush()
            level, heading = len(m.group(1)), m.group(2).strip()
            path = [(lvl, h) for lvl, h in path if lvl < level]
            path.append((level, heading))
        else:
            buf.append(line)
    flush()
    return sections


def _split_long(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max(1, max_words - overlap)
    parts = []
    for start in range(0, len(words), step):
        parts.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return parts


def chunk_markdown(markdown: str, source: str, max_words: int = 200, overlap: int = 40) -> list[Chunk]:
    markdown, fm_title = clean_markdown(markdown)
    sections = _split_sections(markdown)
    title = fm_title or next((p[0] for p, _ in sections if p), Path(source).stem)
    chunks: list[Chunk] = []
    for path, body in sections:
        if fm_title and (not path or path[0] != fm_title):
            # Başlık H1 olarak değil front matter'da yazılmışsa yola biz ekliyoruz
            path = [fm_title, *path]
        section = " > ".join(path) if path else title
        for i, piece in enumerate(_split_long(body, max_words, overlap)):
            # Başlık yolu metne de eklenir: "Ödeme Zamanı" gibi kısa bölümler
            # tek başına bağlamsız kalmasın, embedding konuyu da görsün.
            text = f"{section}\n\n{piece}"
            cid = hashlib.sha1(f"{source}|{section}|{i}".encode()).hexdigest()[:16]
            chunks.append(Chunk(id=cid, text=text, source=source, title=title, section=section))
    return chunks


def load_directory(directory: str | Path, **kwargs) -> list[Chunk]:
    directory = Path(directory)
    chunks: list[Chunk] = []
    for path in sorted(directory.rglob("*.md")):
        rel = path.relative_to(directory).as_posix()
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), rel, **kwargs))
    return chunks
