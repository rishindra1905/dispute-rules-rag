"""Heading-aware chunking.

1. The markdown body is split into sections at headings. A section's id is the
   document id plus the slug of its nearest level-1 or level-2 heading, e.g.
   `visa-consumer-disputes#13-1-merchandise-or-services-not-received`. Level-3+
   headings stay inside their parent section but are kept in `heading_path`.
2. Inside a section, whole sentences are packed into chunks of at most
   `max_words`; each new chunk repeats the last sentences of the previous one
   (up to `overlap_words`) so a fact split across a boundary is still findable.
3. Each chunk is embedded with a short header (document title > heading path),
   because a sentence like "Evidence: proof of delivery" means little without
   knowing it sits under "Visa 13.1".

Eval labels point at section ids, not chunk ids, so changing the chunk size never
invalidates the labeled question set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sources import Document
from .text import sha256, slugify, split_sentences

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section_id: str
    heading_path: str
    ordinal: int
    text: str
    embed_text: str
    content_hash: str
    n_words: int


@dataclass
class _Section:
    section_id: str
    headings: list[str]
    lines: list[str]


def split_sections(doc: Document) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(f"{doc.doc_id}#intro", [], [])
    for line in doc.body.splitlines():
        match = _HEADING.match(line)
        if not match:
            current.lines.append(line)
            continue
        level, title = len(match.group(1)), match.group(2).strip()
        stack = [(lvl, t) for lvl, t in stack if lvl < level] + [(level, title)]
        anchor = [t for lvl, t in stack if lvl <= 2]
        section_id = f"{doc.doc_id}#{slugify(anchor[-1])}" if anchor and level <= 2 else current.section_id
        sections.append(current)
        current = _Section(section_id, [t for _, t in stack], [])
    sections.append(current)
    return [s for s in sections if "".join(s.lines).strip()]


def _pack(sentences: list[str], max_words: int, overlap_words: int) -> list[list[str]]:
    # A sentence longer than the limit is cut into word windows so no chunk is unbounded.
    pieces: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) <= max_words:
            pieces.append(sentence)
        else:
            pieces.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words))

    chunks: list[list[str]] = []
    current: list[str] = []
    count = 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > max_words:
            chunks.append(current)
            overlap: list[str] = []
            kept = 0
            for prev in reversed(current):
                kept += len(prev.split())
                if kept > overlap_words:
                    break
                overlap.insert(0, prev)
            current, count = overlap, sum(len(p.split()) for p in overlap)
        current.append(piece)
        count += n
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: Document, max_words: int, overlap_words: int) -> list[Chunk]:
    chunks = []
    # `position` keeps ids unique when a document repeats a sub-heading and its text
    # under one section id (level-3 parts share their parent's id and restart ordinals).
    for position, section in enumerate(split_sections(doc)):
        heading_path = " > ".join(section.headings)
        header = f"{doc.title} > {heading_path}" if heading_path else doc.title
        for ordinal, sentences in enumerate(_pack(split_sentences("\n".join(section.lines)), max_words, overlap_words)):
            text = " ".join(sentences)
            embed_text = f"{header}\n{text}"
            content_hash = sha256(embed_text)
            chunks.append(
                Chunk(
                    chunk_id=sha256(f"{section.section_id}|{position}|{ordinal}|{content_hash}")[:16],
                    doc_id=doc.doc_id,
                    section_id=section.section_id,
                    heading_path=heading_path,
                    ordinal=ordinal,
                    text=text,
                    embed_text=embed_text,
                    content_hash=content_hash,
                    n_words=len(text.split()),
                )
            )
    return chunks


def chunker_id(max_words: int, overlap_words: int) -> str:
    return f"sections-v1-{max_words}w-{overlap_words}o"
