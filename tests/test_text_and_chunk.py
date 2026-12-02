from dispute_rag.chunk import _pack, chunk_document, split_sections
from dispute_rag.sources import Document
from dispute_rag.text import analyze, html_to_markdown, parse_front_matter, sha256, split_sentences, tokenize


def doc(body: str) -> Document:
    return Document("d1", "Doc one", "visa", "src", "", body, True)


def test_tokenize_keeps_reason_codes_and_api_fields():
    assert tokenize("Visa 13.1 and 12.6.1, field evidence_details.due_by, MC 4837") == [
        "visa", "13.1", "12.6.1", "field", "evidence_details.due_by", "mc", "4837"
    ]  # fmt: skip


def test_stemming_matches_word_forms():
    assert analyze("cancel")[0] == analyze("canceled")[0] == analyze("cancellation")[0]


def test_front_matter_and_crlf_hash():
    meta, body = parse_front_matter("---\r\ndoc_id: x\r\nnetwork: visa\r\n---\r\n# Title\r\n")
    assert meta == {"doc_id": "x", "network": "visa"}
    assert body.startswith("# Title")
    assert sha256("a\r\nb") == sha256("a\nb")


def test_html_headings_become_markdown():
    md = html_to_markdown("<html><nav>menu</nav><h1>Disputes</h1><p>Intro.</p><h2>Fraud</h2><p>Text.</p></html>")
    assert "menu" not in md
    assert "# Disputes" in md and "## Fraud" in md


def test_split_sentences_does_not_break_reason_codes():
    assert split_sentences("Use code 13.1 here. Then submit.") == ["Use code 13.1 here.", "Then submit."]


def test_sections_fold_level3_into_level2():
    body = "# Title\nIntro text.\n## Fraud\nA.\n### Detail\nB.\n## Duplicate\nC.\n"
    sections = split_sections(doc(body))
    assert [s.section_id for s in sections] == ["d1#title", "d1#fraud", "d1#fraud", "d1#duplicate"]
    assert sections[2].headings == ["Title", "Fraud", "Detail"]


def test_chunks_carry_header_and_stable_ids():
    body = "# Title\n## Fraud\nThe cardholder says it was not them.\n"
    first = chunk_document(doc(body), 120, 25)
    second = chunk_document(doc(body), 120, 25)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].embed_text.startswith("Doc one > Title > Fraud\n")
    assert first[0].section_id == "d1#fraud"


def test_repeated_subsections_get_unique_chunk_ids():
    # Real docs repeat the same sub-heading and text under one level-2 heading (Stripe's
    # categories page does this); each copy must still get its own chunk id.
    body = "## Defense\n### How to overturn it\nSend proof.\n### How to overturn it\nSend proof.\n"
    chunks = chunk_document(doc(body), 120, 25)
    assert len(chunks) == 2
    assert len({c.chunk_id for c in chunks}) == 2


def test_pack_respects_limit_and_overlaps():
    sentences = [f"Sentence number {i} has six words." for i in range(20)]  # 6 words each
    chunks = _pack(sentences, max_words=30, overlap_words=12)
    assert all(sum(len(s.split()) for s in c) <= 30 for c in chunks)
    assert chunks[1][:2] == chunks[0][-2:]  # the last two sentences (12 words) are repeated


def test_pack_splits_a_sentence_longer_than_the_limit():
    chunks = _pack([" ".join(["word"] * 50)], max_words=20, overlap_words=0)
    assert [sum(len(s.split()) for s in c) for c in chunks] == [20, 20, 10]
