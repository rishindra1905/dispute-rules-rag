from dispute_rag.sources import load_documents, read_sources


def test_sample_documents_are_marked_and_linked_to_public_sources(settings):
    docs = load_documents(settings)
    source_ids = {s["source_id"] for s in read_sources(settings.sources_csv)}
    assert len(docs) == 10
    assert all(d.is_sample for d in docs)
    for d in docs:
        assert d.source_id and set(d.source_id.split(",")) <= source_ids, d.doc_id
        assert "(sample summary)" in d.title


def test_sources_are_public_https_urls(settings):
    for source in read_sources(settings.sources_csv):
        assert source["url"].startswith("https://")
        assert source["format"] in {"pdf", "html", "markdown"}


def test_live_mode_reads_downloaded_files(settings):
    live = settings.__class__(**{**settings.__dict__, "source_mode": "live"})
    live.raw_dir.mkdir(parents=True)
    (live.raw_dir / "stripe-dispute-categories.md").write_text("# Categories\n## Fraudulent\nText.\n", encoding="utf-8")
    docs = load_documents(live)
    assert [d.doc_id for d in docs] == ["stripe-dispute-categories"]  # missing downloads are skipped
    assert not docs[0].is_sample
