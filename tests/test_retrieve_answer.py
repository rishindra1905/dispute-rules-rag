import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from dispute_rag.answer import ABSTAIN_TEXT, ClaudeAnswerer, ExtractiveAnswerer
from dispute_rag.embed import HashingEmbedder, get_embedder
from dispute_rag.retrieve import Retriever, detect_network, expand_query


@pytest.fixture
def retriever(built, settings):
    return Retriever(built, HashingEmbedder(settings.hashing_dims), "hybrid", "auto")


def test_detect_network():
    assert detect_network("What wins a Visa 13.1 dispute?") == "visa"
    assert detect_network("American Express C08") == "amex"
    assert detect_network("Visa or Mastercard?") is None  # two networks named: no filter
    assert detect_network("How do I respond to a dispute?") is None


def test_expand_query_translates_jargon():
    query, translated = expand_query("Amex chargeback")
    assert "american express" in query and "dispute" in query
    assert "amex" in translated


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    a, b = e.embed(["proof of delivery"]), e.embed(["proof of delivery"])
    assert (a == b).all()
    assert abs(float((a[0] ** 2).sum()) - 1.0) < 1e-5


def test_onnx_embedder_captures_meaning(settings):
    e = get_embedder(replace(settings, embedder="onnx"))
    parcel, not_received, duplicate = e.embed(
        ["my parcel never arrived", "merchandise not received", "charged twice for one purchase"]
    )
    assert e.id == "onnx-all-MiniLM-L6-v2"
    assert parcel.dtype == "float32" and parcel.shape == (384,)
    assert abs(float(parcel @ parcel) - 1.0) < 1e-5
    # No words in common, so the hashing embedder cannot see this.
    assert parcel @ not_received > parcel @ duplicate


def test_unknown_embedder_is_rejected(settings):
    with pytest.raises(ValueError, match="EMBEDDER must be"):
        get_embedder(replace(settings, embedder="word2vec"))


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_each_mode_finds_the_right_section(built, settings, mode):
    r = Retriever(built, HashingEmbedder(settings.hashing_dims), mode, "auto")
    hits = r.search("Visa Compelling Evidence 3.0 prior transactions IP address", k=3).hits
    assert hits[0].section_id == "visa-fraud-card-absent#compelling-evidence-3-0"


def test_network_filter_excludes_other_networks(retriever):
    result = retriever.search("What evidence for a Mastercard fraud chargeback?", k=10)
    assert result.network == "mastercard"
    assert {h.network for h in result.hits} <= {"mastercard", "stripe", "all"}


def test_confidence_is_low_for_off_topic_questions(retriever):
    assert retriever.search("What will the weather be in Knoxville tomorrow?").confidence < 0.1
    assert retriever.search("What evidence wins a Visa 13.1 not received dispute?").confidence > 0.8


def test_extractive_answer_cites_retrieved_chunks(retriever):
    retrieval = retriever.search("What evidence wins a Visa 13.1 merchandise not received dispute?")
    answer = ExtractiveAnswerer(0.3).answer(retrieval, idf=retriever.bm25.weight)
    assert not answer.abstained
    assert "proof of delivery" in answer.text.lower()
    assert set(answer.citations) <= {h.chunk_id for h in retrieval.hits}
    assert "[1]" in answer.text or "[2]" in answer.text


def test_extractive_abstains_below_threshold(retriever):
    retrieval = retriever.search("What will the weather be in Knoxville tomorrow?")
    answer = ExtractiveAnswerer(0.3).answer(retrieval)
    assert answer.abstained and answer.text == ABSTAIN_TEXT and answer.citations == []


class FakeMessages:
    def __init__(self, payload, stop_reason="end_turn"):
        self.payload, self.stop_reason, self.calls = payload, stop_reason, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text=json.dumps(self.payload))],
            usage=SimpleNamespace(input_tokens=900, output_tokens=60),
        )


def fake_client(payload, stop_reason="end_turn"):
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(payload, stop_reason)))


def test_claude_answerer_maps_citations_and_counts_invalid_ones(retriever):
    retrieval = retriever.search("What evidence wins a Visa 13.1 dispute?")
    client = fake_client(
        {"answer": "Send proof of delivery [1]. Also tracking [9].", "citations": [1, 9], "abstained": False}
    )
    answer = ClaudeAnswerer("claude-opus-5-5", client=client).answer(retrieval)
    assert answer.citations == [retrieval.hits[0].chunk_id]
    assert answer.invalid_citations == 1  # source 9 does not exist
    request = client.beta.messages.calls[0]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert '<source id="1"' in request["messages"][0]["content"]


def test_claude_answerer_handles_a_refusal(retriever):
    retrieval = retriever.search("What evidence wins a Visa 13.1 dispute?")
    client = fake_client({}, stop_reason="refusal")
    answer = ClaudeAnswerer("claude-opus-5-5", client=client).answer(retrieval)
    assert answer.abstained and answer.notes == ["model declined"]
