import os

import pytest
from fastapi.testclient import TestClient

from dispute_rag.api import create_app
from dispute_rag.config import get_settings


def client(tmp_path, **overrides):
    overrides.setdefault("database_url", "")
    settings = get_settings(duckdb_path=tmp_path / "api.duckdb", source_mode="sample", **overrides)
    return TestClient(create_app(settings, web_dir=tmp_path / "no-web"))


def test_ask_returns_a_cited_answer(tmp_path):
    with client(tmp_path) as api:
        assert api.get("/healthz").json()["chunks"] > 0
        body = api.post("/api/ask", json={"question": "What evidence wins a Visa 13.1 not received dispute?"}).json()
        assert not body["abstained"]
        assert body["network"] == "visa"
        assert any(s["cited"] for s in body["sources"])


def test_out_of_scope_question_abstains(tmp_path):
    with client(tmp_path) as api:
        body = api.post("/api/ask", json={"question": "Best sourdough hydration ratio?"}).json()
        assert body["abstained"]


@pytest.mark.parametrize("payload", [{"question": "a"}, {"question": "     "}, {"question": "x" * 501}, {}])
def test_bad_input_is_rejected(tmp_path, payload):
    with client(tmp_path) as api:
        assert api.post("/api/ask", json=payload).status_code == 422


def test_paid_answerer_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_PAID_API", raising=False)
    with pytest.raises(RuntimeError, match="costs money"):
        client(tmp_path, answerer="claude")


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to test PostgreSQL")
def test_postgres_backend_matches_duckdb(tmp_path):
    questions = [
        "What evidence wins a Visa 13.1 not received dispute?",
        "How do I respond to a Mastercard fraud chargeback?",
        "customer says they were charged twice",
    ]

    def run(url, folder):
        folder.mkdir()
        with client(folder, database_url=url) as api:
            return [api.post("/api/ask", json={"question": q}).json() for q in questions]

    assert run(os.environ["TEST_DATABASE_URL"], tmp_path / "pg") == run("", tmp_path / "duck")
