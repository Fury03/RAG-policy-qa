"""Checks the HTTP contract in API_CONTRACT.md using fake models."""

import pytest
from fastapi.testclient import TestClient

from app.answer import REFUSAL_TEXT, PolicyQA
from app.llm import LLMAnswer, LLMError
from app.main import create_app
from tests.conftest import FakeModel


def make_client(retriever, model):
    return TestClient(create_app(PolicyQA(retriever, model)))


@pytest.fixture
def answering(retriever):
    q = "How many days of annual leave do I get?"
    lid = retriever.retrieve(q).chunks[0].lines[0].line_id
    model = FakeModel(LLMAnswer(answered=True, answer="20 working days.", cited_line_ids=[lid]))
    with make_client(retriever, model) as client:
        yield client


def test_health(answering):
    r = answering.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ask_shape(answering):
    q = "How many days of annual leave do I get?"
    r = answering.post("/ask", json={"question": q})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"question", "answered", "answer", "citations"}
    assert body["question"] == q
    assert body["answered"] is True
    assert set(body["citations"][0]) == {"doc_id", "section", "quote"}
    assert ".md" not in body["citations"][0]["doc_id"]


def test_refusal_shape(retriever):
    model = FakeModel(LLMAnswer(answered=False, answer="x", cited_line_ids=[]))
    with make_client(retriever, model) as client:
        body = client.post("/ask", json={"question": "Does the company match pension contributions?"}).json()
    assert body["answered"] is False and body["citations"] == [] and body["answer"] == REFUSAL_TEXT


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 5}],
)
def test_bad_requests_return_error_field(answering, payload):
    r = answering.post("/ask", json=payload)
    assert r.status_code in (400, 422)
    assert set(r.json()) == {"error"}


def test_not_json(answering):
    r = answering.post("/ask", content="hello", headers={"content-type": "application/json"})
    assert r.status_code in (400, 422) and "error" in r.json()


def test_llm_failure_is_500_not_refusal(retriever):
    with make_client(retriever, FakeModel(error=LLMError("Claude API error"))) as client:
        r = client.post("/ask", json={"question": "How many days of annual leave do I get?"})
    assert r.status_code == 500
    assert r.json() == {"error": "Claude API error"}


def test_swagger_docs_available(answering):
    assert answering.get("/docs").status_code == 200
