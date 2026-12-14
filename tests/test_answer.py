from app.answer import REFUSAL_TEXT, PolicyQA, build_citations
from app.llm import LLMAnswer, LLMError
from tests.conftest import FakeModel

import pytest


def _first_line_id(retriever, question):
    return retriever.retrieve(question).chunks[0].lines[0].line_id


def test_citation_quote_comes_from_source(chunks):
    leave = next(c for c in chunks if c.doc_id == "01_annual_leave_policy" and c.section == "3")
    cites = build_citations([f"[{leave.lines[0].line_id}]"], [leave])
    assert cites[0].doc_id == "01_annual_leave_policy"
    assert cites[0].section == "3"
    assert cites[0].quote == leave.lines[0].text


def test_unknown_and_duplicate_ids_dropped(chunks):
    c = chunks[0]
    lid = c.lines[0].line_id
    cites = build_citations([lid, lid, "made_up#9.L9"], [c])
    assert len(cites) == 1


def test_answer_with_citation(retriever):
    q = "How many days of annual leave do I get?"
    model = FakeModel(LLMAnswer(answered=True, answer="20 working days.", cited_line_ids=[_first_line_id(retriever, q)]))
    result = PolicyQA(retriever, model).ask(q)
    assert result.answered and result.citations


def test_model_refusal(retriever):
    model = FakeModel(LLMAnswer(answered=False, answer="no", cited_line_ids=[]))
    result = PolicyQA(retriever, model).ask("What is the annual leave pension contribution?")
    assert not result.answered
    assert result.answer == REFUSAL_TEXT
    assert result.citations == []


def test_answer_without_valid_citation_is_refused(retriever):
    model = FakeModel(LLMAnswer(answered=True, answer="Made up.", cited_line_ids=["nope#1.L1"]))
    result = PolicyQA(retriever, model).ask("How many days of annual leave do I get?")
    assert not result.answered
    assert result.refusal_reason == "no_valid_citations"


def test_gate_refuses_without_calling_model(retriever):
    model = FakeModel()
    result = PolicyQA(retriever, model).ask("Xylophone zebra quasar?")
    assert result.refusal_reason == "gate"
    assert model.calls == []


def test_llm_error_propagates(retriever):
    model = FakeModel(error=LLMError("down"))
    with pytest.raises(LLMError):
        PolicyQA(retriever, model).ask("How many days of annual leave do I get?")
