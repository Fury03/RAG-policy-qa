"""Runs the real ClaudeClient against a fake HTTP server (no network, no key, no cost)."""

import json

import anthropic
import httpx2
import pytest

from app.llm import ClaudeClient, LLMError


def make_client(handler):
    transport = httpx2.MockTransport(handler)
    sdk = anthropic.Anthropic(api_key="test-key", http_client=httpx2.Client(transport=transport), max_retries=0)
    return ClaudeClient("claude-opus-5-5", 10, client=sdk)


def message(text, stop_reason="end_turn"):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def test_parses_structured_answer_and_sends_settings():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        payload = {"answered": True, "answer": "20 working days.", "cited_line_ids": ["a#3.L1"]}
        return httpx2.Response(200, json=message(json.dumps(payload)))

    result = make_client(handler).answer("How much leave?", "[a#3.L1] 20 working days.")
    assert result.answered and result.cited_line_ids == ["a#3.L1"]
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["output_config"]["effort"] == "low"
    assert "format" in body["output_config"]
    assert "server-side-fallback-2026-07-01" in seen["beta"]


def test_refusal_stop_reason_is_error():
    client = make_client(lambda r: httpx2.Response(200, json=message("", stop_reason="refusal")))
    with pytest.raises(LLMError):
        client.answer("q", "c")


def test_http_error_is_llm_error():
    client = make_client(lambda r: httpx2.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}))
    with pytest.raises(LLMError):
        client.answer("q", "c")
