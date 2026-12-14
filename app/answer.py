"""Glue: question -> retrieval -> refusal gate -> Claude -> checked citations."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from app.ingest import Chunk
from app.llm import LLMAnswer
from app.retrieve import HybridRetriever, RetrievalResult

log = logging.getLogger("policy_qa")

REFUSAL_TEXT = "The policy documents do not contain information about this."


class AnswerModel(Protocol):
    """Anything with .answer(question, context) -> LLMAnswer (Claude, or a fake in tests)."""

    def answer(self, question: str, context: str) -> LLMAnswer: ...


@dataclass
class Citation:
    doc_id: str
    section: str
    quote: str


@dataclass
class AskResult:
    question: str
    answered: bool
    answer: str
    citations: list[Citation] = field(default_factory=list)
    # Debug information, not part of the API response.
    retrieval: RetrievalResult | None = None
    refusal_reason: str = ""  # "gate", "model" or "no_valid_citations"


def format_context(chunks: list[Chunk]) -> str:
    """Write the retrieved sections as the excerpt block Claude reads."""
    blocks = []
    for chunk in chunks:
        header = f"## {chunk.doc_title} ({chunk.doc_id}), section {chunk.section}: {chunk.section_title}"
        lines = [f"[{line.line_id}] {line.text}" for line in chunk.lines]
        blocks.append(header + "\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def build_citations(cited_ids: list[str], chunks: list[Chunk]) -> list[Citation]:
    """Turn the line ids Claude cited into citations, copying quotes from the source.

    Only ids of lines we actually sent to Claude are accepted, so Claude
    cannot cite something it never saw. The quote text always comes from our
    own copy of the policy, never from Claude, so it is always word for word.
    """
    lines_by_id = {line.line_id: (chunk, line) for chunk in chunks for line in chunk.lines}
    citations: list[Citation] = []
    seen: set[str] = set()
    for raw_id in cited_ids:
        line_id = raw_id.strip().strip("[]")
        if line_id in seen:
            continue
        if line_id not in lines_by_id:
            log.warning("Dropping citation to unknown line id: %r", raw_id)
            continue
        seen.add(line_id)
        chunk, line = lines_by_id[line_id]
        citations.append(Citation(doc_id=chunk.doc_id, section=chunk.section, quote=line.text))
    return citations


class PolicyQA:
    def __init__(self, retriever: HybridRetriever, model: AnswerModel) -> None:
        self.retriever = retriever
        self.model = model

    def ask(self, question: str) -> AskResult:
        retrieval = self.retriever.retrieve(question)

        # Layer 1: retrieval gate. Clearly unrelated questions are refused
        # without spending an API call.
        if retrieval.gate_refused:
            return AskResult(question, False, REFUSAL_TEXT, [], retrieval, "gate")

        # Layer 2: Claude decides from the excerpts (may raise LLMError -> HTTP 500).
        llm = self.model.answer(question, format_context(retrieval.chunks))
        if not llm.answered:
            return AskResult(question, False, REFUSAL_TEXT, [], retrieval, "model")

        # Layer 3: citation check. An answer with no valid citation is not
        # grounded in the documents, so we refuse instead of returning it.
        citations = build_citations(llm.cited_line_ids, retrieval.chunks)
        if not citations:
            log.warning("Answer had no valid citations; refusing. Answer was: %r", llm.answer)
            return AskResult(question, False, REFUSAL_TEXT, [], retrieval, "no_valid_citations")

        return AskResult(question, True, llm.answer.strip(), citations, retrieval)
