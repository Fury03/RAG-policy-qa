"""Check retrieval on its own (no Claude, no cost) and help tune the refusal gate.

For every test question it shows whether the expected section is in the top 5
for BM25 alone, dense (embeddings) alone, and the hybrid. It also prints the
two numbers the refusal gate uses: matched words and top dense similarity.

    python eval/retrieval_check.py            # full check (downloads the embedding model once)
    python eval/retrieval_check.py --bm25-only

Writes eval/retrieval_report.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.ingest import load_chunks  # noqa: E402
from app.retrieve import HuggingFaceEmbedder, HybridRetriever  # noqa: E402

# Extra off-topic questions, to see how low the gate numbers go when nothing matches.
EXTRA_OFF_TOPIC = [
    "What is the capital of France?",
    "Is there a gym membership benefit?",
    "Do we get free lunch on Fridays?",
    "What is the dress code?",
]


class NoDense:
    """Stand-in when --bm25-only: every dense score is 0."""

    name = "none"

    def embed_documents(self, texts):
        import numpy as np

        return np.zeros((len(texts), 1), dtype="float32")

    def embed_query(self, text):
        import numpy as np

        return np.zeros(1, dtype="float32")


def hit(ranking: list[str], expected: list[str], k: int) -> str:
    if not expected:
        return "-"
    found = sum(1 for s in expected if s in ranking[:k])
    return f"{found}/{len(expected)}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bm25-only", action="store_true", help="skip the embedding model")
    args = parser.parse_args()

    embedder = NoDense() if args.bm25_only else HuggingFaceEmbedder(config.EMBEDDING_MODEL)
    retriever = HybridRetriever(
        load_chunks(config.POLICY_DIR), embedder,
        cache_dir=None if args.bm25_only else config.CACHE_DIR,
        candidates_per_retriever=config.CANDIDATES_PER_RETRIEVER,
        top_k=config.TOP_K, rrf_k=config.RRF_K,
        dense_gate_threshold=config.DENSE_GATE_THRESHOLD,
    )
    expected = json.loads((Path(__file__).parent / "expected.json").read_text(encoding="utf-8"))
    with (ROOT / "data" / "test_questions.csv").open(encoding="utf-8", newline="") as f:
        questions = [(r["id"], r["question"]) for r in csv.DictReader(f)]
    questions += [(f"x{i}", q) for i, q in enumerate(EXTRA_OFF_TOPIC, 1)]

    k = config.TOP_K
    lines = [
        f"# Retrieval check (top {k})",
        "",
        "| id | question | BM25 | dense | hybrid | matched words | top dense | gate refuses |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for qid, question in questions:
        r = retriever.retrieve(question)
        exp = expected.get(qid, {}).get("sections", [])
        dense = "-" if args.bm25_only else hit(r.dense_ranking, exp, k)
        hybrid = "-" if args.bm25_only else hit(r.hybrid_ranking, exp, k)
        lines.append(
            f"| {qid} | {question} | {hit(r.bm25_ranking, exp, k)} | {dense} | "
            f"{hybrid} | {r.matched_terms} | {r.top_dense_score:.3f} | {r.gate_refused} |"
        )
    lines += [
        "",
        "BM25/dense/hybrid: how many of the expected sections are in that top k.",
        f"Gate: refuses only when matched words = 0 AND top dense < {config.DENSE_GATE_THRESHOLD}.",
        "Questions 13-15 and x1-x4 should have low numbers; 1-12 should not be refused by the gate.",
    ]
    if args.bm25_only:
        lines.append("Run without --bm25-only to fill in the dense column and the real dense scores.")
    report = "\n".join(lines) + "\n"
    (Path(__file__).parent / "retrieval_report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
