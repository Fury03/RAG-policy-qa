"""Ask the running service the extra adversarial questions and write eval/extra_results.csv.

Start the service first (see README), then run:
    python eval/run_extra.py                 # uses http://localhost:8000
    BASE_URL=http://localhost:9000 python eval/run_extra.py

This script never touches eval/results.csv. It does not guess a grade either:
"outcome" and "notes" are left blank for you to fill in after reading each answer.
Unlike run_eval.py it also saves the quotes, so you can check them against the
policy text later.
"""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
QUESTIONS = json.loads((HERE / "extra_questions.json").read_text(encoding="utf-8"))
OUTPUT = HERE / "extra_results.csv"

# Safety check: this script must never overwrite the graded 15-question results.
assert OUTPUT.name != "results.csv", "run_extra.py must not write results.csv"

FIELDS = [
    "id", "question", "expected", "expected_sections",
    "answered", "answer", "citations", "quotes", "seconds", "outcome", "notes",
]


def ask(question: str) -> tuple[int, dict]:
    """POST /ask and return (status code, JSON body). Uses only the standard library."""
    request = urllib.request.Request(
        f"{BASE_URL}/ask",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read() or b"{}")


def main() -> int:
    rows = []
    for qid, q in QUESTIONS.items():
        if qid.startswith("_"):  # skip the _how_to_read entry
            continue
        start = time.time()
        status, body = ask(q["question"])
        seconds = time.time() - start
        citations = body.get("citations", [])
        answer = body.get("answer", "")
        if status != 200:
            answer = f"HTTP {status}: {body.get('error', body)}"  # keep the failure visible
        rows.append({
            "id": qid,
            "question": q["question"],
            "expected": q["expected"],
            "expected_sections": ";".join(q["sections"]),
            "answered": str(body.get("answered", "")).lower(),
            "answer": answer,
            "citations": ";".join(f"{c['doc_id']}#{c['section']}" for c in citations),
            "quotes": " || ".join(c["quote"] for c in citations),
            "seconds": f"{seconds:.1f}",
            "outcome": "",
            "notes": "",
        })
        print(f"[{qid:>3}] expected={q['expected']:<6} answered={rows[-1]['answered']:<5} {seconds:5.1f}s")

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {OUTPUT.relative_to(HERE.parent)} (outcome and notes are blank for you to grade)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
