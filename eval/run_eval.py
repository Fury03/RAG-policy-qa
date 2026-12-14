"""Ask the running service all 15 test questions and write eval/results.csv.

Start the service first (see README), then run:
    python eval/run_eval.py                 # uses http://localhost:8000
    BASE_URL=http://localhost:9000 python eval/run_eval.py

The "outcome" column is an automatic FIRST GUESS based on eval/expected.json.
Read every answer yourself and fix "outcome" and "notes" before submitting;
the brief asks you to explain every failure in "notes".
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000").rstrip("/")
QUESTIONS = ROOT / "data" / "test_questions.csv"
EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text(encoding="utf-8"))
OUTPUT = Path(__file__).parent / "results.csv"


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


def score(qid: str, status: int, body: dict) -> tuple[str, str]:
    """Return (outcome, notes) as a first guess."""
    exp = EXPECTED[qid]
    if status != 200:
        return "incorrect", f"HTTP {status}: {body.get('error', body)}"

    answered = body.get("answered")
    cited = {f"{c['doc_id']}#{c['section']}" for c in body.get("citations", [])}

    if not exp["answerable"]:
        if answered:
            return "missed_refusal", "Answered a question the policies do not cover."
        return "correct_refusal", ""

    if not answered:
        return "wrong_refusal", "Refused a question the policies do answer."

    text = body.get("answer", "").lower()
    found = [any(alt.lower() in text for alt in group) for group in exp["key_facts"]]
    missing_sections = [s for s in exp["sections"] if s not in cited]
    notes = []
    if not all(found):
        missing = [group[0] for group, ok in zip(exp["key_facts"], found) if not ok]
        notes.append("missing key fact(s): " + ", ".join(missing))
    if missing_sections:
        notes.append("not cited: " + ", ".join(missing_sections))

    if all(found) and not missing_sections:
        outcome = "correct"
    elif any(found):
        outcome = "partially_correct"
    else:
        outcome = "incorrect"
    return outcome, "auto: " + "; ".join(notes) if notes else ""


def main() -> int:
    with QUESTIONS.open(encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    rows, counts = [], Counter()
    for q in questions:
        start = time.time()
        status, body = ask(q["question"])
        outcome, notes = score(q["id"], status, body)
        counts[outcome] += 1
        citations = ";".join(f"{c['doc_id']}#{c['section']}" for c in body.get("citations", []))
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "answered": str(body.get("answered", "")).lower(),
            "answer": body.get("answer", ""),
            "citations": citations,
            "outcome": outcome,
            "notes": notes,
        })
        print(f"[{q['id']:>2}] {outcome:<17} {time.time() - start:5.1f}s  {citations}")

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "answered", "answer", "citations", "outcome", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {OUTPUT.relative_to(ROOT)}")
    print("Summary (first guess, check by hand):")
    for name in ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal"]:
        print(f"  {name}: {counts[name]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
