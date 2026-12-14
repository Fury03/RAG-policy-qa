# Write-up: Company Policy Q&A Assistant

## Approach

The service answers employee questions from Kestrel Nova's ten policy documents and cites the sections it used. Each policy section becomes one chunk (48 in total, averaging 28.9 words). A question is searched two ways, BM25 keywords and `bge-small-en-v1.5` embeddings, and the rankings are merged with Reciprocal Rank Fusion. The top 8 sections go to Claude Opus 5.5, which must reply in a fixed JSON shape and cite line ids. The service copies each quote from its own copy of the policy, so quotes are word for word.

Refusal has three layers: a retrieval gate (no shared words *and* embedding similarity below 0.55), Claude's own `answered` flag, and a check that every citation points at text that was actually sent. Errors return HTTP 500 and never look like a refusal.

## Results (15 test questions, run 2, graded by hand)

| Outcome | Count |
|---|---|
| correct | 12 |
| correct_refusal | 3 |
| partially_correct, incorrect, wrong_refusal, missed_refusal | 0 |

Correct answers: 12 of 12. Correct refusals: 3 of 3. I checked every quote word for word against the policy files by asking each answered question again on the live service, because `run_eval.py` stores only `doc_id#section`. The two questions most likely to fail, Q11 (hotel limit plus who approves) and Q12 (training repayment plus unused leave), both came back correct, including the arithmetic (50% of NGN 300,000 = NGN 150,000).

A separate set of 10 extra questions (including a prompt-injection attempt and traps that point at related but wrong policies) was also all correct: 6 answered, 4 refused. It was a single run, so it is a spot check and not a measure of accuracy.

## Retrieval comparison

On the 12 answerable questions, BM25 alone, embeddings alone and the hybrid each found every expected section in the top 8. **The hybrid did not beat BM25 on these questions.** Twelve questions cannot show whether it helps on harder wording.

| TOP_K | BM25 | Embeddings | Hybrid |
|---|---|---|---|
| 5 | misses Q11 | misses Q11 | misses Q11 |
| 6 | misses Q11 | none | none |
| 8 | none | none | none |

The missed section is Q11's expense policy section 3 (the Finance approval rule). It ranks 6th in the hybrid ranking, so at 5 the second document drops out. At 6 it passes with no margin, so I kept 8, which leaves two ranks of margin and costs about 230 words of context.

## Failures and what I did about them

- **Run 1 had 3 failed requests (Q1 to Q3).** HTTP 500 with `APIConnectionError`: the connection to the Anthropic API dropped. The code was not at fault, and Q4 onward worked straight after. Run 2 changed no code and all 15 questions answered, so the difference is the network and not an improvement. Both runs are kept in `eval/`.
- **A timeout design flaw, found because of run 1.** One failed request took 50.2 s with a 45 s timeout and one retry. The timeout applies per attempt, so the worst case was about 90 s, which breaks the contract's 60 s limit, and a code comment claimed the opposite. Fixed: 25 s per attempt with one retry (worst case about 50 s plus retry delay and retrieval). Successful requests took 1.1 s to 7.5 s in run 2. I did not re-run the full evaluation after this change; I ran the unit tests and one live request.
- **README errors.** It said 8 sections were "about 2,000 words"; measured, it is about 230. Corrected.
- **The gate never fired.** Q13 to Q15 and the four refused extras were refused by Claude (`reason=model` in the server log). Q14's best similarity was 0.532, below the 0.55 threshold, but it shares a word with the policies, and the gate needs both conditions. Embedding scores do not separate the cases: answerable questions scored 0.619 to 0.903, unanswerable ones 0.532 to 0.698 (the answered e9 scored 0.619 while refused e7 and e8 scored 0.676 and 0.698). So the gate only catches clearly unrelated questions, and Claude does the real refusing.
- **Run-to-run variation.** When I re-asked the questions, Q8 added the repayment rule that the run 2 answer did not have, and Q9 dropped the adoption line. Facts stayed accurate. A grader's re-run may differ in wording.
- **Padding.** Several answers add accurate but unrequested detail (Q1, Q5, Q6, Q8, Q10, and extras e4, e5, e9). None was wrong. It matters because the contract asks to cite only what the answer relies on.

## Known limitations

- The stemmer is very simple and the 0.55 gate threshold was not tuned on a large set.
- Answers depend on Claude following the prompt; the citation check blocks ungrounded answers but cannot prove every sentence is right.
- Fifteen test questions plus ten extras, each run once, is a small sample. I have not tested reworded versions of the questions or documents that change.
- The overtime policy (document 10) is exercised only by one extra question.
- `run_eval.py` does not save quotes (the extra-set script does).

## What I would do next

1. Make `run_eval.py` save the quotes and the server's refusal reason, and run each question several times to measure variation.
2. Write a larger set of reworded and adversarial questions and use it to decide whether the gate should be tuned or removed.
3. Tighten the prompt to cut unrequested detail.
4. Only if a larger set shows retrieval misses, consider a reranker. On these questions retrieval was not the problem.
