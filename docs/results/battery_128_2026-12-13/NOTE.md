# Battery-128, 2026-12-13

BlackWorld, build 7da4b0837 throughout. 3,600 answers: 3 failed on chat-request timeouts and
were not retried. A retry would have waited for the 305 files a later push brought in to be
ingested and calibrated, and would have answered against another knowledge base.

## What changed since 2026-12-12

- **Every conversation reads only the knowledge base its reader may read** (1a40746ec). The
  memories and the imported claude.ai conversations belong to the household group alone.
- **Each type of file is capped in the placed budget** (0d4ff1501, 7da4b0837): journals 0.15,
  docs 0.35 and config 0.15 of 57,344 tokens.
  - The per-type shortlists built alongside the caps were removed. They placed an answer for 82
    of 128 questions, against 90 without them.
  - On this build the selection probe placed 84 of 128. Phase 1's ranks moved between builds:
    the answer of t38 fell from 21st to 557th, and that of a41 from 15th to 202nd. The likely
    cause is drift in how the questions are captured, not the caps. The answers it lost are code,
    which no cap limits.

## Results

| Arm | 12-12 | 12-13 | v2 (§9.12) |
|---|---:|---:|---:|
| C1 | 33.4% | 35.1% | 37.5% |
| C0 | 32.0% | 34.9% | 36.7% |
| B1 | 33.4% | 34.7% | 32.2% |
| B0 | 33.0% | 34.0% | 31.9% |
| D1 | 34.6% | 33.8% | 30.6% |
| R1 | 52.5% | 51.7% | 52.6% |
| P1 | 18.1% | 19.3% | 44.0% |
| T1 | 83.4% | 85.4% | 95.3% |
| A1 | 7.5% | 7.5% | 0.5% |

- **An answer file is placed for the first answer token** on 59.2% of the memory arms' answers,
  against 61.3% on 12-12. When one is placed, recall rose from 44.0% to 48.3%. When none is,
  recall is 14.4%. The caps kept journals and docs out of the budget, and the code that took
  their place is read better.
- **Re-selection while reasoning adds nothing.** C1 − B1 is +0.4 points, against v2's +5.3, and
  C1 − D1 is +1.3, against v2's +6.9. Placement at the opening equals placement at the first
  answer token for every arm, and C1 brought in 0.7% of the files its opening missed, against
  v2's 25.8%.
  - The cause: the first reading chose the knowledge base from the question alone, that choice
    filled the range, and residency drew only from it, so a reprojection could reorder sections
    but never admit a new file.
  - Fixed in d85315538: windows of the reasoning widen the files set
    (`provenance_selection_v2.md` §3.1).
- **P1 measures the harness, not selection.** The harness packed the knowledge base's files in
  the order the placements route lists them, from the range's front to its top: weakest first.
  P1's top file was an answer file on 0.3% of answers, against BM25's 18.3%. Fixed in
  1a795cfc2. P1 on this run and on 12-12 is not comparable with v2.
- **A1 holds answers of its own**, 7.5% against v2's 0.5%, which narrows "the memory" contrast
  (C1 − A1, +27.6).
- **T1 is 10 points under v2.** That arm reads with tools and uses no memory, so the cause lies
  outside selection and is not yet looked into.
- **This run scores 120 questions; v2 scored 128.**

`telemetry.jsonl` and `fig_9_6_telemetry.csv` are not committed.
