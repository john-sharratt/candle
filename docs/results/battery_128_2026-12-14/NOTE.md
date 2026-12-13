# Battery-128, 2026-12-14: reasoning windows and P1's order (stopped early)

BlackWorld, build df1eee8bb. It adds:
- **reasoning windows** (d85315538, `provenance_selection_v2.md` §3.1): once the decode is 64
  tokens in, and every 256 tokens after, its last 64 tokens go through the three phases against
  the whole knowledge base, and what they place joins the files set;
- **P1 packing the knowledge base's files strongest first** (1a795cfc2).

Arms C1, B1, D1 and P1 only. The run was stopped at 204 answers, about 50 of each arm's first
120, with no errors. Its numbers are early readings, not results: at this size a
recall interval is about ±9 points.

| Arm | Answers | Opening | First answer token | Misses brought in | Recall |
|---|---:|---:|---:|---:|---:|
| C1 | 52 | 61.5% | 69.2% | 20.0% | 35.9% |
| B1 | 52 | 59.6% | 61.5% | 4.8% | 34.6% |
| D1 | 52 | 59.6% | 59.6% | 0.0% | 34.3% |
| P1 | 48 | — | — | — | 49.8% |

The columns are the share of answers with an answer file placed at the opening and for the
first answer token, and the share of the opening's misses brought in during reasoning.

- **The reasoning now brings files in.** C1's placement rises 7.7 points between the opening and
  the first answer token, and it brings in 20.0% of the opening's misses. On 12-13 the two
  placements were equal (60.3%) and 0.7% of misses were brought in. B1 reprojects only at
  `</think>`, and a window's files become resident only at the boundary after it, so B1 gains
  little. D1 never reprojects.
- **Recall barely moves yet.** C1 − B1 is +1.3 points and C1 − D1 is +1.6. Recall when an answer
  file is placed is 47.1%, against 48.3% on 12-13, so the files brought in are read no better
  than the rest.
- **P1 is a measurement again.** Its first file is an answer file on 25.0% of answers (12-13:
  0.3%), an answer file is among its files on 58.3% (20.6%), and it recalls 49.8% (v2: 44.0%,
  12-13: 19.3%). Read as text, the memory's choice of files is now close to BM25's (R1, 51.7% on
  12-13).
- **The windows are expensive.** Each takes 1.5–2.7 s on its own thread and 220–390 ms of lock
  launch on the wave thread, which every decoding slot waits out. The battery ran at about 190
  answers an hour, against 300 on 12-13, though 12-13's mix included arms that do not reason.
- **Some windows place tool definitions** (`zend-tools/definitions/*.yaml`) for reasoning that
  names no tool: prose locks with prose (§3.1).

The next battery is the light one: C1, one run (`dependency_battery` module doc).

`telemetry.jsonl` and `fig_9_6_telemetry.csv` are not committed.
