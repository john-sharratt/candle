# Battery-128 analysis

1200 answers, 3 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 120 | 0.0% | 0.0–0.0% | 0.0 | 0 |
| A1 | 120 | 10.8% | 6.0–15.8% | 10.8 | 6 |
| D1 | 120 | 29.3% | 22.6–36.6% | 29.3 | 19 |
| B0 | 120 | 30.4% | 23.9–37.2% | 30.4 | 20 |
| B1 | 120 | 30.3% | 23.3–37.8% | 30.3 | 24 |
| C0 | 120 | 34.4% | 27.4–41.5% | 34.4 | 26 |
| C1 | 120 | 31.5% | 24.9–38.5% | 31.5 | 19 |
| R1 | 120 | 51.0% | 43.9–58.2% | 51.0 | 37 |
| P1 | 120 | 1.1% | 0.0–2.5% | 1.1 | 0 |
| T1 | 117 | 85.3% | 79.3–90.7% | 85.3 | 93 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 20.7 | 14.6 to 27.1 | 2.13e-7 | 1.07e-6 |
| Reasoning-time reprojection | C1 − B1 | 120 | 1.1 | -4.7 to 6.9 | 6.64e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | 2.2 | -3.3 to 7.6 | 4.63e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 120 | 4.0 | -1.2 to 9.2 | 1.19e-1 | 4.77e-1 |
| The seed files | C1 − C0 | 120 | -3.0 | -9.1 to 3.1 | 3.99e-1 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against retrieval-augmented generation | C1 − R1 | 120 | -19.6 | -28.0 to -11.1 | 2.77e-5 | 2.77e-5 |
| Provenance selection against BM25 retrieval, both read as text | P1 − R1 | 120 | -49.9 | -57.3 to -42.5 | 1.72e-15 | 6.88e-15 |
| Provenance memory against tool use | C1 − T1 | 117 | -53.5 | -61.6 to -45.4 | 2.95e-15 | 8.84e-15 |
| Retrieval-augmented generation against the seed files | R1 − A1 | 120 | 40.3 | 32.6 to 47.7 | 3.21e-13 | 6.42e-13 |

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 120 | 120 | 55.0% | 18.3% | 3.7 | 27.2% |
| P1 | 120 | 120 | 0.0% | 0.0% | 0.6 | 27.5% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 120 | 53 | 96.2% | 343.8 | 120 | 0.0 |
| A1 | 120 | 119 | 97.9% | 672.7 | 120 | 0.0 |
| D1 | 120 | 120 | 98.9% | 953.7 | 120 | 0.0 |
| B0 | 120 | 117 | 98.1% | 925.1 | 120 | 0.0 |
| B1 | 120 | 119 | 99.4% | 941.7 | 120 | 0.0 |
| C0 | 120 | 119 | 97.7% | 1015.9 | 120 | 0.0 |
| C1 | 120 | 119 | 97.7% | 1002.4 | 120 | 0.0 |
| R1 | 120 | 120 | 99.9% | 914.7 | 120 | 0.0 |
| P1 | 120 | 62 | 97.1% | 396.8 | 120 | 0.0 |
| T1 | 117 | 117 | 98.2% | 1491.6 | 117 | 0.1 |

T1 called 0.1 tools an answer on average, over the 117 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 22 | 51 | 33.3% | 94.1% | 23.5% | 52.9% | 88.9% | —% |
| B0 | 101 | 244 | 20.1% | 65.3% | 17.4% | 34.8% | 65.9% | —% |
| B1 | 16 | 38 | 26.3% | 20.0% | 21.4% | 44.7% | 41.2% | —% |
| C0 | 67 | 158 | 26.6% | 69.0% | 18.1% | 39.9% | 69.8% | —% |
| C1 | 22 | 52 | 30.8% | 81.2% | 0.0% | 40.4% | 61.9% | —% |
| R1 | 120 | 293 | 38.9% | 96.5% | 23.5% | 60.1% | 85.8% | —% |
| P1 | 120 | 293 | 0.0% | —% | 1.0% | 0.7% | 100.0% | —% |

## Figure 9.12-3 — question by question

18 questions above the diagonal (C1 > B1), 16 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 14 | -2.4 | -17.9 to 13.1 |
| false | 106 | 1.6 | -4.6 to 7.7 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 94 | 50.9% | 42.9–58.7% |
| false | 506 | 27.5% | 24.2–30.8% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 120 | 8.3% | 8.3% | 8.3% | 0.4 | 0.0% |
| B0 | 120 | 31.7% | 32.5% | 32.5% | 0.3 | 1.2% |
| B1 | 120 | 4.2% | 5.0% | 5.0% | 0.2 | 0.9% |
| C0 | 120 | 16.7% | 23.3% | 23.3% | 1.0 | 8.0% |
| C1 | 120 | 9.2% | 9.2% | 9.2% | 2.1 | 1.8% |

5343 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24751.3.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.86 | 16.00 |
| KV arenas held (GiB) | 17.18 | 25.81 |
| Tokens resident | 1496845.55 | 2189842.00 |
| The same tokens at BF16 (GiB) | 34.50 | 50.48 |
| Effective compression (BF16 / arenas held) | 2.00 | 4.68 |
| Expert zone (GiB) | 23.35 | 48.03 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 23 | 1395758 | 1.90× | 9.1% | 15.3% | 7.9% | 15.1% | 0.0% | 20.7% | 0.0% | 12.5% | 0.0% | 19.4% |
| 5–8 | 36 | 1532364 | 2.00× | 9.2% | 15.4% | 7.9% | 14.9% | 0.0% | 21.0% | 0.0% | 12.5% | 0.0% | 19.0% |
| 9–12 | 17 | 1638574 | 2.01× | 9.2% | 15.5% | 8.0% | 14.9% | 0.0% | 21.1% | 0.0% | 12.5% | 0.0% | 18.8% |
| 13–16 | 5266 | 1496587 | 2.00× | 9.2% | 15.4% | 4.9% | 14.8% | 3.2% | 21.1% | 0.0% | 12.5% | 0.0% | 18.8% |
