# Battery-128 analysis

1200 answers, 1 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 120 | 0.7% | 0.0–1.8% | 0.7 | 0 |
| A1 | 120 | 10.9% | 6.2–15.9% | 10.9 | 6 |
| D1 | 120 | 17.8% | 12.4–23.5% | 17.8 | 8 |
| B0 | 120 | 16.4% | 11.4–21.7% | 16.4 | 6 |
| B1 | 120 | 17.4% | 11.9–23.3% | 17.4 | 10 |
| C0 | 120 | 16.7% | 11.4–22.2% | 16.7 | 8 |
| C1 | 120 | 18.3% | 12.8–24.0% | 18.3 | 9 |
| R1 | 120 | 52.4% | 45.1–59.8% | 52.4 | 41 |
| P1 | 120 | 10.6% | 6.0–15.8% | 10.6 | 7 |
| T1 | 119 | 79.6% | 72.4–86.3% | 79.6 | 92 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 7.4 | 3.9 to 11.1 | 3.32e-4 | 1.66e-3 |
| Reasoning-time reprojection | C1 − B1 | 120 | 0.8 | -1.8 to 3.2 | 5.69e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | 0.4 | -2.2 to 2.8 | 6.75e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 120 | 0.3 | -2.8 to 3.6 | 1.00e0 | 1.00e0 |
| The seed files | C1 − C0 | 120 | 1.6 | -3.0 to 6.0 | 4.31e-1 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against retrieval-augmented generation | C1 − R1 | 120 | -34.2 | -42.2 to -25.9 | 1.93e-10 | 1.93e-10 |
| Provenance selection against BM25 retrieval, both read as text | P1 − R1 | 120 | -41.8 | -49.3 to -34.1 | 1.52e-13 | 4.56e-13 |
| Provenance memory against tool use | C1 − T1 | 119 | -61.1 | -68.9 to -53.1 | 8.41e-17 | 3.36e-16 |
| Retrieval-augmented generation against the seed files | R1 − A1 | 120 | 41.5 | 33.7 to 49.2 | 2.56e-13 | 5.11e-13 |

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 120 | 120 | 55.0% | 18.3% | 3.7 | 27.2% |
| P1 | 120 | 120 | 2.5% | 0.8% | 3.1 | 32.5% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 120 | 58 | 92.9% | 365.8 | 120 | 0.0 |
| A1 | 120 | 120 | 98.2% | 653.7 | 120 | 0.0 |
| D1 | 120 | 120 | 98.8% | 786.9 | 120 | 0.0 |
| B0 | 120 | 119 | 98.6% | 737.9 | 120 | 0.0 |
| B1 | 120 | 120 | 98.9% | 747.9 | 120 | 0.0 |
| C0 | 120 | 119 | 99.1% | 704.5 | 120 | 0.0 |
| C1 | 120 | 120 | 98.4% | 787.9 | 120 | 0.0 |
| R1 | 120 | 120 | 99.7% | 866.5 | 120 | 0.0 |
| P1 | 120 | 120 | 99.5% | 721.8 | 120 | 0.0 |
| T1 | 119 | 119 | 98.1% | 1551.2 | 119 | 10.6 |

T1 called 10.6 tools an answer on average, over the 119 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 120 | 293 | 9.6% | 92.9% | 10.6% | 24.2% | 73.2% | —% |
| B0 | 120 | 293 | 10.9% | 90.6% | 7.7% | 19.8% | 75.9% | —% |
| B1 | 120 | 293 | 9.2% | 92.6% | 10.5% | 23.9% | 72.9% | —% |
| C0 | 120 | 293 | 10.2% | 96.7% | 7.6% | 19.8% | 77.6% | —% |
| C1 | 120 | 293 | 9.2% | 85.2% | 12.4% | 23.5% | 73.9% | —% |
| R1 | 120 | 293 | 38.9% | 99.1% | 23.5% | 60.1% | 87.5% | —% |
| P1 | 120 | 293 | 1.4% | 100.0% | 9.7% | 13.0% | 81.6% | —% |

## Figure 9.12-3 — question by question

6 questions above the diagonal (C1 > B1), 2 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 14 | 2.4 | 0.0 to 7.1 |
| false | 106 | 0.6 | -2.4 to 3.3 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 94 | 58.5% | 52.5–64.4% |
| false | 506 | 9.7% | 7.7–11.8% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 120 | 15.0% | 15.0% | 15.0% | 9.5 | 0.0% |
| B0 | 120 | 18.3% | 18.3% | 18.3% | 10.0 | 0.0% |
| B1 | 120 | 14.2% | 14.2% | 14.2% | 9.7 | 0.0% |
| C0 | 120 | 15.8% | 15.8% | 15.8% | 16.9 | 0.0% |
| C1 | 120 | 15.0% | 15.0% | 15.0% | 19.2 | 0.0% |

2946 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24755.7.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 14.86 | 16.00 |
| KV arenas held (GiB) | 5.33 | 8.41 |
| Tokens resident | 378504.40 | 591470.00 |
| The same tokens at BF16 (GiB) | 8.73 | 13.64 |
| Effective compression (BF16 / arenas held) | 1.64 | 14.59 |
| Expert zone (GiB) | 33.58 | 61.01 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 219 | 188222 | 1.64× | 6.3% | 12.8% | 5.4% | 21.0% | 0.0% | 10.2% | 0.0% | 12.7% | 0.0% | 31.6% |
| 5–8 | 12 | 330058 | 1.33× | 8.5% | 15.3% | 8.1% | 15.0% | 0.0% | 19.7% | 0.0% | 13.0% | 0.0% | 20.5% |
| 9–12 | 4 | 361362 | 1.64× | 8.4% | 15.2% | 7.9% | 15.4% | 0.0% | 19.3% | 0.0% | 12.8% | 0.0% | 21.0% |
| 13–16 | 2710 | 394121 | 1.65× | 8.6% | 15.5% | 8.1% | 14.7% | 0.1% | 20.2% | 0.0% | 12.9% | 0.0% | 19.9% |
