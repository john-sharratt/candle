# Battery-128 analysis

3600 answers, 3 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 120 | 0.5% | 0.1–1.0% | 1.0, 0.4, 0.0 | 0 |
| A1 | 120 | 7.5% | 4.1–11.2% | 8.0, 6.7, 7.7 | 2 |
| D1 | 120 | 33.8% | 28.1–39.4% | 33.9, 33.6, 33.8 | 9 |
| B0 | 120 | 34.0% | 28.2–40.0% | 35.5, 33.3, 33.3 | 14 |
| B1 | 120 | 34.7% | 28.8–40.6% | 34.7, 36.2, 33.1 | 10 |
| C0 | 120 | 34.9% | 29.1–40.9% | 36.7, 33.8, 34.1 | 13 |
| C1 | 120 | 35.1% | 29.2–41.1% | 37.1, 33.6, 34.6 | 12 |
| R1 | 120 | 51.7% | 44.5–58.9% | 51.7, 52.4, 51.0 | 37 |
| P1 | 120 | 19.3% | 14.9–24.1% | 17.1, 21.1, 19.7 | 2 |
| T1 | 119 | 85.4% | 80.3–90.1% | 84.7, 84.0, 87.6 | 82 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 27.6 | 21.9 to 33.5 | 1.87e-12 | 9.35e-12 |
| Reasoning-time reprojection | C1 − B1 | 120 | 0.4 | -1.5 to 2.4 | 7.29e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | 1.3 | -0.7 to 3.5 | 1.88e-1 | 7.53e-1 |
| Reasoning-time reprojection without the seed | C0 − B0 | 120 | 0.9 | -1.0 to 2.8 | 2.24e-1 | 7.53e-1 |
| The seed files | C1 − C0 | 120 | 0.2 | -2.3 to 2.8 | 8.83e-1 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against retrieval-augmented generation | C1 − R1 | 120 | -16.6 | -24.5 to -8.5 | 1.20e-4 | 1.20e-4 |
| Provenance selection against BM25 retrieval, both read as text | P1 − R1 | 120 | -32.4 | -40.0 to -24.8 | 2.01e-11 | 4.03e-11 |
| Provenance memory against tool use | C1 − T1 | 119 | -50.3 | -57.0 to -43.4 | 1.18e-17 | 4.74e-17 |
| Retrieval-augmented generation against the seed files | R1 − A1 | 120 | 44.2 | 36.6 to 51.8 | 6.42e-15 | 1.93e-14 |

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 120 | 360 | 54.2% | 18.3% | 3.7 | 27.0% |
| P1 | 120 | 360 | 20.6% | 0.3% | 4.7 | 21.4% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 360 | 177 | 94.4% | 460.3 | 360 | 0.0 |
| A1 | 360 | 333 | 96.8% | 757.4 | 360 | 0.0 |
| D1 | 360 | 356 | 98.9% | 1136.5 | 360 | 0.0 |
| B0 | 360 | 356 | 99.0% | 1113.6 | 360 | 0.0 |
| B1 | 360 | 356 | 99.0% | 1178.5 | 360 | 0.0 |
| C0 | 360 | 358 | 98.8% | 1151.9 | 360 | 0.0 |
| C1 | 360 | 357 | 99.3% | 1190.2 | 360 | 0.0 |
| R1 | 360 | 360 | 99.9% | 927.3 | 360 | 0.0 |
| P1 | 360 | 360 | 98.9% | 972.5 | 360 | 0.0 |
| T1 | 357 | 357 | 98.8% | 1552.9 | 357 | 10.4 |

T1 called 10.4 tools an answer on average, over the 357 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 879 | 33.8% | 74.4% | 13.7% | 46.1% | 69.9% | —% |
| B0 | 360 | 879 | 34.1% | 73.7% | 13.0% | 44.7% | 69.5% | —% |
| B1 | 360 | 879 | 33.6% | 74.9% | 14.7% | 46.0% | 70.3% | —% |
| C0 | 360 | 879 | 34.8% | 72.2% | 14.3% | 44.9% | 68.9% | —% |
| C1 | 360 | 879 | 34.7% | 72.5% | 15.9% | 46.8% | 69.3% | —% |
| R1 | 360 | 879 | 38.9% | 97.4% | 23.1% | 60.4% | 85.1% | —% |
| P1 | 360 | 879 | 10.6% | 95.7% | 10.7% | 23.5% | 79.2% | —% |

## Figure 9.12-3 — question by question

19 questions above the diagonal (C1 > B1), 17 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 14 | 0.6 | -4.2 to 5.4 |
| false | 106 | 0.4 | -1.6 to 2.4 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 1065 | 48.3% | 46.3–50.4% |
| false | 735 | 14.4% | 12.5–16.3% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 59.4% | 59.4% | 59.4% | 20.7 | 0.0% |
| B0 | 360 | 58.6% | 58.6% | 58.6% | 17.1 | 0.0% |
| B1 | 360 | 57.8% | 57.8% | 57.8% | 22.5 | 0.0% |
| C0 | 360 | 59.7% | 59.7% | 59.7% | 31.1 | 0.0% |
| C1 | 360 | 60.3% | 60.3% | 60.3% | 34.0 | 0.7% |

9811 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24800.9.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.96 | 16.00 |
| KV arenas held (GiB) | 5.77 | 8.52 |
| Tokens resident | 414444.50 | 684267.00 |
| The same tokens at BF16 (GiB) | 9.57 | 15.80 |
| Effective compression (BF16 / arenas held) | 1.66 | 2.71 |
| Expert zone (GiB) | 33.60 | 45.77 |

| In flight | Samples | Tokens resident | Compression | Q1_S | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q4_1 | Q5_0 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 21 | 247875 | 1.23× | 0.0% | 8.5% | 15.3% | 8.2% | 14.8% | 0.0% | 20.0% | 13.3% | 0.0% | 19.9% |
| 5–8 | 8 | 334731 | 1.30× | 0.0% | 8.8% | 15.6% | 8.6% | 14.3% | 0.0% | 21.0% | 13.0% | 0.0% | 18.7% |
| 9–12 | 11 | 338102 | 1.37× | 0.0% | 8.7% | 15.6% | 8.5% | 14.4% | 0.0% | 20.8% | 13.0% | 0.0% | 19.1% |
| 13–16 | 9770 | 414954 | 1.66× | 0.0% | 8.6% | 15.5% | 7.4% | 15.1% | 0.8% | 20.1% | 12.8% | 0.0% | 19.7% |
