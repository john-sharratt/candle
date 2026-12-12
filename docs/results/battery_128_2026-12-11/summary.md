# Battery-128 analysis

3602 answers, 2 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 120 | 0.5% | 0.1–1.1% | 0.4, 0.7, 0.4 | 0 |
| A1 | 120 | 6.9% | 3.5–10.8% | 6.2, 7.0, 7.6 | 2 |
| D1 | 120 | 32.2% | 26.2–38.3% | 30.3, 31.9, 34.4 | 12 |
| B0 | 120 | 31.4% | 25.7–37.4% | 32.0, 28.7, 33.5 | 10 |
| B1 | 120 | 32.5% | 26.6–38.5% | 31.9, 33.8, 31.8 | 13 |
| C0 | 120 | 32.9% | 27.2–38.8% | 33.1, 33.3, 32.4 | 11 |
| C1 | 120 | 33.2% | 27.2–39.3% | 32.4, 32.4, 35.0 | 12 |
| R1 | 120 | 53.0% | 45.8–60.3% | 52.4, 52.7, 54.0 | 38 |
| P1 | 120 | 15.8% | 11.6–20.3% | 15.2, 14.7, 17.5 | 3 |
| T1 | 120 | 83.4% | 78.4–88.2% | 82.1, 83.6, 84.6 | 79 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 26.3 | 20.9 to 32.0 | 2.48e-12 | 1.24e-11 |
| Reasoning-time reprojection | C1 − B1 | 120 | 0.7 | -1.4 to 2.8 | 6.46e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | 1.0 | -0.9 to 3.2 | 5.89e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 120 | 1.5 | -0.3 to 3.3 | 1.91e-1 | 7.62e-1 |
| The seed files | C1 − C0 | 120 | 0.3 | -2.3 to 2.9 | 9.28e-1 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against retrieval-augmented generation | C1 − R1 | 120 | -19.8 | -27.5 to -12.0 | 7.71e-6 | 7.71e-6 |
| Provenance selection against BM25 retrieval, both read as text | P1 − R1 | 120 | -37.2 | -44.6 to -29.8 | 1.77e-13 | 3.55e-13 |
| Provenance memory against tool use | C1 − T1 | 120 | -50.2 | -57.3 to -43.1 | 3.07e-17 | 1.23e-16 |
| Retrieval-augmented generation against the seed files | R1 − A1 | 120 | 46.1 | 38.7 to 53.4 | 3.44e-15 | 1.03e-14 |

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 120 | 360 | 54.2% | 18.3% | 3.7 | 26.9% |
| P1 | 120 | 360 | 13.9% | 0.0% | 4.7 | 21.2% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 360 | 184 | 91.6% | 470.7 | 360 | 0.0 |
| A1 | 360 | 341 | 96.5% | 758.2 | 360 | 0.0 |
| D1 | 360 | 357 | 98.8% | 1059.6 | 360 | 0.0 |
| B0 | 360 | 359 | 98.9% | 1116.8 | 360 | 0.0 |
| B1 | 360 | 354 | 98.8% | 1155.6 | 360 | 0.0 |
| C0 | 360 | 358 | 98.6% | 1144.4 | 360 | 0.0 |
| C1 | 360 | 352 | 98.8% | 1038.9 | 360 | 0.0 |
| R1 | 360 | 359 | 99.6% | 927.0 | 360 | 0.0 |
| P1 | 360 | 360 | 99.2% | 953.9 | 360 | 0.0 |
| T1 | 360 | 360 | 98.8% | 1649.7 | 360 | 11.2 |

T1 called 11.2 tools an answer on average, over the 360 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 879 | 28.0% | 73.6% | 16.1% | 41.4% | 71.7% | —% |
| B0 | 360 | 879 | 27.6% | 75.7% | 14.2% | 38.5% | 72.8% | —% |
| B1 | 360 | 879 | 27.8% | 77.5% | 15.3% | 40.6% | 72.8% | —% |
| C0 | 360 | 879 | 28.1% | 78.5% | 14.6% | 39.4% | 75.1% | —% |
| C1 | 360 | 879 | 27.6% | 79.8% | 15.7% | 40.8% | 75.8% | —% |
| R1 | 360 | 879 | 39.2% | 97.7% | 24.7% | 60.8% | 87.1% | —% |
| P1 | 360 | 879 | 6.8% | 98.3% | 10.3% | 19.0% | 80.2% | —% |

## Figure 9.12-3 — question by question

20 questions above the diagonal (C1 > B1), 15 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 14 | 4.0 | -4.0 to 11.1 |
| false | 106 | 0.3 | -1.9 to 2.5 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 911 | 48.2% | 46.1–50.3% |
| false | 889 | 16.4% | 14.5–18.3% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 50.8% | 50.8% | 50.8% | 14.2 | 0.0% |
| B0 | 360 | 49.7% | 49.7% | 49.7% | 11.4 | 0.0% |
| B1 | 360 | 50.6% | 50.6% | 50.6% | 15.0 | 0.0% |
| C0 | 360 | 51.1% | 51.4% | 51.4% | 20.6 | 0.6% |
| C1 | 360 | 50.6% | 50.6% | 50.6% | 20.6 | 0.0% |

9889 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24837.1.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.47 | 16.00 |
| KV arenas held (GiB) | 5.53 | 8.64 |
| Tokens resident | 381521.19 | 642885.00 |
| The same tokens at BF16 (GiB) | 8.83 | 14.87 |
| Effective compression (BF16 / arenas held) | 1.59 | 5.63 |
| Expert zone (GiB) | 30.93 | 59.10 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 342 | 136000 | 1.43× | 6.8% | 12.4% | 5.6% | 20.8% | 0.0% | 10.7% | 0.0% | 12.6% | 0.0% | 31.1% |
| 5–8 | 14 | 315181 | 1.25× | 8.8% | 15.5% | 8.3% | 14.4% | 0.0% | 20.5% | 0.0% | 13.2% | 0.0% | 19.3% |
| 9–12 | 10 | 398093 | 1.33× | 8.8% | 15.5% | 8.3% | 14.5% | 0.0% | 20.5% | 0.0% | 13.1% | 0.0% | 19.3% |
| 13–16 | 9521 | 390421 | 1.60× | 8.6% | 15.5% | 4.1% | 15.0% | 4.0% | 20.2% | 0.0% | 12.9% | 0.0% | 19.7% |
