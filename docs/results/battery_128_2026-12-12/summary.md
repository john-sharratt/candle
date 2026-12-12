# Battery-128 analysis

3604 answers, 4 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 120 | 0.5% | 0.1–1.1% | 0.4, 0.4, 0.7 | 0 |
| A1 | 120 | 7.5% | 4.1–11.1% | 6.7, 8.4, 7.2 | 2 |
| D1 | 120 | 34.6% | 28.7–40.5% | 34.8, 34.0, 35.1 | 10 |
| B0 | 120 | 33.0% | 27.2–38.9% | 32.9, 32.1, 34.0 | 11 |
| B1 | 120 | 33.4% | 27.7–39.3% | 34.2, 32.8, 33.4 | 11 |
| C0 | 120 | 32.0% | 26.3–37.8% | 31.2, 33.0, 31.9 | 10 |
| C1 | 120 | 33.4% | 27.6–39.4% | 31.0, 35.4, 33.8 | 12 |
| R1 | 120 | 52.5% | 45.2–59.7% | 52.4, 52.3, 52.8 | 39 |
| P1 | 120 | 18.1% | 13.9–22.6% | 17.1, 17.4, 19.8 | 2 |
| T1 | 120 | 83.4% | 78.2–88.1% | 83.3, 81.9, 84.9 | 78 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 26.0 | 20.3 to 31.7 | 3.92e-12 | 1.96e-11 |
| Reasoning-time reprojection | C1 − B1 | 120 | -0.0 | -2.3 to 2.3 | 9.50e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | -1.2 | -3.3 to 0.8 | 2.54e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 120 | -1.0 | -3.2 to 1.2 | 7.40e-1 | 1.00e0 |
| The seed files | C1 − C0 | 120 | 1.4 | -0.9 to 3.8 | 3.90e-1 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against retrieval-augmented generation | C1 − R1 | 120 | -19.1 | -26.8 to -11.2 | 7.59e-6 | 7.59e-6 |
| Provenance selection against BM25 retrieval, both read as text | P1 − R1 | 120 | -34.4 | -42.4 to -26.4 | 6.69e-12 | 1.34e-11 |
| Provenance memory against tool use | C1 − T1 | 120 | -49.9 | -56.9 to -42.9 | 2.57e-17 | 1.03e-16 |
| Retrieval-augmented generation against the seed files | R1 − A1 | 120 | 45.0 | 37.5 to 52.6 | 3.70e-15 | 1.11e-14 |

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| R1 | 120 | 360 | 54.2% | 18.3% | 3.7 | 26.9% |
| P1 | 120 | 360 | 19.7% | 0.0% | 4.6 | 21.5% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 360 | 189 | 89.7% | 465.0 | 360 | 0.0 |
| A1 | 360 | 339 | 97.0% | 802.2 | 360 | 0.0 |
| D1 | 360 | 355 | 99.0% | 1122.6 | 360 | 0.0 |
| B0 | 360 | 356 | 99.0% | 1083.0 | 360 | 0.0 |
| B1 | 360 | 352 | 99.2% | 1173.5 | 360 | 0.0 |
| C0 | 360 | 360 | 99.1% | 1110.4 | 360 | 0.0 |
| C1 | 360 | 353 | 98.5% | 1185.4 | 360 | 0.0 |
| R1 | 360 | 359 | 99.7% | 931.4 | 360 | 0.0 |
| P1 | 360 | 360 | 99.4% | 967.3 | 360 | 0.0 |
| T1 | 360 | 360 | 98.5% | 1713.0 | 360 | 11.2 |

T1 called 11.2 tools an answer on average, over the 360 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 879 | 34.0% | 71.2% | 16.0% | 46.3% | 68.6% | —% |
| B0 | 360 | 879 | 33.6% | 70.8% | 13.7% | 43.7% | 67.4% | —% |
| B1 | 360 | 879 | 33.9% | 69.8% | 15.3% | 46.2% | 67.2% | —% |
| C0 | 360 | 879 | 33.9% | 68.8% | 12.9% | 44.3% | 66.1% | —% |
| C1 | 360 | 879 | 33.6% | 70.2% | 15.2% | 45.7% | 68.2% | —% |
| R1 | 360 | 879 | 39.2% | 96.8% | 24.2% | 60.8% | 86.0% | —% |
| P1 | 360 | 879 | 9.3% | 96.3% | 10.7% | 21.7% | 79.6% | —% |

## Figure 9.12-3 — question by question

19 questions above the diagonal (C1 > B1), 23 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 14 | -2.6 | -6.2 to 0.8 |
| false | 106 | 0.3 | -2.2 to 2.9 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 1104 | 44.0% | 41.9–45.9% |
| false | 696 | 16.4% | 14.3–18.5% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 360 | 61.9% | 61.9% | 61.9% | 18.1 | 0.0% |
| B0 | 360 | 61.1% | 61.1% | 61.1% | 15.6 | 0.0% |
| B1 | 360 | 62.2% | 61.9% | 61.9% | 19.6 | 0.0% |
| C0 | 360 | 60.3% | 60.6% | 60.6% | 26.3 | 0.7% |
| C1 | 360 | 61.1% | 61.1% | 61.1% | 30.8 | 0.0% |

9720 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24796.0.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.66 | 16.00 |
| KV arenas held (GiB) | 6.13 | 9.33 |
| Tokens resident | 445303.45 | 686954.00 |
| The same tokens at BF16 (GiB) | 10.28 | 15.86 |
| Effective compression (BF16 / arenas held) | 1.67 | 21.05 |
| Expert zone (GiB) | 33.21 | 61.01 |

| In flight | Samples | Tokens resident | Compression | Q1_S | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 224 | 255962 | 1.69× | 11.6% | 6.1% | 12.5% | 2.2% | 21.9% | 0.0% | 9.3% | 0.0% | 12.3% | 0.0% | 24.2% |
| 5–8 | 17 | 264547 | 1.20× | 0.0% | 8.6% | 15.3% | 8.1% | 14.7% | 0.0% | 19.9% | 0.0% | 13.1% | 0.0% | 20.3% |
| 9–12 | 8 | 362344 | 1.58× | 0.0% | 8.7% | 15.6% | 8.4% | 14.4% | 0.0% | 20.7% | 0.0% | 12.9% | 0.0% | 19.2% |
| 13–16 | 9446 | 450189 | 1.67× | 0.0% | 8.6% | 15.5% | 8.1% | 15.0% | 0.1% | 20.2% | 0.0% | 12.8% | 0.0% | 19.6% |
