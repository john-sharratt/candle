# Battery-128 analysis

360 answers, 6 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A1 | 118 | 8.4% | 4.5–12.7% | 8.4 | 3 |
| D1 | 118 | 32.4% | 26.3–38.6% | 32.4 | 13 |
| C1 | 118 | 33.1% | 26.7–39.6% | 33.1 | 16 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 118 | 24.7 | 18.6 to 31.2 | 1.53e-9 | 7.63e-9 |
| Reasoning-time reprojection | C1 − B1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 118 | 0.7 | -3.0 to 4.3 | 8.64e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| The seed files | C1 − C0 | 0 | — | — to — | 1.00e0 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

No R1 or T1 answers, so no contrast to test.

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

No R1 or P1 answers.

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 118 | 115 | 95.5% | 752.5 | 118 | 0.0 |
| D1 | 118 | 115 | 98.7% | 1037.7 | 118 | 0.0 |
| C1 | 118 | 117 | 99.2% | 1089.2 | 118 | 0.0 |

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 118 | 289 | 28.0% | 75.3% | 15.4% | 41.5% | 70.0% | —% |
| C1 | 118 | 289 | 28.7% | 72.3% | 17.0% | 43.6% | 68.3% | —% |

## Figure 9.12-3 — question by question

0 questions above the diagonal (C1 > B1), 0 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 0 | — | — to — |
| false | 0 | — | — to — |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 119 | 47.5% | 41.9–53.4% |
| false | 117 | 17.7% | 12.3–23.6% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 118 | 49.2% | 49.2% | 49.2% | 17.7 | 0.0% |
| B0 | 0 | —% | —% | —% | NaN | —% |
| B1 | 0 | —% | —% | —% | NaN | —% |
| C0 | 0 | —% | —% | —% | NaN | —% |
| C1 | 118 | 51.7% | 51.7% | 51.7% | 29.7 | 0.0% |

443 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24848.7.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.81 | 16.00 |
| KV arenas held (GiB) | 5.82 | 7.47 |
| Tokens resident | 462974.71 | 609215.00 |
| The same tokens at BF16 (GiB) | 10.71 | 14.10 |
| Effective compression (BF16 / arenas held) | 1.82 | 2.18 |
| Expert zone (GiB) | 33.36 | 55.44 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q5_0 | Q8_0 | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 2 | 428216 | 1.66× | 9.1% | 16.0% | 8.7% | 14.6% | 22.0% | 12.3% | 17.3% |
| 5–8 | 3 | 496526 | 1.86× | 9.1% | 16.1% | 8.8% | 14.6% | 22.0% | 12.3% | 17.2% |
| 9–12 | 4 | 516018 | 1.88× | 9.1% | 16.1% | 8.8% | 14.6% | 22.0% | 12.4% | 17.2% |
| 13–16 | 433 | 462413 | 1.82× | 9.1% | 16.0% | 8.7% | 14.5% | 22.0% | 12.4% | 17.3% |
