# Battery-128 analysis

1792 answers, 0 failed after every try or refused. Left out of the file's answers: 0 asked again later in it, 0 to a question the battery words otherwise, 0 scored by another key, 0 of questions the battery does not ask.

Every arm's mean and every paired difference is over the 128 questions every arm answered (questions answered, by arm: A0 128, A1 128, D1 128, B0 128, B1 128, C0 128, C1 128, T1 128); 0 answers of other questions are left out.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A0 | 128 | 1.2% | 0.0–3.1% | 1.2 | 1 |
| A1 | 128 | 1.6% | 0.6–2.8% | 1.7, 2.2, 0.9 | 0 |
| D1 | 128 | 49.9% | 43.2–56.8% | 49.9 | 37 |
| B0 | 128 | 46.1% | 39.2–52.8% | 46.1 | 32 |
| B1 | 128 | 48.3% | 41.3–55.3% | 48.3 | 38 |
| C0 | 128 | 49.5% | 42.8–56.1% | 49.5 | 35 |
| C1 | 128 | 53.0% | 47.4–58.5% | 52.1, 53.3, 53.6 | 20 |
| T1 | 128 | 99.3% | 98.7–99.8% | 98.8, 99.5, 99.6 | 122 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 128 | 51.4 | 45.8 to 56.9 | 1.04e-19 | 5.20e-19 |
| Reasoning-time reprojection | C1 − B1 | 128 | 4.7 | 0.5 to 9.1 | 4.59e-2 | 1.84e-1 |
| Continuous against retrieve-once | C1 − D1 | 128 | 3.1 | -1.4 to 7.6 | 2.98e-1 | 5.96e-1 |
| Reasoning-time reprojection without the seed | C0 − B0 | 128 | 3.4 | -2.5 to 9.1 | 3.76e-1 | 5.96e-1 |
| The seed files | C1 − C0 | 128 | 3.6 | -1.2 to 8.3 | 1.43e-1 | 4.29e-1 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| Provenance memory against tool use | C1 − T1 | 128 | -46.3 | -52.0 to -40.8 | 1.47e-19 | 1.47e-19 |

## The files handed as text — an answer file among them (R1 by BM25, R2 by BM25 to the memory's budget, P1 by provenance)

No R1, R2 or P1 answers.

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 128 | 82 | 95.2% | 743.4 | 128 | 0.0 |
| A1 | 384 | 327 | 96.3% | 818.4 | 384 | 0.0 |
| D1 | 128 | 124 | 97.8% | 1450.5 | 128 | 0.0 |
| B0 | 128 | 124 | 96.1% | 1355.2 | 128 | 0.0 |
| B1 | 128 | 126 | 98.5% | 1459.1 | 128 | 0.0 |
| C0 | 128 | 128 | 98.0% | 1410.4 | 128 | 0.0 |
| C1 | 384 | 372 | 98.6% | 1441.1 | 384 | 0.0 |
| T1 | 384 | 384 | 98.4% | 2039.2 | 384 | 11.5 |

T1 called 11.5 tools an answer on average, over the 384 answers whose calls were read back.

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 128 | 309 | 45.0% | 87.8% | 18.8% | 60.5% | 80.7% | —% |
| B0 | 128 | 309 | 45.6% | 78.0% | 19.6% | 60.5% | 75.9% | —% |
| B1 | 128 | 309 | 45.0% | 82.7% | 21.2% | 60.2% | 79.6% | —% |
| C0 | 128 | 309 | 64.7% | 70.0% | 11.9% | 77.0% | 63.9% | —% |
| C1 | 384 | 927 | 68.4% | 70.5% | 14.3% | 78.5% | 66.3% | —% |

## Figure 9.12-8 — recall and time by arm

| Arm | Questions | Recall | Median seconds | Mean seconds | Mean tool calls |
|---|---:|---:|---:|---:|---:|
| C1 | 128 | 53.0% | 176 | 206 | 0.0 |
| T1 | 128 | 99.3% | 357 | 378 | 11.5 |

C1 − T1: -172 seconds an answer over 128 questions, 95% interval -199 to -145.

## Figure 9.12-3 — question by question

41 questions above the diagonal (C1 > B1), 28 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 16 | -1.2 | -13.0 to 10.8 |
| false | 112 | 5.6 | 1.2 to 10.3 |

## Figure 9.12-6 — recall when the answer file is placed

The interval resamples questions, each with all its answers.

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 657 | 62.9% | 58.0–67.7% |
| false | 239 | 16.2% | 9.0–24.5% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 128 | 61.7% | 61.7% | 61.7% | 0.0 | 0.0% |
| B0 | 128 | 61.7% | 61.7% | 61.7% | 0.0 | 0.0% |
| B1 | 128 | 61.7% | 61.7% | 61.7% | 0.0 | 0.0% |
| C0 | 128 | 60.9% | 78.9% | 78.9% | 19.0 | 46.0% |
| C1 | 384 | 61.7% | 83.1% | 83.1% | 23.7 | 56.5% |

3305 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 22773.0.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.87 | 16.00 |
| KV arenas held (GiB) | 17.10 | 23.22 |
| Tokens resident | 1529190.73 | 2337412.00 |
| The same tokens at BF16 (GiB) | 32.43 | 49.57 |
| Effective compression (BF16 / arenas held) | 1.88 | 2.24 |
| Expert zone (GiB) | 29.21 | 31.71 |

| In flight | Samples | Tokens resident | Compression | Q3_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 13 | 762696 | 0.99× | 16.7% | 10.3% | 8.1% | 22.5% | 6.8% | 13.4% | 22.2% |
| 5–8 | 19 | 818192 | 1.05× | 16.6% | 10.5% | 8.1% | 22.2% | 6.7% | 13.4% | 22.5% |
| 9–12 | 5 | 1213943 | 1.42× | 17.2% | 9.4% | 8.1% | 23.8% | 7.2% | 13.4% | 21.0% |
| 13–16 | 3267 | 1536858 | 1.89× | 17.2% | 9.8% | 8.1% | 23.3% | 7.0% | 13.3% | 21.3% |
