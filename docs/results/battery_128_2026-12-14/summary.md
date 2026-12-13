# Battery-128 analysis

204 answers, 0 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| D1 | 52 | 34.3% | 25.5–43.4% | 34.3 | 5 |
| B1 | 52 | 34.6% | 25.5–44.1% | 34.6 | 6 |
| C1 | 52 | 35.9% | 27.1–45.0% | 35.9 | 5 |
| P1 | 48 | 49.8% | 38.4–61.5% | 49.8 | 15 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| Reasoning-time reprojection | C1 − B1 | 52 | 1.3 | -5.4 to 7.7 | 6.82e-1 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 51 | 2.3 | -4.2 to 8.7 | 4.76e-1 | 1.00e0 |
| Reasoning-time reprojection without the seed | C0 − B0 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| The seed files | C1 − C0 | 0 | — | — to — | 1.00e0 | 1.00e0 |

## Figure 9.12-2b — the memory against the baselines (secondary family)

Holm-corrected across this family alone; the pre-registered family above is corrected without it.

No R1 or T1 answers, so no contrast to test.

## The files handed as text — an answer file among them (R1 by BM25, P1 by provenance)

| Arm | Questions | Answers | Answer file retrieved (hit@k) | Top file an answer file (hit@1) | Files per prompt | Files cut at the budget |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 48 | 48 | 58.3% | 25.0% | 6.3 | 15.9% |

## Table 9.12 — grounding and cost by arm

| Arm | Answers | Citing a name | Mean grounding | Mean completion tokens | Tool calls read | Mean tool calls |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 52 | 51 | 99.4% | 1253.8 | 52 | 0.0 |
| B1 | 52 | 52 | 99.3% | 1093.7 | 52 | 0.0 |
| C1 | 52 | 52 | 98.6% | 1140.8 | 52 | 0.0 |
| P1 | 48 | 48 | 99.9% | 939.2 | 48 | 0.0 |

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 52 | 128 | 33.6% | 72.1% | 15.3% | 49.2% | 68.3% | —% |
| B1 | 52 | 128 | 36.7% | 66.0% | 16.0% | 50.0% | 64.1% | —% |
| C1 | 52 | 128 | 41.4% | 69.8% | 13.3% | 54.7% | 64.3% | —% |
| P1 | 48 | 117 | 45.3% | 98.1% | 10.9% | 53.0% | 90.3% | —% |

## Figure 9.12-3 — question by question

6 questions above the diagonal (C1 > B1), 4 below.

## Figure 9.12-4 — where the gain falls (C1 − B1)

| Question names its file | Questions | Gain (points) | 95% interval |
|---|---:|---:|---|
| true | 6 | 2.8 | -16.7 to 25.0 |
| false | 46 | 1.1 | -6.0 to 8.0 |

## Figure 9.12-6 — recall when the answer file is placed

| Answer file placed for the first answer token | Answers | Recall | 95% interval |
|---|---:|---:|---|
| true | 99 | 47.1% | 40.7–53.3% |
| false | 57 | 13.9% | 7.7–20.5% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 52 | 59.6% | 59.6% | 59.6% | 12.9 | 0.0% |
| B0 | 0 | —% | —% | —% | NaN | —% |
| B1 | 52 | 59.6% | 61.5% | 61.5% | 12.8 | 4.8% |
| C0 | 0 | —% | —% | —% | NaN | —% |
| C1 | 52 | 61.5% | 69.2% | 69.2% | 15.7 | 20.0% |

747 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24801.6.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 16.00 | 16.00 |
| KV arenas held (GiB) | 8.35 | 14.45 |
| Tokens resident | 644063.68 | 1261190.00 |
| The same tokens at BF16 (GiB) | 14.88 | 29.13 |
| Effective compression (BF16 / arenas held) | 1.74 | 2.25 |
| Expert zone (GiB) | 30.24 | 50.10 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q5_0 | Q8_0 | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13–16 | 747 | 644064 | 1.74× | 9.1% | 16.0% | 8.7% | 14.4% | 22.1% | 12.4% | 17.4% |
