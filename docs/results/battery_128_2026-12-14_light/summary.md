# Battery-128 analysis

120 answers, 0 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| C1 | 120 | 36.7% | 30.6–43.0% | 36.7 | 16 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| Reasoning-time reprojection | C1 − B1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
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
| C1 | 120 | 120 | 99.2% | 1171.7 | 120 | 0.0 |

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1 | 120 | 293 | 41.0% | 67.5% | 15.0% | 54.3% | 61.6% | —% |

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
| true | 78 | 48.9% | 42.2–56.0% |
| false | 42 | 14.1% | 6.3–23.2% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 0 | —% | —% | —% | NaN | —% |
| B0 | 0 | —% | —% | —% | NaN | —% |
| B1 | 0 | —% | —% | —% | NaN | —% |
| C0 | 0 | —% | —% | —% | NaN | —% |
| C1 | 120 | 60.0% | 65.0% | 65.0% | 13.1 | 12.5% |

302 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24793.7.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 14.78 | 16.00 |
| KV arenas held (GiB) | 14.69 | 17.98 |
| Tokens resident | 1274810.90 | 1640567.00 |
| The same tokens at BF16 (GiB) | 29.44 | 37.88 |
| Effective compression (BF16 / arenas held) | 1.96 | 2.17 |
| Expert zone (GiB) | 22.71 | 45.78 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q5_0 | Q8_0 | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 15 | 1020338 | 1.59× | 9.1% | 16.0% | 8.8% | 14.5% | 22.1% | 12.3% | 17.3% |
| 5–8 | 8 | 1330462 | 2.01× | 9.1% | 16.0% | 8.8% | 14.6% | 22.0% | 12.3% | 17.2% |
| 9–12 | 13 | 1288906 | 2.04× | 9.0% | 16.0% | 8.8% | 14.6% | 22.0% | 12.3% | 17.2% |
| 13–16 | 265 | 1286844 | 1.98× | 9.0% | 16.1% | 8.8% | 14.6% | 22.1% | 12.3% | 17.1% |
