# Battery-128 analysis

360 answers, 0 failed after every try.

## Figure 9.12-1 — recall by arm

| Arm | Questions | Mean recall | 95% interval | Run means | Full marks |
|---|---:|---:|---|---|---:|
| A1 | 120 | 12.0% | 7.1–17.2% | 12.0 | 7 |
| D1 | 120 | 27.6% | 21.6–33.8% | 27.6 | 11 |
| C1 | 120 | 27.1% | 20.8–33.5% | 27.1 | 14 |

## Figure 9.12-2 — effect sizes (the pre-registered family)

| Contrast | Arms | Questions | Effect (points) | 95% interval | p | p (Holm) |
|---|---|---:|---:|---|---:|---:|
| The memory | C1 − A1 | 120 | 15.1 | 9.7 to 20.7 | 4.24e-6 | 2.12e-5 |
| Reasoning-time reprojection | C1 − B1 | 0 | — | — to — | 1.00e0 | 1.00e0 |
| Continuous against retrieve-once | C1 − D1 | 120 | -0.5 | -4.2 to 3.5 | 8.18e-1 | 1.00e0 |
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
| A1 | 120 | 118 | 97.1% | 670.1 | 120 | 0.0 |
| D1 | 120 | 120 | 98.8% | 904.8 | 120 | 0.0 |
| C1 | 120 | 120 | 99.0% | 944.7 | 120 | 0.0 |

## Table 9.12 — an expected item in view as the answer began

Each expected item of each answer, looked for in the text the model had at its answer's first token: in an answer file's text (the injected turns of its reading, or R1's block of it), or anywhere it was given.

| Arm | Answers | Items | In an answer file's text | Named, when there | Named, when not | Anywhere in view | Named, when anywhere | Answer-file turns placed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1 | 120 | 293 | 23.9% | 75.7% | 13.0% | 36.5% | 73.8% | —% |
| C1 | 120 | 293 | 24.6% | 72.2% | 12.7% | 36.2% | 73.6% | —% |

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
| true | 104 | 44.5% | 37.8–51.0% |
| false | 136 | 14.2% | 9.7–19.1% |

## §6.5 — how the reasoning steers retrieval

| Arm | Answers | Placed at opening | At reasoning's end | For first answer token | Reprojections in thinking | Brought in, of those the opening missed |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 120 | 44.2% | 44.2% | 44.2% | 14.2 | 0.0% |
| B0 | 0 | —% | —% | —% | NaN | —% |
| B1 | 0 | —% | —% | —% | NaN | —% |
| C0 | 0 | —% | —% | —% | NaN | —% |
| C1 | 120 | 42.5% | 42.5% | 42.5% | 25.8 | 0.0% |

423 telemetry samples in `fig_9_6_telemetry.csv` (Figures 9.6-1 to 9.6-3).

## §9.6.9 — the card under load

BF16 bytes per token: 24761.6.

| Under the battery's load | Mean | Peak |
|---|---:|---:|
| Sessions in flight | 15.78 | 16.00 |
| KV arenas held (GiB) | 5.99 | 7.59 |
| Tokens resident | 481485.32 | 619917.00 |
| The same tokens at BF16 (GiB) | 11.10 | 14.30 |
| Effective compression (BF16 / arenas held) | 1.84 | 11.13 |
| Expert zone (GiB) | 33.29 | 46.48 |

| In flight | Samples | Tokens resident | Compression | Q2_A | Q3_0 | Q3_1 | Q4_0 | Q5_0 | Q5_1 | Q8_0 | Q8_KS | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–4 | 5 | 461000 | 1.82× | 9.0% | 16.0% | 8.7% | 14.3% | 21.9% | 0.0% | 12.6% | 0.0% | 17.4% |
| 5–8 | 2 | 521942 | 1.93× | 9.0% | 16.0% | 8.8% | 14.3% | 21.9% | 0.0% | 12.6% | 0.0% | 17.3% |
| 9–12 | 1 | 522402 | 1.92× | 9.0% | 16.0% | 8.8% | 14.3% | 21.9% | 0.0% | 12.6% | 0.0% | 17.3% |
| 13–16 | 414 | 481438 | 1.84× | 9.1% | 16.0% | 8.7% | 14.3% | 22.1% | 0.0% | 12.5% | 0.0% | 17.4% |
