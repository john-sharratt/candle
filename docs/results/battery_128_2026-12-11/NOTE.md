# Battery-128, 2026-12-11: the full battery after the seal write-order fix

Every arm of the battery (120 questions, the eight retired left out, three runs each), run on
BlackWorld at `1103a29ce`. That build carries `de25a30aa`: a knowledge-base section's signatures
are written only after its chunks, so an interrupted seal can no longer leave signatures over
chunks the log lacks. It also carries `4fd7e5c7f`: the selection pool admits a section only when
its stored chunks cover its signatures' tokens. The telemetry (`telemetry.jsonl`,
`fig_9_6_telemetry.csv`) stays off the repository.

**The memory arms hold at the 12-10 no-tools level.**

| Arm | Recall |
|---|---:|
| C1 | 33.2% |
| C0 | 32.9% |
| B1 | 32.5% |
| D1 | 32.2% |
| B0 | 31.4% |

The 12-10 no-tools run had C1 at 33.1% and D1 at 32.4%. A1 fell to 6.9%, from 8.4%.

The memory's effect, C1 − A1, is +26.3 points (20.9 to 32.0, Holm p 1.2e-11).

None of the other pre-registered contrasts is distinguishable from zero:

| Contrast | Effect (points) | 95% interval |
|---|---:|---:|
| C1 − B1 | +0.7 | −1.4 to 2.8 |
| C1 − D1 | +1.0 | −0.9 to 3.2 |
| C0 − B0 | +1.5 | −0.3 to 3.3 |
| C1 − C0 | +0.3 | −2.3 to 2.9 |

**Selection is where the gap is, not reasoning-time reprojection.** Every memory arm places an
answer file for the first answer token on about 50% of its answers. That placement is already
made at the opening: reprojections in thinking bring in 0–0.6% of the answer files the opening
missed. With an answer file placed, recall is 48.2%; without one, 16.4%.

**The baselines.**

| Arm | 12-11 | Earlier run |
|---|---:|---|
| R1 (BM25, read as text) | 53.0% | 51.0% (12-05) |
| P1 (provenance selection, read as text) | 15.8% | — |
| T1 (tool use) | 83.4% | 85.3% (12-05), 79.6% (12-07) |

Against the memory, C1 − R1 is −19.8 points and C1 − T1 is −50.2. P1's selection puts an answer
file among its texts on 13.9% of answers, against BM25's 54.2%.

**d22 and t31 now answer under every arm.** On 12-10 they failed at selection on the half-sealed
growth_policy.rs section, which the pool now leaves out.

**Two failures, both retried and answered.** T1 on a16, runs 1 and 2, timed out at the client
during the run; on a second launch both answered (4,140 and 14,193 tokens). Their failed lines
stay in `answers.jsonl` and the analysis reads the answered ones.

**`census_start.json` is from the second launch.** It was taken when that launch began, after
the run, not at the start of the battery; the first launch's start census was overwritten.
`census_end.json` is the end of the battery.
