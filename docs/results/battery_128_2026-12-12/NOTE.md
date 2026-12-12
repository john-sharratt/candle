# Battery-128, 2026-12-12: the full battery on the live-record pool

Every arm of the battery (120 questions, the eight retired left out, three runs each), run on
BlackWorld. The selection pool takes only sections a live file record names (`5379874c3`): on
BlackWorld 9,405 of 32,169 pool sections belonged to no live record — older versions of files
that still exist, deleted files, superseded folder listings, journal versions and earlier seals —
and competed with the live version for its file's budget. The first ~584 answers ran on
`f103a5330`, the rest on `39b8aea24`, which adds the D18 sweep that retires those streams; its
deploy restarted motherd mid-run and the battery asked again without spending a try. Both builds
select from the same filtered pool. The telemetry (`telemetry.jsonl`, `fig_9_6_telemetry.csv`)
stays off the repository.

**Placement rose by ten points; recall did not move.**

| Arm | Answer file placed, 12-11 | 12-12 | Recall, 12-11 | 12-12 |
|---|---:|---:|---:|---:|
| C1 | 50.6% | 61.1% | 33.2% | 33.4% |
| C0 | 51.4% | 60.6% | 32.9% | 32.0% |
| B1 | 50.6% | 61.9% | 32.5% | 33.4% |
| B0 | 49.7% | 61.1% | 31.4% | 33.0% |
| D1 | 50.8% | 61.9% | 32.2% | 34.6% |

An expected item lies in an answer file's text the model holds for C1 on 33.6% of items, from
27.6%. P1, the same selection read as text, puts an answer file among its texts on 19.7% of
answers, from 13.9%, and its recall rose to 18.1% from 15.8%.

The newly placed answers do not convert. Recall with an answer file placed fell to 44.0% (1,104
answers) from 48.2% (911); without one it held at 16.4%. When an expected item is in an answer
file's text, C1 names it 70.2% of the time, from 79.8%. The answer files the old versions had
crowded out are the ones the model reads least well: selection is no longer the whole gap —
reading the placed file as K/V is.

**The pre-registered contrasts.** The memory's effect, C1 − A1, is +26.0 points (20.3 to 31.7,
Holm p 2.0e-11). None of the others is distinguishable from zero:

| Contrast | Effect (points) | 95% interval |
|---|---:|---|
| C1 − B1 | −0.0 | −2.3 to 2.3 |
| C1 − D1 | −1.2 | −3.3 to 0.8 |
| C0 − B0 | −1.0 | −3.2 to 1.2 |
| C1 − C0 | +1.4 | −0.9 to 3.8 |

Reprojections in thinking still bring in 0–0.7% of the answer files the opening missed.

**The baselines.** R1 52.5% (53.0% on 12-11), T1 83.4% (83.4%), A1 7.5% (6.9%). C1 − R1 is
−19.1 points, C1 − T1 −49.9.

**Four failures, all retried and answered.** Four T1 answers timed out at the client during the
run (runs 1, 2, 2 and 3); a second launch answered all four (2,123 to 29,892 completion tokens).
Their failed lines stay in `answers.jsonl` and the analysis reads the answered ones.

**`census_start.json` is from the second launch**, taken after the run; the first launch's start
census was overwritten. `census_end.json` is the end of the run.
