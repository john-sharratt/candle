# Two-phase selection on the battery — the scan, then phase locks, 2026-12-01

`docs/provenance_score_normalization.md` §7.3 and `provenance_hit_maps_2026-12-01.md` found two
things:
- the scan's bag-of-tokens score can make a candidate set but not a selection;
- a true hit's strongest evidence is an ordered run (a phase lock) where a false hit's is a lone
  spike.

This measures the two-phase selection that follows, on the real substrate:
- what depth phase 1 must reach;
- what phase 2's lock features add, in which combination;
- what each phase costs.

## 1. Method

`provenance_gates rerank` runs on the 56 battery questions probed so far (d01–d43, t01–t13). It
uses BlackWorld's substrate: 10,596 code-reading files, 18,508 sections, daemon build 5919.

- **Phase 1** is the scan on the daemon's GPU gallery. Each question's three windows are scored
  against every section:
  - its words;
  - the first 64 reasoning tokens;
  - up to 256 reasoning tokens.

  Each raw score is read per √(window signatures) and summed over the windows. A file takes its
  best section. Every file is ranked, and every answer file's rank is kept.
- **Phase 2** reads each question's top 300 files, and every answer file wherever it ranks, by
  their phase locks (`phase_lock.rs`). Each section of the file is read against the question's
  words and against its reasoning:
  - agreement over fold groups 1–2, standardised per matrix;
  - the 7-token diagonal-minus-anti-diagonal filter, edges left out.

  The features, with the file taking the section with the strongest point:
  - the strongest filtered point (peak);
  - the locked run through it;
  - the longest locked run;
  - the count of locked runs of 8 or more (long runs).

  A run is at or above the matrix's own 99th percentile.

A note on the run measure, from its tests: the filter smears a lone spike along its diagonal for
up to the kernel's 7 tokens, so only a run of 8 or more is evidence of order.

## 2. Phase 1: how deep the cut must reach

| Top K files of 10,596 | 1 | 5 | 10 | 30 | 100 | 300 | 1,000 | all |
|---|---|---|---|---|---|---|---|---|
| questions with an answer file inside | 9% | 39% | 54% | 64% | 73% | 84% | 93% | 100% |
| answer files inside | 3% | 20% | 29% | 42% | 53% | 66% | 76% | 100% |

- The best answer's phase-1 rank is 3 / 9 / 117 / 584 at the 25th, 50th, 75th and 90th
  percentiles; the worst is 8,810.
- Transitive questions sit high (median best rank 4; 12 of 13 within 300). Direct questions,
  which name an identifier, sit lower (median 15; 35 of 43 within 300).
- **Holding every positive takes the whole kind.** Some answers score at or near zero on the
  scan and rank among the ties at the bottom.
- A cut keeps 84% of questions at 300 and 93% at 1,000. That is the trade the cut makes against
  phase 2's cost (§4).

## 3. Phase 2: the formula

Each question's top 300 phase-1 files are re-ranked. That covers 47 of the 56 questions; the
other 9 have no answer inside the cut. Reported per question is where its best answer file
lands.

| Formula | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| phase 1 alone | 0.11 | 0.32 | 0.47 | 0.64 | 0.262 |
| question peak alone | 0.11 | 0.32 | 0.32 | 0.43 | 0.228 |
| question long runs alone | 0.15 | 0.26 | 0.45 | 0.49 | 0.258 |
| question peak × run through it | 0.17 | 0.34 | 0.40 | 0.51 | 0.283 |
| reasoning peak alone | 0.11 | 0.13 | 0.26 | 0.32 | 0.170 |
| z(phase 1) + z(question peak) | 0.13 | 0.40 | 0.57 | 0.72 | 0.306 |
| z(phase 1) + z(question peak) + 0.5 z(question long runs) | 0.17 | — | 0.57 | **0.77** | 0.334 |
| z(phase 1) + z(question peak, only on a run of 8+) | 0.19 | — | 0.47 | 0.68 | 0.333 |
| z(phase 1) + z(question peak ÷ its extension's mean) | 0.11 | — | 0.43 | 0.64 | 0.245 |
| z(phase 1) + w·(z(question peak) + z(reasoning peak)), w 0.25–2 | 0.09–0.13 | 0.34–0.43 | 0.43–0.55 | 0.62–0.74 | 0.269–0.283 |
| **reciprocal rank fusion of phase 1, question peak, question long runs (k = 60)** | **0.34** | — | **0.64** | 0.70 | **0.454** |
| reciprocal rank fusion of phase 1, question peak (k = 60) | 0.30 | — | 0.55 | 0.66 | 0.418 |

z is a z-score among the question's candidates.

- **The question window's locks add to phase 1; the reasoning window's do not.** On reasoning,
  prose and YAML lock with the model's own prose (§5.4 of the hit maps).
- **Fusing by rank beats fusing by score at the top.** Reciprocal rank fusion triples hit@1 (0.11
  → 0.34) and lifts MRR from 0.262 to 0.454. The z-sum with long runs is best at hit@10 (0.77
  against 0.64).
- **A shallower cut makes phase 2's job easier.** At K = 30, z(phase 1) + z(question peak) puts
  the answer in the top 10 for 94% of the 36 questions whose answer survived the cut, against 83%
  for phase 1 alone. At K = 300 the figures are 72% and 64% of 47.

End to end, over all 56 questions (an answer must survive the cut and then be re-ranked up):

| Final top N | phase 1 alone | cut 300 + reciprocal rank fusion | cut 300 + z-sum with long runs |
|---|---|---|---|
| 1 | 9% | 29% | 14% |
| 5 | 39% | 54% | 48% |
| 10 | 54% | 59% | 65% |

**Limits.**
- n = 47 re-ranked questions, mostly direct ones.
- About twenty formulas were tried on the same questions, so the best row is optimistic.
- The fusion constant (k = 60) is the convention, not fitted. The z weights were not fitted
  either.
- The held-out check is the battery's other 96 questions, probed and run through the same
  command unchanged.

## 4. Cost and where it runs

Measured on BlackWorld (RTX PRO 5000) with the harness:

| Step | Measured | Where |
|---|---|---|
| phase 1: 168 probes × 18,508 sections | 3.7 s total, including HTTP and JSON of every section's score | daemon GPU scan |
| reading 5,843 files' sections from the substrate | 11.3 s | host, once per run |
| phase 2: 16,849 (question, file) reads, 2 windows each | 149.8 s, 8.9 ms a candidate across the CPU's cores | host |

- Phase 2 on the host costs about 2.7 s a question at K = 300, and 0.27 s at K = 30. That is
  fine for this measurement and far too slow for a reprojection, which runs every 64 decode
  tokens.
- Phase 2 is the scan's own work in another shape. The pairwise agreement is the same sign-XOR
  popcount the BDP kernels already do. The scan covers 3.4 M tokens × 256 probe tokens in about
  18 ms (`provenance_scoring_lab_2026-11-16.md` §5); phase 2 at K = 300 is about 750 sections ×
  2.4 k tokens × ≤ 256 probe tokens, a similar size.
- The filter and run detection are local. Each output needs a 7-token diagonal neighbourhood, so
  they fuse into a tiled kernel with a 3-token halo. Standardisation uses per-group constants
  (the medians are stable across matrices: group 1 ≈ 0.61, group 2 ≈ 0.68), not a per-matrix
  pass. A section's tile reduces to its four numbers, so no matrix is written out.
- **For the 56 questions against the entire substrate:**
  - the harness as it stands runs phase 1 over the whole kind and phase 2 on a cut;
  - phase 2 over the whole kind on the host would take ~1.5 h a run;
  - the fused GPU phase-lock pass would make phase 2 over the whole kind about one more scan a
    question, removing the cut's recall ceiling (93% at 1,000, 100% only at all).

## 6. Momentum within a turn

`provenance_gates momentum` replays each question's turn reprojection by reprojection:
- **step 0:** the question, the opening projection;
- **step k:** the question and the reasoning to token 64·k, trimmed to a probe's 256.

Both phases are scored at every step. That is 205 steps over the 56 turns: phase 1 in 48.9 s,
124,028 (step, file) lock reads in 523 s. Momentum is then simulated offline as
M_t = λ·M_{t−1} + s_t.

| Design (final top 1 / 5 / 10 over 56 questions) | λ = 0 (last step) | λ = 0.7 | λ = 1 (running sum) |
|---|---|---|---|
| momentum over phase 1 alone | 5 / 36 / 48% | 9 / 43 / 50% | 9 / 45 / 50% |
| momentum over each step's fused two-phase score, locks against the step's new 64 reasoning tokens | 2 / 11 / 23% | 5 / 34 / 39% | 11 / 38 / 52% |
| phase 1 and locks carried apart, fused at the read | — | 7 / 27 / 39% | 9 / 32 / 41% |
| momentum over phase 1, the question's locks fixed from the opening, fused over momentum's top 100 | 20 / 50 / 59% | 21 / 46 / 55% | 23 / 46 / 55% |

At an equal budget of files held at the turn's end:

| Selection | 5 files | 10 files | 20 files |
|---|---|---|---|
| **the last reprojection's top, two-phase, question locks** | **50%** | **59%** | **66%** |
| running sum of the fused score | 41% | 52% | 55% |
| sticky: each step adds its top 3 until the budget is full | 45% | 46% | 46% |
| sticky: each step adds its top 5 | 32% | 52% | 54% |

- **Within a turn, momentum does not raise the hit rate; the last reprojection's two-phase score
  is best.**
  - The steps share the question and overlapping reasoning, so summing them adds little
    independent evidence. Decay barely matters.
  - Holding what earlier steps chose spends the budget on files the reasoning has moved past.
  - Locks read against each step's new reasoning are noise (§5.4 of the hit maps), and momentum
    accumulates it: that design is best at step 0 (54% top 10) and degrades step by step.
- **An answer surfaces at some step more often than it ends there.** It is in some step's top 10
  for 61–66% of questions, against 55–59% at the end. But holding every step's picks costs more
  than it recovers at an equal budget.
- This repeats the 2026-08 negative (F13, momentum never raised target top-1) on the two-phase
  score.
- **What it does not test is momentum across turns.** Every battery question is a single
  opening turn. Keeping a file while a conversation stays on it, and letting it go when the
  topic moves, needs multi-turn conversations with known answers.

**What momentum does instead: it keeps noise from being placed.** The top 10 is placed at every
reprojection; per turn, averaged over the 56:

| Selection | wrong files placed over the turn | files swapped per reprojection | precision per step | answer held at the end |
|---|---|---|---|---|
| two-phase, question locks, λ = 0 | 16.2 | 2.90 | 7.6% | 59% |
| two-phase, λ = 0.5 | 13.1 | 1.51 | 7.6% | 55% |
| two-phase, λ = 0.7 | 12.4 | 1.23 | 7.4% | 55% |
| two-phase, λ = 0.85 | 11.9 | 1.08 | 7.2% | 55% |
| two-phase, λ = 1 | 11.7 | 0.98 | 7.0% | 52% |
| phase 1 alone, λ = 0 | 18.6 | 3.72 | 7.1% | 48% |
| phase 1 alone, λ = 1 | 13.5 | 1.65 | 7.1% | 50% |

- **Momentum is a noise filter.** A wrong file that spikes in one reprojection does not reach
  the working set, because it must keep scoring to build momentum.
  - On the two-phase score, a running sum places 28% fewer wrong files over a turn (16.2 →
    11.7).
  - It swaps a third as many files per reprojection (2.90 → 0.98).
- **It costs some recall:** 59% → 52–55%.
- **λ = 0.5 is the knee.** It takes most of the reduction (13.1 wrong files, 1.51 swaps) for 4
  points of recall.
- Every swap is a placement: a file swapped in is prefilled behind the system prompt. Fewer
  swaps are less prefill per reprojection and a steadier context for the model.

The within-turn design this leaves divides the work:
- **The score finds the answer.** Each reprojection scores phase 1 afresh; the question's locks
  are read once, at the opening; the two are fused.
- **Momentum decides what is placed**, at λ ≈ 0.5: noise must persist to get in.

## 7. Reproduction

```bash
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog rerank 300 56 target/provenance-sample/rerank.csv \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog momentum 300 56 target/provenance-sample/momentum.csv \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
```

`momentum` writes one row per (question, step, file): `step`, `phase1`, `rank`, and the step's
locks `peak`, `run`, `longest`, `long`. The locks are read against the question at step 0 and
against the step's new reasoning after that.

## 8. Phase 2 by the candidates' stored keys

> **Void as measured: the keys were read at the wrong layers.** A section stream holds 13 KV
> layers: the 12 capture layers, then the MTP draft head's. "The top two" read layer 11 against
> group 1 and the draft head against group 2. `provenance_gates qk-self` shows the pairing: a
> section's own query signs draw attention to its own keys first (median rank 1 of 40) at
> exactly group 1 ↔ KV layer 10 and group 2 ↔ KV layer 11, and at chance at every other layer.
> The figures below are from the wrong pairing and are kept only as the record of it. The
> corrected run is in `provenance_attention_2026-12-02.md`.

Phase 1 meets intent with intent: Q signatures against Q signatures. This reads the candidate as
attention addresses it: the probe's `sign(Q)` against each section's own stored K. It runs on the
host, from the log, so no VRAM is spent.

- **The layers.** On Qwen4Exp the fold is `[10, 1, 1]` over the 12 attention layers. Fold groups 1
  and 2 are therefore single layers, L43 and L47, and their signature bits are each layer's
  `sign(Q)` unfolded. That is the first Q head of each KV group, un-rotated, in the kernels' dim
  order, the same order K is stored in.
- **The read.** The two layers' chunk records are one run of indices at the end of each section
  stream. They are read in one ranged, stripe-coalesced pass with no mapping
  (`read_stream_chunks_batched` with a range). Each record's K is decoded on the CPU for every
  band format, divided by its outer scale and un-permuted through its palette map
  (`candle_nn::kv_cache::decode_cold_keys`).
- **The score.** A (probe token, content token) pair reads the cosine of the ±1 query and the
  key, averaged over the four (layer, KV head) pairs, so every reading lies in [−1, 1]. A section
  is read four ways:
  - `tok`: each probe token's best content token, averaged over the probe;
  - `chunk`: the same inside the best 32-token chunk;
  - `mean`: every pair averaged;
  - `nope`: `tok` without the 64 rotary slots.

  A file takes its best section. Candidates are fused with phase 1 by reciprocal rank fusion, as
  in §3.

End to end over the 56 questions, cut at 300:

| Formula | top 1 | top 5 | top 10 |
|---|---|---|---|
| phase 1 | 9% | 39% | 54% |
| phase 1 + question peak + question long runs (§3) | **29%** | **54%** | 59% |
| question keys alone: `tok` / `chunk` / `mean` / `nope` | 0 / 0 / 2 / 0% | 0 / 0 / 5 / 0% | 0 / 2 / 7 / 0% |
| reasoning keys alone: `tok` | 0% | 2% | 2% |
| phase 1 + question keys `tok` / `chunk` / `nope` | 4 / 2 / 4% | 18 / 12 / 16% | 29 / 34 / 29% |
| phase 1 + reasoning keys `tok` | 0% | 18% | 21% |
| phase 1 + locks + question keys `tok` / `chunk` / `nope` | 9 / 7 / 7% | 43 / 41 / 39% | 57 / 59 / 59% |

- **The keys carry no selection signal as read here.** Alone they are at or below chance, and
  every fusion they join gets worse.
- **The readings barely move from file to file.** The question's `tok` reads 0.08–0.09 for an
  answer file and for a tool definition the scan ranked first alike (d01: answer 0.086, top
  candidate 0.084). A reading confined to so narrow a band ranks candidates by noise.
- **Likely cause (untested).** Every key shares a large common component, the per-head mean
  direction. A ±1 query has no magnitudes to suppress it, so the cosine measures that shared
  component, which is nearly the same for every section, and not the content. Two checks
  separate this from a defect in the read:
  - **Centre the keys** on each (layer, head)'s mean before the cosine.
  - **Read a section's own stored Q signs against its own keys and against others'.** If its own
    keys do not stand out, the query and the keys are not in the same space.
- **Cost.** 14,884 sections of 5,843 files: the two layers' records read in 240.8 s and scored
  in 266.1 s, about 30 ms a candidate file across the CPU's cores. The question-and-reasoning
  matrices are one matrix product a section.

The run adds eight columns per row: `q_qk_tok`, `q_qk_chunk`, `q_qk_mean`, `q_qk_nope` and the
same for the reasoning window (`t_`). It prints the table above at its end.

One row per (question, file):
- `phase1`, `rank`;
- for the question window (`q_`) and the reasoning window (`t_`): `peak`, `run`, `longest`,
  `long`.

The formulas of §3 are computed from that file.
