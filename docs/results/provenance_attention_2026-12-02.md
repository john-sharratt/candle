# Phase 2 as real attention over the substrate's keys, 2026-12-02

The two-phase selection (`provenance_rerank_2026-12-01.md`) finds candidates with the scan and
re-ranks them by phase locks. Both read **Q signatures against Q signatures**: intent against
intent. This measures the other half of attention: the question's **queries against the
content's own stored keys**, softmaxed over a pool of candidates, as the model's attention would
read them. It also measures what the attention costs, and the filters that cut it.

Everything runs on the host, from the log, with no VRAM spent. The keys are read with ranged,
stripe-coalesced reads (no mapping) and decoded on the CPU for every band format
(`candle_nn::kv_cache::decode_cold_keys`).

## Summary

- **Stored queries and keys meet only at the right layers.** A section stream holds 13 KV
  layers, the last the MTP draft head's. At signature group 1 ↔ KV layer 10 and group 2 ↔ KV
  layer 11, a section's own query signs put its own keys first (40 of 40). Elsewhere they are at
  chance. The earlier cosine reading used the wrong pairing and is void (§2).
- **Hard attention over the content's keys finds the file a question is about.** These queries
  are `sign(Q)`.
  - Calibration questions, own file among 99 random files: top 10 for 60–64%, against 10% by
    chance.
  - Among the 99 files the scan itself ranks highest: top 10 for 44–50%, against 38–39% for
    the scan's own signature readings.
  - Fused with the signature readings, it lifts both:
    - random negatives: top 1 from 36–39% to 43–47%;
    - the scan's own negatives: top 5 from 29–32% to 39–44%.

  (§3.1, §3.2)
- **On the 56 battery questions it adds nothing to phase 1 + locks** (29/54/59%), whose best
  fusion with it reads 21/55/64% (§3).
- **The cost filters hold the selection.**
  - Pool: phase 1's top 30 reads 10% of the top 300's keys, and does as well.
  - Dims: the position-free dims do as well as all of them.
  - Chunks: a centroid or sign prefilter keeps each query token to 64–256 chunks, 0.06–0.24% of
    the keys read exactly, with no loss (§4).
- **With the raw Q, the middle layers answer the battery (§5.1).** Layer 7 alone beats phase 1
  (top 5 48% against 38%). Layers 15 and 27, fused with phase 1 + locks, lift 29/50/61% to
  34–36/54–59/66%. The signatures' own top two layers are among the weakest; the mid layers that
  answer are folded away in group 0.

## 1. Method

`provenance_gates attend` runs on the 56 battery questions probed so far (d01–d43, t01–t13). It
uses BlackWorld's substrate: 10,596 code-reading files, 18,508 sections.

- **Phase 1** is the scan on the daemon's gallery, as in the rerank results. Each question keeps
  its top 300 files and every answer file.
- **The queries.**
  - The question window's tokens (or, as a variant, its first 256 reasoning tokens).
  - At fold groups 1 and 2, × 2 KV heads. On Qwen4Exp's `[10, 1, 1]` fold over 12 attention
    layers, these are single layers, so their bits are each layer's `sign(Q)` unfolded.
  - Read as ±1. The raw Q route is built but not yet deployed (§5).
- **The keys.** Every token of every section of every candidate file, at the same two layers and
  KV heads, un-rotated, in the kernels' dim order, which is the order and frame the captured Q
  is stored in.
- **The attention.**
  - A key's logit is `q·k / √d` × a temperature (×1 to ×16).
  - Its weight is the softmax over every key in the pool.
  - Each (question, file) keeps one log-sum-exp per (query token, layer-head, temperature, dim
    set). So every pool size, layer set, dim set and temperature is evaluated after one pass.
- **A file is read three ways.**
  - `mass`: the softmax mass it draws in the pool.
  - `per-key`: `lse − ln T`, its mean weight per key, free of its length.
  - `max`: its hardest key's logit.

  Each is aggregated over query tokens as the mean, or the mean of the top 3 or the top 1.
- **The dim sets.** All 256 dims, or the 192 position-free ones (`nope`: the rotary slots
  zeroed).
- **Scoring.** End-to-end hit@1/5/10 over all 56 questions, an answer outside the pool counting
  as a miss. Each reading is scored alone, fused with phase 1, and fused with phase 1 + the
  question's phase locks by reciprocal rank fusion (k = 60).

## 2. The self-check: do stored queries and keys meet?

`provenance_gates qk-self` takes 40 sampled sections. Each attends with 32 of its own stored
query signs over all 40 sections' keys. If queries and keys are read in one space, a section's
own keys draw its own queries' attention first.

**The first reading was at chance**: own section median rank 21–32 of 40–60. The cause was the
layer pairing. A section stream holds **13** KV layers: the 12 capture layers, then the MTP draft
head's. "The top two layers" had read layer 11 against group 1 and the draft head against group
2.

The sweep of every (signature group × KV layer) pairing, own section's median rank of 40 (per-key
mass / hardest key):

| | L0–L9 | L10 | L11 | L12 (draft) |
|---|---|---|---|---|
| group 0 (L0–L9 folded) | 16–26 | 21/21 | 26/19 | 20/22 |
| group 1 | 16–26 | **1/1** | 22/21 | 21/21 |
| group 2 | 16–25 | 17/20 | **1/1** | 25/23 |

With the pairing fixed (group 1 ↔ KV layer 10, group 2 ↔ KV layer 11):

| Reading (own section among 40) | first | median rank |
|---|---|---|
| hardest key | 40 of 40 | 1 |
| mass per key | 34 of 40 | 1 |
| mass | 19 of 40 | 2 |

- **Stored queries and stored keys are one space, exactly at those layers.**
- Raw mass is weaker than per key: a long section draws mass by its length.
- Group 0, the XOR fold of ten layers, meets no layer's keys, as expected of a fold.
- **The rerank results' §8, the cosine reading of the keys, was measured at the wrong pairing
  and is void.**

## 3. Real attention as phase 2 (signature-bit queries)

The pools are phase 1's top 30, 100 and 300 files: about 0.37 M, 1.2 M and 3.4 M keys a
question at the two layers. Each pool's baselines are re-ranked within the same pool. About 400
readings were tried on the same 56 questions, so the best of them flatter the method.

| Pool | phase 1 | phase 1 + locks (§3 of the rerank results) | best attention reading alone | best attention + phase 1 + locks |
|---|---|---|---|---|
| 30 | 9/39/54% | 27/43/61% | 11/43/54% (per key, both layers, top 1 query token, ×16) | 20/52/64% |
| 100 | 9/39/54% | 27/50/62% | 5/30/45% (per key, both, top 1, ×8) | 25/52/62% |
| 300 | 9/39/54% | 29/54/59% | 4/21/39% (per key, both, nope, top 3, ×8) | 21/55/64% (per key, top layer, nope, top 1, ×8) |

Chance at pool 300 is about 1/3/5% at top 1/5/10, counting the questions whose answer the cut
holds.

- **Attention over the content's keys carries real signal.** At pool 300 the best reading alone
  puts an answer in the top 10 for 39% of questions, against about 5% by chance. Before the
  layer fix it was at chance.
- **It is weaker than the scan, and adds little to it.** Alone it never reaches phase 1 (54%
  top 10). Fused with phase 1 and the locks, it trades top 1 (29 → 21%) for top 10 (59 → 64%),
  within the noise of 400 readings on 56 questions.
- **Hard attention reads it; soft attention dilutes it.** These lead at every pool:
  - mass per key, not mass (mass grows with a file's length);
  - high temperatures (×8, ×16), or the hardest key itself;
  - the best 1–3 query tokens, not their mean.

  A file is found by the few query tokens that meet a few of its keys hard, not by the bulk of
  its attention.
- **The position-free dims do as well as all of them.** Nothing is lost by leaving the rotary
  slots out of a reading that has no positions.
- **Neither standardising each query token across the pool nor reading the reasoning window helps.**
  - Standardising was meant to remove the framing tokens that meet every file alike. No
    standardised reading leads.
  - The reasoning window's queries (≤ 256 decoded tokens) peak at 9/39/52% at pool 30 and
    7/30/39% at pool 100, close to the question window.
- **The likely limit is the query.** These queries are `sign(Q)` at ±1. The model's own queries
  have magnitudes: a few dims dominate a real attention logit, and the signs throw that away.
  The raw Q is captured by the new probe route (§5), not yet deployed.

### 3.1 On calibration questions, among random files

The battery has 56 questions, and every reading above was tried on all of them.
`provenance_gates cal-attend` measures the readings on many more questions, apart from phase 1:
- 300 calibration questions, each written about one file, one per file;
- the question's own words as its queries (the shared chat framing left out);
- each question's own file among a shared background of 99 random files;
- two seeds, with each seed drawing its own questions and background.

No question's own turn is in the pool, only content. Own file among 100; chance is 1/5/10%.

| Reading | seed 1 (top 1/5/10, median rank) | seed 2 |
|---|---|---|
| attention mass, mean, ×1 | 4/19/32%, 19 | 1/28/49%, 11 |
| attention mass, top 3, ×4 | 30/56/71%, 4 | 28/60/77%, 4 |
| attention per key, mean, ×1 | 1/4/7%, 62 | 0/3/6%, 74 |
| **attention per key, top 3, ×8** | **24/48/64%, 6** | **16/46/60%, 6** |
| attention per key, top 1, ×16 | 20/47/66%, 6 | 17/46/60%, 6 |
| signature best agreement (Q·Q) | 36/59/68%, 3 | 39/62/73%, 3 |
| phase-lock peak (Q·Q) | 19/41/53%, 10 | 28/45/57%, 7 |
| the file's length alone | 4/14/28%, 23 | 1/22/40%, 12 |
| fused: agreement + attention (per key, top 3, ×8) | 40/64/78%, 2 | 40/63/77%, 2 |
| fused: agreement + lock peak | 34/59/71%, 4 | 37/62/77%, 3 |
| **fused: agreement + locks + attention** | **47/68/78%, 2** | **43/69/80%, 2** |

- **A question's queries attend to the file it is about.**
  - Hard attention per key (top 3 query tokens, ×8) puts the own file in the top 10 for 60–64%
    of questions, against 10% by chance; median rank 6 of 100.
  - Averaged over every query token it is at chance. The signal is a few query tokens meeting a
    few keys hard.
- **Raw mass leans on length.**
  - Length alone puts the own file in the top 10 for 28–40%: a calibrated file runs longer than
    a random one.
  - Mass readings ride on that. One earlier run of mass (top 3, ×4) read 46/72/82% on a draw
    where the own files ran longer still.
  - The per-key reading is free of length, and steady across seeds.
- **Attention adds what the signatures miss.** Fused by rank with the scan's best agreement and
  the lock peak, it lifts top 1 by 4–13 points and top 5 by 6–9 over the agreement alone, on
  both seeds. The lock peak alone adds little.
- **The same complementarity did not show on the battery (§3).** There, the pool is phase 1's
  candidates, files the signatures already found similar: hard negatives. Here the background is
  random files: easy negatives. Attention separates a question's file from unrelated files well.
  From files the scan already confuses it with, it separates less well, at least with sign
  queries.

### 3.2 On calibration questions, among the scan's own top files

`cal-attend … scanned` sets each question against hard negatives instead of random files.
- The question's words are scanned by the daemon, as phase 1 scans.
- Its own file is pooled with the 99 other files the scan ranks highest for it.

These are the files the signatures already find most similar, which is phase 2's situation.
The scan itself is used only to pick the negatives. The own file is always in the pool, so a
question's own calibration window, which the gallery holds, cannot help it here. Own file among
100:

| Reading | seed 1 (top 1/5/10, median rank) | seed 2 |
|---|---|---|
| attention mass, top 3, ×4 | 4/24/41%, 15 | 6/21/35%, 19 |
| **attention per key, top 3, ×8** | **9/32/50%, 11** | **6/28/44%, 13** |
| attention per key, top 1, ×16 | 9/26/46%, 13 | 4/23/40%, 17 |
| signature best agreement (Q·Q) | 10/24/38%, 20 | 10/26/39%, 17 |
| phase-lock peak (Q·Q) | 9/26/38%, 19 | 11/26/38%, 21 |
| the file's length alone | 1/6/16%, 37 | 0/5/14%, 32 |
| fused: agreement + attention | 14/34/50%, 11 | 12/33/47%, 12 |
| fused: agreement + lock peak | 12/29/44%, 13 | 11/32/44%, 14 |
| **fused: agreement + locks + attention** | **15/44/55%, 8** | **15/39/50%, 10** |

- **Among the files the scan confuses a question's file with, attention separates them at least
  as well as the signatures do, and differently.**
  - Per-key attention puts the own file in the top 10 for 44–50%, against 38–39% for the
    signature readings, though not more often first (6–9% against 9–11%).
  - Fused with both signature readings, it lifts top 1 from 11–12% to 15%, top 5 from 29–32% to
    39–44% and top 10 from 44% to 50–55%, on both seeds.
- **Part of that is by construction.** The negatives were chosen for their signature similarity,
  so the signature readings face the files built to fool them, and attention, a different
  reading of the same content, does not.
- **It is the opposite of the battery (§3), where attention added nothing to phase 1 + locks.**
  The two question sets differ:
  - A calibration question is written about one file, in that file's own terms.
  - A battery question asks across files: where a thing is defined, which files call it, what
    breaks if it changes. Its answer files are ones that *use* what it names, among many others
    that also mention it.
  - The battery is also 56 questions, against 200 here.

  Which difference decides it is not separated here. One measurement points at the questions
  rather than at attention. On the battery, the signature best agreement, the strongest reading
  on calibration questions, also hurts phase 1 + locks when fused in: at pool 300 it reads
  20/43/59% against 29/54/59%, and adding attention on top reaches 21/45/61% at best. The
  battery's questions are not ones whose file is the one most like them, by either reading.

## 4. Filters on the cost

Exact attention over a pool of 300 is 3.4 M keys a question per layer-head. Hard attention reads
a file by its best keys. So a prefilter only has to find the chunks that hold them, and exact
attention runs on those alone.

- Each query token scores every 32-token chunk of the pool cheaply, in one of two ways:
  - **centroid**: its logit against the chunk's mean key, which is the mean of the chunk's
    logits. That is one dot product a chunk, 1/32 of the keys.
  - **sign**: the chunk's best key by `sign(q)·sign(k)`, a popcount with no multiply.
- It keeps the top M chunks of the whole pool, and reads those exactly.
- A file reads the best of its kept keys over the top 3 query tokens; a file with no kept chunk
  ranks last.

Pool 300, about 108 k chunks a question:

| Prefilter | keys read exactly | alone 1/5/10 | + phase 1 + locks |
|---|---|---|---|
| none (every key) | 100% | 4/20/34% | 21/50/57% |
| centroid, keep 1,024 chunks | 0.95% | 2/16/27% | 20/50/61% |
| centroid, keep 256 | 0.24% | 4/18/27% | 23/52/61% |
| centroid, keep 64 | 0.06% | 0/14/29% | 18/50/61% |
| centroid, keep 16 | 0.01% | 2/12/21% | 16/48/59% |
| sign, keep 256 | 0.24% | 5/23/34% | 20/46/59% |
| sign, keep 64 | 0.06% | 5/20/32% | 14/50/61% |

Pool 30 (about 11.5 k chunks): centroid keep 16 (0.14%) reads 11/43/52% alone, against 4/38/48%
reading every key.

- **The selection survives reading under 1% of the keys exactly.**
  - At pool 300, keeping 64–256 chunks per query token (0.06–0.24% of the keys) matches reading
    every key, alone and fused.
  - At pool 30, the prefilter even helps alone: the unkept chunks were noise in the best-key
    reading.
- **The cost is the prefilter pass, not the attention.**
  - Centroids are 1/32 of the keys. For a pool of 300 that is about 108 k dot products a query
    token per layer-head, plus 8 k keys read exactly.
  - The sign prefilter is the same count of popcounts over packed bits: the BDP scan's own
    operation, over K signs instead of Q signs.
- **Both prefilters are equal within noise.** The sign prefilter needs only bits, which a device
  scan already reads at its int8/b1 ceiling. The centroid needs a float row per chunk, 1/32 of
  the K bytes.
- The pool itself is the first filter: attention over phase 1's top 30 reads 10% of the keys of
  the top 300, and does as well or better alone.

## 5. The raw Q

Every query above is `sign(Q)` at ±1, because a signature is all the substrate keeps of a
question.

**The capture is built.**
- `POST /v1/substrate/zend/probe-q` (admin) probes a question as `/project` does. It returns
  every real token's R16 Q: F16, `[token][layer][kv head][dim]`, all 12 capture layers, beside
  its signatures.
- The ephemeral probe slot gathers it at the turn's completion, only when created with
  `capture_q`. It goes through the same real-token R16 gather the signature fallback uses
  (`Scheduler::raw_q_bands`), before anything quantizes the blocks.
- `provenance_gates capture-q` stores one JSON a question. `attend … [window] <dir>` then
  queries with the raw values of the two top layers instead of their signs.

**It is not deployed.** The commit is on `main` (`df3b2bfa4`). BlackWorld's build agent refuses
every build while rekordbox is open (the house-mode reservation). WhiteWorld's zend tenant is
held out by npcd, so it cannot serve the route either. To run it, release the reservation, then:

1. deploy `motherd` to BlackWorld;
2. run `capture-q` (one probe a question, about 56 × the `/project` time);
3. run `attend` with the captured directory (§6).

Two things the raw Q could change:
- **The magnitudes.** A real logit is dominated by a few large dims; signs weight every dim alike.
- **The temperature.** At unit temperature the raw Q's own scale applies, where the signs needed
  ×8–×16 to read hard.

### 5.1 With the raw Q, layer by layer

The raw Q route was deployed on the morning of 2026-12-02, once the decks no longer reserved
BlackWorld. Two changes were needed:
- `f9e0b15eb`: an open rekordbox no longer reserves BlackWorld.
- `bb84a466f`: a capture probe leaves its turn native, so the gap does not convert the blocks
  whose Q it gathers.

`capture-q` then held every token of every battery turn, all 12 attention layers.
`provenance_gates layer-sweep` reads each question's raw Q against its candidates' keys at each
of the 12 layers. Each layer is taken alone, and the KV layers' model indices are 3, 7, …, 47. It
uses the 56 questions, the pool is phase 1's top 100, and each layer is shown at its best of 15
readings (per key at ×1–×8 or the hardest key, mean, top 3 or top 1 query tokens):

| Layer | alone (top 1/5/10) | + phase 1 + locks |
|---|---|---|
| baselines | phase 1 7/38/50% | phase 1 + locks 29/50/61% |
| L3 | 2/4/7% | 7/30/48% |
| **L7** | **9/48/61%** | 27/55/62% |
| L11 | 2/21/34% | 21/43/59% |
| **L15** | 11/23/45% | **36/59/66%** |
| L19 | 7/27/45% | 34/52/62% |
| L23 | 5/25/39% | 30/54/62% |
| **L27** | 9/30/38% | **34/54/66%** |
| L31 | 16/30/39% | 25/52/66% |
| L35 | 9/29/34% | 14/39/61% |
| L39 | 7/30/39% | 20/48/59% |
| L43 | 9/25/34% | 21/43/59% |
| L47 | 4/25/32% | 18/45/59% |
| all 12, averaged | 14/34/46% | 29/48/62% |

Pool 30 agrees: L15 fused reads 34/57/62% against phase 1 + locks' 21/48/61%, and L7 alone
16/48/57%.

- **The battery's questions are answered in the middle of the stack.**
  - L7 alone puts an answer in the top 5 for 48% and the top 10 for 61%, against phase 1's
    38/50%. This is the first reading of any kind to beat phase 1 on the battery.
  - L15 and L27, fused with phase 1 and the locks, lift 29/50/61% to 34–36/54–59/66%.
- **The two layers the signatures keep apart (L43, L47) are among the weakest here.**
  - The mid layers that answer are XOR-folded into group 0 in a signature, the group that agrees
    at chance.
  - The fold keeps the layers that find a question's own file (§3.1, measured with their signs),
    and loses the layers that find the files a cross-file question is about.
- **The pattern across layers is more trustworthy than any one row.** About 240 readings a pool
  were tried on 56 questions, so the best of them flatter it. What holds across them:
  - L7–L31 lead;
  - L3 and L35–L47 trail;
  - the hardest key reads best.
- **Phase 1 itself read 7/38/50% in this run**, against 9/39/54% before. The daemon was a new
  build and the substrate is live.
- **The cost is the keys, not the attention.** Reading 2,495 files at 12 layers took 445 s; the
  attention took 159 s. One or two mid layers would read a sixth of that.

### 5.2 L15 with signs only

To keep L15 in a signature, its own `sign(Q)` would be stored, not its values.
`layer-sweep … L15 sign` reads the captured Q's signs at L15 (a set bit, `Q ≥ 0`, as +1, as a
signature reads it) against the real L15 keys. The control is the raw Q at L15 in the same run:
the 56 questions, pool 100, phase 1 + locks 29/50/61%.

| L15 reading | raw Q fused (alone) | sign(Q) fused (alone) |
|---|---|---|
| hardest key, mean | 36/59/66% (11/23/45%) | 25/54/66% (4/23/32%) |
| per key ×8, mean | 38/55/64% (14/27/38%) | 30/52/64% (7/23/36%) |
| hardest key, top 3 | 27/48/64% (7/18/39%) | 27/54/64% (5/27/38%) |
| per key ×8, top 1 | 29/57/62% (2/14/23%) | 29/54/64% (0/20/32%) |

- **Signs keep most of L15's gain at top 5 and top 10** (fused 54% and 64–66%, against
  50/61%).
- **They lose the sharpest picks.** Fused top 1 falls from 36–38% to 25–30%, below phase 1 +
  locks' 29%. The magnitudes carry the first place.
- **Pool 30 agrees.** Hardest key, mean reads 16/43/61% alone and 34/57/61% fused with the raw
  Q, against 12/43/59% and 30/50/61% with signs.

### 5.3 A signature of L15 / L43 / L47 against today's Mixed / L43 / L47

The signature's first group could hold L15's own `sign(Q)` instead of the fold of L3–L39. Phase 2
is the proxy: `sign(Q)` attention with each design's layers, the two KV heads and the layers
averaged. The fold matches no layer's keys (§2), so Mixed / L43 / L47 reads as L43 + L47. The 56
questions, each set at its best reading:

| Signature layers | pool 100: alone | + phase 1 + locks | pool 30: alone | + phase 1 + locks |
|---|---|---|---|---|
| Mixed / L43 / L47 (= L43 + L47) | 9/20/27% | 21/43/59% | 7/21/43% | 16/48/61% |
| **L15 / L43 / L47** | **11/29/34%** | **27/45/59%** | **11/38/54%** | **23/46/61%** |
| L15 alone | 5/27/38% | 27/54/64% | 9/45/59% | 29/57/61% |
| baseline: phase 1 + locks | | 29/50/61% | | 21/48/61% |

- **L15 is the better first group.** L15 / L43 / L47 beats Mixed / L43 / L47 at every cut in both
  pools.
- **Averaged with L43 and L47, L15's signal is diluted.** L15 alone beats the three averaged
  when fused. The groups are scored apart already (late fusion), so L15's group should carry
  more weight than L43's and L47's, not an equal share.

### 5.4 What a signature could keep beside the signs

`layer-sweep … L15 forms` compares query forms built from L15's raw Q, per head vector, all
against L15's keys on one pool. `m` is the vector's mean |q_d|. The forms:
- **sign:** ±1.
- **sign·norm:** ±m, one magnitude a vector.
- **ternary τ:** ±1 where |q_d| ≥ τm, else 0: a second bit marking the dims that count.
- **ternary·norm:** the ternary form times m.
- **two-level τ:** ±2m where |q_d| ≥ τm, else ±m: two magnitudes a dim, still 2 bits.

| L15 query form | bits/dim | pool 100: alone | pool 100: + phase 1 + locks | pool 30: alone |
|---|---|---|---|---|
| raw (F16) | 16 | 11/23/41% | 36/59/66% | 18/43/61% |
| sign | 1 | 4/27/39% | 27/50/64% | 9/43/59% |
| sign·norm | 1 + one scalar | 5/27/39% | 29/54/64% | 12/43/59% |
| ternary τ0.5 | 2 | 7/25/38% | 27/55/66% | 14/43/61% |
| ternary τ1 | 2 | 9/21/32% | 32/50/66% | 12/41/59% |
| ternary τ1.5 | 2 | 5/21/32% | 29/55/64% | 9/34/57% |
| **two-level τ1** | **2** | 5/30/39% | **38/55/66%** | **20/50/59%** |
| **two-level τ1.5** | **2** | 7/29/36% | **36/59/66%** | 14/45/61% |
| baseline: phase 1 + locks | | | 29/48/61% | |

- **Two magnitudes a dim recover the raw Q.** Two-level at τ1.5 fuses to 36/59/66%, as raw F16
  does, at 2 bits a dim against 16. τ1 trades a little top 5 for top 1 (38%).
- **One magnitude a vector barely helps.** A scalar on the vector changes no ranking within a
  query token, and the readings that work best hardly aggregate across tokens.
- **Masking the small dims (ternary) helps a little at low τ and hurts at high τ.** The small
  dims carry information; two levels keep them, weighted down.
- Neighbouring rows differ by 1–2 points, within the noise of 56 questions. The order holds
  across thresholds and both pools: two-level ≈ raw > ternary > sign·norm ≈ sign.

### 5.5 The level threshold, and a third bit

A second forms run on L15, the same 56 questions. The baselines drifted with the live substrate:
phase 1 + locks read 23/45/59% at pool 100.

| L15 form, pool 100 | alone | + phase 1 + locks |
|---|---|---|
| raw | 14/30/41% | 30/54/62% |
| sign | 7/32/39% | 25/48/59% |
| two-level τ1 / τ1.25 / τ1.5 / τ2 | 9–11/30–34/39–43% | 29–30/54–55/62–64% |
| four-level (3 bits) | 16/30/41% | 32/55/64% |

- **The threshold does not matter.** Every τ from 1 to 2 matches the raw Q.
- **A third bit adds 1–2 points of top 1, within noise.** Two bits are enough.

### 5.6 Reverse attention: the content's queries against the question's keys

`provenance_gates reverse-attend` reads every file's stored content `sign(Q)` against the
question's captured keys at the same layers, over all 10,650 files. No key is read from disk.
- The content side is a signature's groups 1 and 2, L43 and L47, the only layers stored unfolded.
- Per content token, its best question key. The keys are taken three ways: raw, unit-norm, and
  z-standardised per key over a sample of the corpus.
- A file is its tokens aggregated by mean, or by the mean of its top 3, 10 or 32.

| Phase 1: recall within the top K | 1 | 5 | 10 | 30 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|
| the scan | 5% | 43% | 48% | 66% | 71% | 84% | 93% |
| reverse, z keys, top 32 tokens | 2% | 4% | 5% | 14% | 25% | 54% | 82% |
| scan + reverse, z keys, top 3 | 4% | 16% | 30% | 52% | 70% | 84% | **98%** |
| scan + reverse, unit keys, top 3 | 7% | 23% | 30% | 55% | 73% | 80% | 93% |

- **Alone, reverse attention at L43/L47 is far weaker than the scan.**
- **Fused, it deepens recall.** At a cut of 1,000 an answer survives for 98% of questions,
  against 93%; the top of the list gets worse.
- **Phase 2:** no reverse reading lifted the scan + locks (18/48/55% in this run).
- **The key form decides whether it reads at all.** Raw keys are dominated by a few keys of large
  norm and read nothing; unit and z keys read, best over the top few content tokens.
- **What it could not test is L15 reversed.** The content's L15 query exists only inside the
  fold. Forward attention at L43/L47 was weak on the battery too (§5.1). Reversed attention at
  L15 is measurable once content is signed in version 2 (`docs/provenance_signature_v2.md`).

## 6. Reproduction

```bash
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog qk-self 40 1
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog attend 300 56 target/provenance-sample/attend_q.csv question \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog capture-q target/provenance-sample/captured-q \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog attend 300 56 target/provenance-sample/attend_full_q.csv question \
  target/provenance-sample/captured-q --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog cal-attend 300 99 1 --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
```

`attend`'s arguments are `[candidates] [questions] [out.csv] [window] [captured Q dir]`. The
window is `question` or `thinking`. It writes every reading's hit rates per pool to the CSV, and
prints each pool's leaders and the chunk prefilter table. Runs on BlackWorld:
- reading every candidate's keys: about 130 s;
- the attention: about 110 s for the question window and 460 s for the reasoning window;
- the chunk summaries: about 240 s more.

All runs after the first were started at idle CPU priority, beside a live rekordbox session.
