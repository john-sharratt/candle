# Provenance selection, version 2: three phases, entirely on the GPU

**Status: the three phases select the knowledge base live (2026-12-06).** The capture, the
record, the pages, the IMMA scan and the robust-z normalisation run in production (§9.9); the
lock, reverse attention and phase 3 on the card choose the knowledge base at each question's
first reading, at the swept formulas (§9.10), and widen it by windows of the reasoning (§3.1). The other groups — the tool catalog, dialogue,
repo_map — are still scored by phase 1's scan alone. It is built on the version-2 signature
(`docs/provenance_signature_v2.md`) and replaces version 1's one-phase scan, host tally and host
re-rank. The evidence:
- `docs/results/provenance_hit_maps_2026-12-01.md` (§6 gathers the learnings);
- `docs/results/provenance_rerank_2026-12-01.md`;
- `docs/results/provenance_attention_2026-12-02.md`.

The open decisions are listed in §11.

## 1. The pipeline

A selection runs at a turn's opening (the question) and again at each reprojection, every 64
decode tokens. Each run has four steps:

1. **Capture the probe** (§3). The live slot's Q and K at the model's three signature layers are
   read from its R16 blocks and quantised to int8.
2. **Phase 1, the scan** (§4). Every probe window is scored against every section of the kind:
   the content's signatures and its calibration windows' signatures. File scores are normalised
   at runtime and cut to a **pool**.
3. **Phase 2, the re-rank** (§5, §6, §7). Each pool file is read by:
   - its **phase locks** with the question window;
   - **reverse attention**: its content and calibration signatures attending to the question's
     keys;
   - its phase-1 rank.

   These are joined into one ranking, on the host (§7).

   **As measured (hit maps §7.7–§7.8):** the lock shortlists, reverse attention cuts the
   shortlist to a handful of files, and **phase 3**, forward attention over those on the card from
   their stored keys requantized to Q2_K (§6.6, §9.11), orders them into the budget.
4. **Placement** (§8). The existing selector decides what enters the working set: a leaky belief
   (momentum at λ ≈ 0.5), a gate with hysteresis, and the group's budgets.

**Every selection runs this pipeline:** the knowledge base's kinds, the tool catalog, dialogue,
repo_map and npcd's groups. There is one selection, not one per group. A group's own settings
(its `VoteLaw`, its pool bounds, its weights) are parameters of the one pipeline, each measured
on that group's own held-out probes.

Every reading — the scan, the lock, reverse attention, forward attention — runs on the GPU against
the resident gallery arena or pages staged for the launch. The host issues the launches and reads
back each phase's raw readings: every section's lock score, the reverse passes' maxima and sums,
the forward launch's partials. The joins between the phases — the exact matches, the
standardising, the cut, the order and the fill of the budget — are computed on the host from
those (§7, §9.5).

What each phase is for, as measured:

| | Phase 1 | Phase 2 |
|---|---|---|
| Question it answers | which files could this be? | which of these is it? |
| Reads | every section of the kind | the pool, 30–300 files |
| Evidence | Q·Q agreement, a bag of tokens | ordered runs (locks), content attending to the question (reverse) |
| Layers that carry it | the top layers, L43/L47: a question finds its own file there (attention §3.1) | the middle layers, L15: cross-file answers live there (attention §5.1) |
| Measured | answer in the top 300 for 84%, top 1,000 for 93% | top 1/5/10: 9/39/54% → 29/54/59% with locks |

## 2. Signature layers, per model

A model's provenance parameters name **three signature layers** as model layer indices, and
three weight vectors over them:
- `w¹`: phase 1's layer weights (§4.3);
- `wᴸ`: the lock weights (§5.2);
- `w²`: reverse attention's weights (§6.4).

They live beside the model's KV factors, keyed by the model's identity (`ModelKey.file`).

- **Every signature layer is a capture layer.** On a hybrid model that means an attention layer,
  because only attention layers have a Q. The MTP draft head is never one: a section stream's
  last KV layer is the draft head, and a model's capture layers leave it out (`sig_v2::models`).
- **A model with no entry gets an approximation** from its capture layers `C`, sorted, the draft
  head excluded:
  - the answer layer is `C[round(0.3 · (|C| − 1))]`;
  - the top layers are `C[|C| − 2]` and `C[|C| − 1]`.

  On Qwen4Exp (`C` = 3, 7, …, 47) that gives L15, L43 and L47, which is the measured choice.
- **The layers are stamped into every record** (`SigParams`). A
  scorer refuses a record taken under other layers, so a change of layers is a re-ingest, never a
  silent mismatch.
- **The starting weights come from a quick sweep on a small subset**, not from priors:
  - about 16 battery questions, on the re-ingested substrate;
  - each weight vector on a coarse grid over the three layers.

  The full sweep on the 56 questions, checked on the other ~96, then sets them per model, never
  per provenance configuration (§10).

## 3. The probe

### 3.1 Windows

A probe has three windows, as phase 1 is measured:
1. **question**: the user's words;
2. **early reasoning**: the first 64 reasoning tokens;
3. **reasoning**: up to the last 256 reasoning tokens. (As built, the knowledge base's reasoning
   windows are the decode's last 64 tokens, read at 64 decoded tokens and every 256 after — below
   — so 192 of every 256 decoded tokens are read by no window.)

The question window is the turn's **user text** in every group:
- in code reading, tools and dialogue, the user's message;
- in npcd, the inbound event or message the character is answering.

The three phases read the **last 64 tokens** of it (`QUESTION_WINDOW`, two blocks): a user half
ends with what is asked, and whatever frames it — the turn's header, a standing instruction, pasted
context — is the same for every question it frames. A message of 64 tokens or fewer is read whole.
One under 32 tokens (`SHORT_QUESTION`) — "why?", "continue" — asks about what was asked before it and
has too little of its own to rank by, so it is read behind the tail of the question the slot read
before it, as much as fills the 64 (`question_window::borrowed`, `Captured::behind`). A
conversation's first question, and the first after a restart, has none before it and is read alone.
Read by its head instead, the window was mostly framing: the battery's memory arms open every
question with a 30-token instruction, and on the selection probe that alone took the answer file's
placement from 39 of 128 questions to 27.

At the opening only the question window exists. Phase 2 reads the **question window only**:
- locks read against reasoning are noise, because prose locks with prose (rerank §3);
- reverse attention was measured against the question's keys.

**The reasoning windows, as built** (`scheduler/reasoning_widen.rs`). The first reading's choice
fills the range, so without them a reprojection could only reorder the files the question alone
found: on the 12-13 battery the memory arms placed an answer file for 60.4% of answers at the
opening and for the same 60.4% at the first answer token, and brought in 0.8% of the opening's
misses (v2's reprojecting path brought in 25.8%). At a reprojection, once the decode is 64 tokens
in and every 256 tokens after the last window, the decode's last 64 tokens are a phase-1 window:
their lock rows, read off the slot as a question's are, and their token ids for the exact matches.
Phases 2 and 3 attend with the question's keys and queries, held from its first reading for the
turn (`Captured::reasoning`). A window is at most the 64 tokens a question is, because the lock
kernel holds a question's rows in shared memory (`LOCK_QUESTION_ROWS`, 72). What the window places
and the files set does not hold joins the set at the top of its order (`FilesSet::widen`), so the
next boundary's residency keeps it hot and the shadow scan rates it, and a decode step admits it
when the reasoning reads it as hard as what is placed (`placed_section_layout.md` §3.4). The
phases run on a thread of their own, one window of a turn at a time, and only their three launches
go to the wave thread (`scheduler::remote_phases`).

### 3.2 What is captured

For each probe token and signature layer, the Q and the K of the layer's two KV heads (the first
Q head of each KV group, as the R16 capture holds it) are captured as **int8 rows with one scale
per (token, layer, head)**:
- `scale = max|x| / 127` over the head's ordinary dims, the model's massive dims left out;
- a scale a head, as the record stores a scale a head (`docs/provenance_signature_v2.md` §2),
  so a stored probe carries its record's scales exactly and every scaled reading is per head;
- `x₈ = round(x / scale)`, clamped to ±127, so a massive dim saturates.

The massive dims are a list in the model's provenance parameters, beside its dim order: the dims
whose mean |x| is past 4× the median dim's. Measured on Qwen4Exp's captured questions
(`provenance_gates q-stats`):
- L15 and L43 have none; the largest dim is 2.2–2.8× the median.
- L47 has three, at 9×, all rotary (slots 18, 146 and 147: the pairs 18↔146 and 19↔147). That
  is where the literature puts them (`docs/provenance_signature_v2.md` §2).
- The max-abs scale's relative error on the ordinary dims is 6e-5 at L15 and L43 and 3e-4 at
  L47. Leaving the massive dims out of the scale brings L47 to 8e-5.

**Q and K are both un-rotated.** The R16 blocks hold K before RoPE: a sealed sequence keeps K
un-rotated and the attention kernel rotates it at read (`SealedSequence`). The R16 Q capture is
un-rotated too, and the probe-q route reads both in that frame. Every reading in this document,
phase 1, the locks and reverse attention, is therefore position-free on both sides, and no
rotation is applied or undone.

One kernel reads them in place from the slot's R16 blocks through a descriptor table, with no
gather and no host copy (`prov_probe_rows`, §9.2). Q and K sit side by side in every R16 dim
group (K at byte 0, Q at byte 64), so the kernel serves both by an offset.

- The question window's K is **held on the GPU for the turn** and never stored. Locks and
  reverse attention read it at the opening and whenever a new file enters the pool.
- A **stored probe** is a version-2 record used as the question. The incremental chunk
  exclusion's sample of calibration questions is one (§9.8), and so is a caller of the group
  votes route.
  - It is expanded to int8 rows of `s · (1 + L)`, values {−2, −1, 1, 2}.
  - Its row scale is the record's own `G · r_{l,h}`, so the scaled reading (§4.2) treats it as it
    treats a live question.
  - Live and stored probes then meet the scan in one format.

## 4. Phase 1: the scan

### 4.1 What it scores

Each probe window is scored against **every section of the kind**: a section's gallery holds its
content tokens' signatures and its calibration windows' signatures, one case per section. Its own
calibration window is left out when the probe *is* one (`exclude`, as the section-scores route
does today).

### 4.2 The per-layer reading

For probe token `i`, gallery token `t` and signature layer `l`:

`acc_l(i, t) = Σ_{h,d} q₈[i, l, h, d] · v[t, l, h, d]`, where `v = s · (1 + L_{g(d)})` ∈ {−2, −1, 1, 2}.

This is one int8 MMA over the layer's 512 dims, the same instruction and the same K-depth as
today's 0/1 IMMA scan. The integer accumulator is exact.

**Shape alone, or shape and scale: swept.** Both readings are measured, and the winner is the
one phase 1 keeps.
- **Shape:** `acc_l` as above, no scales. The level bits still weight the dims that dominate the
  token, which is where the two-level gain was measured (attention §5.4). Loudness is left to the
  normaliser: a token whose Q is large everywhere cannot win by magnitude.
- **Scaled, on both sides:** `x_l = Σ_h scale_{i,l,h} · G_t · r_{l,h,t} · acc_{l,h}`. Each head's
  scale is the signature's own (`docs/provenance_signature_v2.md` §2), so the K-loop splits at
  the head boundary, as it does for reverse attention.
  - The probe token's scales are constants of its row, so they leave a row's ranking of cases
    nearly unchanged (exactly so when its two heads' scales are equal). They weigh the row's
    vote in the tally: a large-Q probe token counts for more.
  - The gallery token's scales change which token of a case is its best.
  - This is the scaled-max epilogue of reverse attention (§9.3) feeding the vote epilogue's
    statistics in float. One multiply per pair.

The sweep runs the kernel's epilogue template both ways from the harness. Production
instantiates the winner, and the other instantiation is deleted. There is no runtime switch.

The expectation is that scaling on both sides lifts phase 1's hit rate, so a shallower pool holds
the same answers (§4.5).

### 4.3 Votes and the tally

Per (probe token, layer, case), the kernel keeps the integer max, sum and sum of squares of
`acc_l` over the case's tokens, exactly as today (now signed, §9.3). A token's votes in a
competition follow the group's `VoteLaw`:
- **code reading:** top 8, power 0.5;
- **tools:** a single `z × margin` vote.

A section's raw score is `Σ_l w¹_l · Σ_i raise(vote)`, tallied **on the GPU** (§9.4). Today the
needle gate and tally run on the host.

### 4.4 From sections to files

- A window's section score is read **per √(window tokens)**, and the windows' scores are summed.
- A file takes its **best section**.
- This is the phase 1 measured in rerank §2.

### 4.5 Runtime normalisation and the cut

The pool is cut on a **normalised score computed from this probe's own scores**, at runtime.
Nothing is learned ahead of it, and nothing comes from calibration time.
- Each file's score is read as a **robust z among the files of its kind** (its extension) on
  this probe: `(x − median) / (1.4826 · MAD)` over the kind's files that scored above zero.
  - This is §3.3b of `docs/archived/provenance_score_normalization.md` (`kind_z`), with a median and MAD
    in place of the mean and SD, so a handful of loud files does not move the bar
    (`normalization::robust_z::robust_band`).
  - A file that scored zero reads zero.
  - **A MAD of zero** — at least half the kind's scoring files on the median — is replaced by
    the mean absolute deviation about the median, scaled to a standard deviation by `√(π/2)`
    (`MEAN_AD_TO_SD`); a kind whose scoring files all score alike has no spread and reads z 0.
  - A group whose candidates have no extension (tools, dialogue, npcd) reads each candidate's
    robust z among all of the group's candidates on this probe.
  - **A kind too small to have a spread is read against every kind**
    (`MIN_SAMPLE` = 8). A kind with fewer than 8 scoring files is read against the scoring
    files of every kind together.
  - **A whole group with fewer than 8 scoring candidates has no z.** Its cut is the top `P_min`
    by raw score, and its band value (§8) is 0. Too little evidence clears no gate.
  - The z goes onto the band through the normal tail, `1000 × −ln P(Z ≥ z) / ln 100`
    (`band_of_z`). So 1000 still reads "1 in 100", and the selection's thresholds
    keep their meaning (§8).
- **This is the only normalisation, in every group.** The backgrounds learned from traffic
  (`docs/archived/provenance_score_normalization.md` §3.1) are removed with the switch: the seal-time
  `observe`, the warm-ups and the rebuild on load. The tool gate's thresholds, which were set on
  backgrounds, are re-measured on the robust z against the catalog's held-out probes.
- The pool is every file with `z ≥ z_cut`, bounded:
  - **at least `P_min`**: the top `P_min` by z if fewer pass;
  - **at most `P_max`**: the top `P_max` if more pass.

  A flat distribution never yields three candidates, and a spiky one never yields three
  thousand.
- **Start at `P_min = 30`, `P_max = 300`**: 84% of questions hold an answer within 300 on
  today's signatures.
  - `z_cut` comes from the sweep.
  - Once version-2 data is in, the cut is lowered to where its recall shows diminishing returns.
    A better phase 1 (scales on both sides, §4.2) should let a smaller pool hold the same
    answers, and phase 2's cost is linear in the pool.
- The median, MAD, threshold and top-`P_max` selection are computed on the host over the file
  scores (`normalization::robust_z`, §9.9): a few thousand numbers a selection.

## 5. Phase 2a: phase locks, the lock-on logic

### 5.1 What a lock is

The scan scores a bag of tokens. A true hit's strongest evidence is an **ordered run**:
consecutive question tokens agreeing with consecutive section tokens, a diagonal in the
(question token × section token) agreement matrix. A false hit's strongest point is a lone spike
(hit maps §5).

### 5.2 The matrix

For each pool section, every (section token `t`, question token `i`) pair is read at each
signed layer, **both sides signatures with their magnitudes**: `x_l(t, i) = Σ_h (qs_h · gs_h) ·
acc_h`, each head's integer dot product of the two sides' stored values `s · (1 + L)`, times the
question token's and the section token's head scales `G · r_{l,h}` (§4.2's scaled reading, the
question being its own stored signatures).

Each **question row is standardised by its own spread** over the pool: `σ_l(i)`, the standard
deviation of `x_l(·, i)` over every pool token. A question token that agrees with everything —
the chat framing — then reads near 0 everywhere (hit maps §7.4, observation 5). The row's mean
need not be subtracted: the filter (§5.3) adds each pair and subtracts its anti-diagonal partner
in the same row, so a mean cancels. The kernel holds each reading as a **level**, an integer:
`y_l = round(x_l · 1024 / σ_l(i))`, clamped to ±2^19.

### 5.3 The filter

At each pair at least `HALF = 3` from every edge of its section and of the question:
- `D` is the sum of the 7 levels on the diagonal through it, `(t − 3, i − 3)` … `(t + 3, i + 3)`;
- `A` is the sum of the 7 levels on the anti-diagonal through it;
- the filtered value is `f_l = max(0, D − A)`, per layer.

Pairs nearer an edge read zero: the filter sees too little of them.

A loud row or a loud column lies on the diagonal and the anti-diagonal alike, so it cancels, and
so does plain smoothness. Only an ordered run survives.

### 5.4 The score

- **The layers added**: `w = f_15 + f_43 + f_47`. A lock held on every layer counts three times;
  one held on a single layer still counts.
- **A run** is consecutive pairs along one diagonal with `w ≥ θ`, **θ = 2 standard deviations**
  of the 7-pair mean, `7 · 2 · 1024` in levels. The sweep of §10.1 chose it among 0.5, 0.7, 1,
  1.4, 2, 2.9, 4 and 5.7 on the tuning questions: below 2 weak agreement adds up into noise, and
  above it too few sections clear θ to fill the shortlist (4 places 32 of the battery's 128, 5.7
  places 8).
- **A section's score is its largest run sum**; a file takes its best section. Phase 1 keeps each
  question's **50** best files (`formulas::SHORTLIST`), ranked by the lock joined with the exact
  matches (§5.8).
- **A file's best is not corrected for how many sections it has.** Ranked instead by how unlikely
  its best would be among `n^α` sections that do not answer — `−ln(1 − F(s)^(n^α))`, `F` the
  question's own section scores (`three_phase::formulas::file_locks_corrected`, tabled by
  `provenance_gates evaluate`) — every strength from 0.25 to 1.25 puts the answer in the top 50
  less often: 62 of the 102 tuning questions uncorrected, 62, 61, 60, 57 and 55 corrected, and on
  the battery 73 against 73, 72, 71, 69 and 67. The answers are themselves files of many
  sections; what buries them is files whose runs score higher, not files with more draws.

Measured before the sweep, at the θ of 1 and the shortlist of 100 the score was first built with
(hit maps §7.5–§7.8): over the depth-2 knowledge base (16 questions, 392 files, 3.0 M tokens), the
sum at θ 1 puts the answer first on 7, in the top 10 on 12, and in the top 100 on all 16. That
was the shortlist the three phases placed 15 of 16 answers from (§6.6); production runs θ 2 and
a shortlist of 50 (above, §9.10). The weakest layer at
θ 2, the score first built, locks the answer on 3 of 16 and nothing on the other 13. The "16 of
16 first" first reported for it was the sweep's ranking counting a question every file scored 0
on as its answer tied for first. A shortlist needs the answer in it more than it needs it first,
and the sum keeps a lock that one layer misses.

### 5.5 When locks are read

The question window is fixed for the turn, so a file's locks are read **once per turn**:
- at the opening, for the opening pool;
- at a reprojection, only for files new to the pool, against the turn's spreads.

### 5.6 The kernel

`prov_lock_score.cu`, two launches for a batch of questions against the pool, the score exactly
`sig_v2::lock_score`'s given the same spreads and row weights. `run_prov_lock_count` runs the
statistics and counts each row's hits over a sample of the pool (§5.7); the host turns the hits
into weights; `run_prov_lock_score` scores every section under the spreads and the weights:
1. **Statistics** (`prov_ls_stats_kernel`): every question row's readings over every pool token,
   at each layer, summed — INT8 MMA on the scan's chunk machinery (`bdp_v2_chunk.cuh`), f32 within
   a warp, f64 past it, in an order the shape alone fixes (a fixed grid of CTAs, each warp's sums
   added in order), so a launch's spreads are the same every time. `prov_ls_spread_kernel` turns
   the sums into `σ_l(i)`.
2. **Hits** (`prov_ls_score_kernel<true>`): the score pass below over the sample's sections only,
   marking each row that reaches θ at any pair instead of following runs.
3. **Score** (`prov_ls_score_kernel<false>`): a CTA per (question, segment of up to 1,024 columns
   of a section), reading its segment in chunks of 128 tokens, 122 filtered columns each:
   - each layer's levels from the MMA into shared memory, filtered, added to the layers before
     it. Every layer is read for every chunk: a pair below θ after one layer can still reach it
     with the next;
   - one thread a diagonal for the runs, each diagonal's open run carried from chunk to chunk;
   - a segment's CTA starts reading a question's length and the filter's reach before its
     columns, so every run that ends in it is whole there; a run it sees cut is a part of one
     that is whole elsewhere, never larger.

   A question's levels and filtered sums are held whole in the CTA's shared memory, two
   `[rows][129]` int planes beside ~20 KB of static arrays, so a question brings at most **72
   rows** (`LOCK_QUESTION_ROWS`, `LS_NQ_MAX`): the most that fits the 99 KB a block may opt into
   on sm_86, sm_89 and sm_120, which a `static_assert` in the kernel holds. The question window
   (§3.1, 64 tokens) sits under it. A bound of 128 refused every question past ~75 rows at launch.

Past the levels everything is integer, exact in any order. Measured on BlackWorld (RTX PRO 5000):
16 questions (617 rows) against the depth-2 pool's 3.0 M tokens in **91 ms a launch**, every one
of 13,312 section scores equal to the reference's (`provenance_gates lock-score-gpu`). The
weakest-layer score took 43 ms, because most chunks stopped after L15. In the three-phase harness
phase 1 takes 0.7 s with the pool's layout and copy, against 32.4 s for the same reading on the
host, and gives the same shortlists.

### 5.7 Common rows weigh less

A deep miss — an answer file thousands of files down the lock's ranking — is a file whose run is
outscored, not one that fails to lock (§10.1): every one of the battery's misses locks somewhere.
What outscores it is a run over the question's framing, the words every question of a kind
shares — the crate it names, the request for the callers — which phrases in docs and comments
across the knowledge base echo in order. The identifier the question turns on is a few tokens,
so its run is short. (The battery's framing is never quoted here: a doc that quotes it locks on
every question that uses it.)

So each question row is weighted by how common its lock is, and the weight moves what a run adds,
never whether a pair joins one:
- **The count.** Over a fixed sample of the pool — `LOCK_SAMPLE` (512) sections spread evenly by
  index, `sig_v2::lock_weights::sample_sections` — the sections in which the row reaches θ at any
  pair. Commonness is a property of the row in its question, so a sample measures it: a framing
  row locks in many of the 512, a distinctive one in few or none. The count launch costs the
  statistics pass and 2% of a score pass.
- **The weight.** `(count + 1)^(−β)`, divided by its mean over the question's rows the filter
  reaches (`row_weights`), so the rows average 1: a run over every row adds what it did
  unweighted, a run over framing adds less, a run over the identifier more. β = 0 is the
  unweighted lock exactly.
- **Gate unweighted, sum weighted.** A pair joins a run at θ on its unweighted value, and adds
  `round(value · weight)` (`ls_weighted`, `lock_score::weighted`). Weighting before the gate would
  split a genuine run at every common token in it, and let noise on a rare row cross θ.

The weight is the row's alone, the same at every layer: a per-layer weight needs the layers'
filtered values held apart in shared memory, a third `[rows][129]` plane the score pass has no
room for (§5.6).

Measured with the β swept on the tuning questions and the battery (same session, β 0 the
control): β 0.25 took the answer into the top 50 for 3 more questions of each set but put it first
for 7 against 17 of the tuning questions and 11 against 16 of the battery's, and placed fewer; β
1 lost on every count. The sample counts saturate — nearly every row, an identifier's included,
reaches θ somewhere in 100 to 500 of the 512 — so they cannot tell framing from content, and
production runs β 0.

### 5.8 Why a deep miss misses, and the formulas swept against it

Read run by run (`lock-score` with `check`: each file's best run as the question text and the
section text it spans), eight deep misses of the battery (answers ranked 239 to 5,969) fail in
four ways, and in none of them does the answer fail to lock:
- **Structure over identity.** A direct question's phrase naming a function lines up with the
  section header of any function, a run of 10 tokens; the identifier's own run, where it locks at
  all, is 3 to 6. In two of three direct questions the identifier did not lock in its own file.
- **The battery quoted.** Two docs that quoted the direct questions' framing word for word
  (since rephrased) were the best two files for every direct question.
- **A long name floods.** A model name of 15 tokens, written in hundreds of files, runs at ten
  times the answer's score.
- **The question's own words elsewhere.** Docs and comments that phrase the question's framing
  win; one battery answer is better given by the file whose sentence the question copies.
- **No shared words.** A question about how a mechanism works, in words its answer file never
  uses, finds the files that use them.

Per pair the answers' runs are as sharp as the winners' (17–22k levels against 19–42k): they lose
on length and on what they match, not on strength, so a run's shape alone cannot lift them.

`lock-score` with `dump` lays each question open for offline scoring (`conversation::lock_dump`):
its rows (token, scales, spreads, sample count, the pool's sections holding the token) and its
candidate files — its best `dump` files by the lock, its answers, and the files of its rarest exact
token matches over the whole pool (`sig_v2::token_match`, seeded at tokens held by at most 1% of
the sections) — each section with its three best runs on distinct rows, value by value
(`sig_v2::lock_runs`), and its longest exact match. `provenance_gates rescore` sweeps over two
such dumps, tuning on one and reporting on the other:
- **row weights** — the model's Q magnitude, which the levels cancel; the rows the best files'
  runs share; the token's rarity in the pool; the sample count;
- **run shapes** — the sum, the best window of a length, a diminishing sum, the mean times a
  capped length, the rarity of the rows covered;
- **joins** — a file's best run, its best runs on distinct rows added, its best section and a
  share of its second;
- **exact matches** — the rarity of the longest match, added in standard deviations, or given
  slots of the shortlist.

A formula's rank is among the candidates, not the whole pool, so the sweep screens; a live probe
measures what it chooses.

**Measured** (2026-12-09, dumps of the lock's best 300 files; an answer among the best 1 / 5 / 10 /
50 of its question's candidates):

| formula | tuning (102) | battery (128) |
|---|---|---|
| the lock | 14 / 32 / 41 / 60 | 15 / 37 / 45 / 69 |
| + exact match ×1 | 17 / 50 / 60 / 80 | 16 / 54 / 68 / 97 |
| **+ exact match ×2** | 21 / 52 / 58 / 82 | 19 / 60 / 72 / 100 |
| best of 216 combinations on tuning (best 5 pairs of a run, + exact ×2) | 14 / 52 / 60 / 84 | 16 / 61 / 68 / 104 |

The exact match is the lever; nothing else moved the held-out set reliably:
- Q magnitude, at any power or on any one layer: 68–69 of 128, flat — once a row's levels are
  normalised, its Q scale ranks nothing.
- The token's rarity as a row weight: the tuning set's top 1 rises (23 against 14) and the
  battery's falls (11 against 15) — fitted to the tuning set.
- The rows the best files' runs share, weighted down: as low as 51.
- The sample count: 81 at β 1 against 60 of the tuning set's — the sets disagree.
- Run caps, decays and capped mean × length: mixed. Multi-run joins: 73–75.
- Combined, the best of the grid adds about 4 to exact ×2, inside a run's spread.

**In production.** Phase 1 ranks each question's candidates — the lock's best
`exact::EXACT_CANDIDATES` (300) files and the files of its best `EXACT_SEEDS` (50) rare matches,
seeded at tokens held by at most `EXACT_RARE` (1%) of the sections — by the file's lock and its
exact value, each standardised over the candidates, the exact value weighted `EXACT_WEIGHT` (2),
and shortlists the best (`three_phase::exact::joined_order`). A file's exact value is its best
section's longest match with the question's tokens, each matched token weighted by
`ln(n / (df + 1))` over the pool's `n` sections, floored at 0.01. The pool's token ids come from
its signature windows' records (`SigWindow::tokens`) and are kept between calls by window
fingerprint (`three_phase::pool_tokens`), so an unchanged pool is read once. The question's are
the turn's prefill over its question window on the live path, and the tokenizer's in the probe.
The dump carries each question's candidates and values, and the weight is the dials'
`exact_weight`: at 0 the shortlist is the lock's.

**Live** (BlackWorld, 2026-12-09, the battery's 128 through the selection probe on one build, the
weight its only difference; `evaluate <dump> <weight>`):

| phase 1 | shortlisted | kept | placed | exact matching |
|---|---|---|---|---|
| the lock alone (weight 0) | 72 | 65 | 54 | 3.6 s |
| **+ exact ×2** | **94** | **77** | **64** | 2.7 s |

The exact matching costs about 25 ms a question once the pool's tokens are held.

## 6. Phase 2b: reverse attention

### 6.1 The idea

Forward attention, the question's Q against the content's keys, needs the pool's K. That is
3.4 M keys a question, read from disk (attention §4). Reverse attention turns it around:
- **the content attends to the question**: every stored signature of a pool file, its content
  and its calibration windows, is a query;
- **the question's keys**, held on the GPU since capture, are the keys.

Nothing is read from disk: the queries are the resident gallery.

### 6.2 The logit

For a content token `t` (query) and a question token `j` (key), at layer `l` and KV head `h`:

`x(t, j, l, h) = G_t · r_{l,h,t} · scale_{j,l,h} · Σ_d (1 + L_{t,l,g(d)}) · s_{t,l,h,d} · k₈[j, l, h, d] / √256`.

- This is §4.2's int8 MMA with the question's K in place of its Q.
- It splits its K-loop at the head boundary, so each head's 256 dims accumulate apart: attention
  is per head.
- The gallery token's scales `G_t · r_{l,h,t}` are applied per element in the epilogue. Here the
  content's magnitude is the query's own temperature, so it is meaning, not loudness.

### 6.3 Density per question key

> **Measured 2026-12-02** (`docs/results/provenance_hit_maps_2026-12-01.md` §7.3, sixteen
> depth-2 questions over 390 files): the density is **soft** — T = 2, with L43 + L47 or all
> three layers — and §6.4's key aggregate is the **mean over every question key**. That reads
> the answer first on 8 of 16 and in the top 5 on 12–14. The hard reading below (T = 8, the best
> 3 keys) puts it first on none: a file of many content tokens always holds one that meets some
> question key hard, so the largest files win every question. The text below is the design as
> first written, kept for what it explains; the parameters are the measured ones.
>
> **Measured 2026-12-03** (hit maps §7.7): run **after the lock**, over each question's 50 best
> lock files, reverse attention at T = 4, every question key's density averaged, all three
> layers, standardised across the shortlist and cut at **τ = 1.0** keeps 7.0 files a question and
> every answer the lock shortlisted (14 of 16). As a ranker inside the shortlist it is first on
> 8; its worth is the cut. Phase 3, forward attention over what it keeps, brings the survivors
> within the projection's budget.
>
> **In production** (§9.10, the sweep of §10.1): T = 8 (`lse ×8`), L47's heads alone, every
> question key's density averaged, standardised across the shortlist, joined with phase 1's
> score at weight 0.5 and the sum's z cut at **τ = 0**, which keeps about half the shortlist.

The reading that worked for forward attention was **per key, hard, and free of length**
(attention §3, §3.1). Mirrored, for question key `j` and file `f`, over the file's content
tokens `T_f`:

`D(j, f) = (1/T) · (lse_{t ∈ f}(T · x(t, j)) − ln |T_f|)`, at T = 8.

As T grows this becomes `max_{t ∈ f} x(t, j)`, the hardest content token, which is the
statistic the scan kernel already keeps per (row, case).
- **The max is built first.** It is exact, it is one pass, and its forward twin measured
  alongside lse.
- **The lse is a second pass, built only if it measures better.** The same kernel again, with
  the epilogue adding `exp(T · (x − max))` against the first pass's max. That is exact and
  cannot overflow, because `x ≤ max`.

**The case is the section, and a file takes its best section**, as in phase 1 and the locks:
- each content section of a pool file is one case, and `T_f` is that section's tokens;
- each calibration window is a case of its own;
- the file's reading is its best case's.

### 6.4 From keys to a file score

> **As built** (`three_phase::formulas::reverse_scores`, `cut_scores`): per layer-head, a
> section's reading is the mean of **every** question key's density; a file takes its best
> section; the readings of L47's two heads are averaged, with no `w²`; and that one score a
> file is standardised across the shortlist, on the host. The list below is the design as first
> written.

- Per (case, layer, head), the case's reading is the mean of its **best 3 question keys'**
  `D(j, f)`. The best 1–3 query tokens carried forward attention; the mean over every token was
  at chance.
- Per (file, layer, head), the file takes its best case.
- Each (layer, head) reading is **standardised across the pool**, at runtime.
- The heads are averaged within a layer, and the layers combined with `w²`.
- The result is the file's **reverse score**.

**What is cached is the raw reading.** A file's per-(layer, head) readings are cached per
(turn, file), as the locks are. The standardisation across the pool and the fusion run again at
every selection, over the pool as it is then, so a file's score never carries a scale from a pool
that has changed.

### 6.5 What is known and what is not

Measured at L43/L47, with signs only and aggregated over content tokens rather than question
keys:
- **weak alone:** top 10 for 21–23%, 2–3× chance;
- **fused with phase 1, it deepens recall**: 98% at 1,000 against 93%.

The mirrored formula (per question key, hard, length-free) and L15 with magnitudes are both
unmeasured. Measuring them is the first job once the version-2 signatures exist (§10).
- The mirrored formula can be refined on L43/L47 before then, with today's captured question
  keys.
- If reverse attention at L15 does not carry phase 2, the fallback is **forward attention over
  the pool**, which is measured (L15 fused 36/59/66%). It is held behind the chunk prefilter
  (centroid or `sign(K)` popcount, 0.06–0.24% of keys read, no loss). It is a fallback because
  it reads the pool's K from disk.

### 6.6 Phase 3: forward attention over what the cut keeps

Phase 2's cut leaves a handful of files a question (hit maps §7.7: 7–13). Phase 3 orders them for
the projection's budget by **forward attention**: the question's raw Q attending to their stored
keys. It is the best ranker measured — over every key of the depth-2 knowledge base it put the
answer first on 14 of 16 (hit maps §7.1) — and here it reads only the survivors.

**Measured** (hit maps §7.8, 16 depth-2 questions, lock top 100 → reverse cut at lse ×4 τ 1.0 →
forward): per-key ×16 on L43 + L47, the question's tokens averaged, puts the answer first on 12
and within a 57,344-token budget on 15 of 16; the miss is the one the cut dropped. That was
before the sweep: production reads per-key **×4** on L43 alone, the mean of the question's 3
largest tokens (§9.10).

**Where it runs: the card, over keys made resident for it (§9.11).** Production reads one layer,
L43, its keys requantized to Q2_K and held beside the signatures. The host path below reads the
stored keys at every signed layer where they lie; it is the offline harnesses' reference
(`provenance_gates lock-reverse`, `qk-bench`, `requant`), the measurements below are its own, and
it is what established that one Q2_K layer suffices.

**From the stored codes, a chunk at a time in cache.** A quantized K band is channel-oriented: a
32-element block per rank holds that rank's 32 tokens under one scale `d_r` (and a minimum `m_r`
where the format has one), and the band carries an outer scale `s`, so a key is
`k[t, r] = (d_r · c[r, t] + m_r) / s`. A chunk holds `head_dim × 32` codes a head; the queries
against it number `n_q × head_dim`, and phase 3 brings every question that keeps a section to it
at once (~170 query tokens a chunk on the 16 questions). So the scales go into the codes, not
the queries. Each block's 32 codes are widened with `d_r`, `m_r` and `1/s` straight into a
`[dim][token]` tile of the head's keys, each row laid at the dim the chunk's palette map gives
it. The queries, in the dims K was stored in, are multiplied against the tile as they lie: no copy,
no reorder, no per-chunk weights. The tile is 32 KB at 256 dims and stays in L1 while every query
passes over it. No section's keys are ever laid out. `candle_nn::kv_cache::cold_key_logits_into`
does this for Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 and reads any other band through its codec. It
runs eight queries a block with fused multiply-adds on AVX-512 and two on AVX2 + FMA, the whole
call compiled for each and chosen once a call. Both sum over the dims in the same order with the
same rounding, so the three dev machines give the same bits. It equals `decode_cold_keys` dotted
with the queries to float rounding (`cold_logits.rs`'s tests: the five formats under palette maps
and outer scales, an exact Q8_0 case to the last bit, and every block size against one query at a
time bit for bit).

Folding the scale into the query instead, `q · k_t = Σ_r (q_r · d_r / s) · c[r, t] + Σ_r q_r ·
m_r / s`, was measured first. It costs the queries' reorder into each chunk's palette order and a
per-band weight pass, both `n_q × head_dim` a chunk. With many queries a chunk those passes were
half the logits' time; the tile is `head_dim × 32` whatever `n_q` is.

Measured on BlackWorld (`provenance_gates qk-bench`, Ryzen 9 9950X3D), the depth-2 pool (2.99 M
tokens) at L43 and L47, both heads:
- every K band there is widened from its bytes (1,499,376 of 1,499,376);
- reading the keys from the log: 3.3 s for the whole pool;
- **one question (39 tokens) against every key: 0.31 s direct, 2.74 s decoded**;
- **617 query tokens at once: 4.05 s direct, 10.47 s decoded.** The direct path now passes the
  decoded float GEMM batched as well;
- the two paths' logits agree on the 40 sections compared, and phase 3 run on the direct path
  ranks the 16 questions exactly as it does decoded (hit maps §7.8).

**Sections, not files.** A file costs its whole length today, so a large survivor — `zenj.md`
264 K tokens, `unbounded_agents.md` 105 K — is read whole and placed whole or not at all, and a
large wrong file ranked just above the answer can take the budget's room (hit maps §7.8, e06 at
32 K). Phase 3 reads the sections phase 2 ranked high and places sections in its order until the
budget is full.

**What the cut cost once the range was filled by section** (BlackWorld, 2026-12-27;
`candle-conversation/examples/experience_arms`, `--cut`). The cut was tuned at openings, under a
57,344-token budget. At 180,224 tokens, filled a section of each file at a time, a file it drops
frees no place: it gives the others a later section. 348 windows of 49 calibration conversations,
almost all of them taken inside the reasoning, each placed again under a looser cut. *Opened* is
the share placed of the files the conversation went on to open with a tool, which selection had
not given it; *depth*, the share still placed of the sections it had placed of the files that
window attended to. Errors are with a conversation the unit.

| Cut | Opened | Over today's | Depth | Files | Tokens |
|---|---|---|---|---|---|
| at 0 | 8.9% | | 100% | 23.6 | 177,079 |
| at −0.5 | 11.5% | +2.6 ± 1.1 | 77% | 33.2 | 178,201 |
| at −1 | 15.3% | +6.4 ± 1.7 | 69% | 40.6 | 178,427 |
| none | 16.6% | +7.7 ± 1.8 | 65% | 47.4 | 178,594 |
| at 0, phase 1's best 10 spared | 10.6% | +1.7 ± 1.0 | 96% | 25.7 | 177,236 |
| at 0, phase 1's best 20 spared | 13.2% | +4.3 ± 1.4 | 89% | 29.8 | 177,606 |
| at 0, phase 1's best 30 spared | 15.3% | +6.4 ± 1.7 | 80% | 35.0 | 177,975 |

Sparing phase 1's best 30 gains what a cut at −1 does and keeps more of the depth.
Chosen on those 49, it was read again on the eight conversations that ended after, 55 windows:
26.6% opened against 18.8%, **+7.8 ± 2.7**, with 85% of the depth.

**It is not in production: the answers were no better.** Sparing 30 ran as the battery's C1 and was
stopped after 54 questions: 51.4% recall against 56.9% for the three earlier runs of the same
questions with none spared (−5.5 ± 3.4). Part of one run settles nothing, but it leans the wrong
way. What a conversation goes on to open is not, alone, a measure to choose a setting by.
`CUT_SPARES`
is 0.

## 7. Fusion

**As built, the phases are joined on the host, by standardised scores, not fused by rank on the
device** (`three_phase::exact`, `formulas`, `place`; §9.10). There is no reciprocal rank fusion
and no device-side ranking. The host reads back each phase's raw readings and computes:
- **the shortlist**: each candidate file's lock and its exact value, each standardised over the
  candidates, the exact value weighted 2, the best 50 (`exact::joined_scores`);
- **the cut**: the reverse score and phase 1's joined score, each standardised over the
  shortlist, the joined weighted 0.5, the sum standardised again and cut at 0
  (`formulas::cut_scores`);
- **the order**: the forward score, plus the cut score weighted 0.5, less the file's size (its
  tokens' log) weighted 0.5, each standardised over the kept files (`formulas::order_scores`);
- **the fill**: sections placed in that order, in rounds, into the budget
  (`formulas::fill_sections`).

A file a phase has no reading of — a shortlisted file with no reverse summary, a kept file phase
3 did not read — takes no part in that phase's mean or spread: it reads negative infinity, so
it is cut, or ordered last, alone, and every other file's score is what it is without it
(`formulas::standardised`).

The rest of this section is the design as first written, which was not built.

Per pool file, phase 2 has six features:
1. its phase-1 rank within the pool;
2. its content lock peak;
3. its content lock long runs;
4. its calibration lock peak;
5. its calibration lock long runs;
6. its reverse score.

The calibration lock features stay only if the battery shows they earn their place (§5.2).

They are fused by **reciprocal rank fusion**, `Σ 1 / (60 + rank)`, the formula measured
(rerank §3). Fusing by rank beat fusing by score at the top. Per-feature weights replace the
equal votes once swept, per model.

The fused ranking is computed on the device and is what the host reads back (§9.5).

## 8. Placement: the selector

The fused score finds the answer, and **the selection's existing selector decides what is
placed** (`provenance/selection.rs`, `SectionSelector`). It already has the three parts placement
needs:
- **a leaky belief per member**, which is momentum. The leak `beta` is `1 − λ`, so λ = 0.5 is
  `beta = 0.5`. A file that spikes in one reprojection must keep scoring to build belief.
- **a gate with hysteresis**: a member is selected when its belief reaches `min_score` and
  evicted when it falls below `evict_score`, so a selection can be empty. The tools gate is
  800/600 today.
- **group budgets**: `max` evicts the weakest, and `min` force-fills from the top.

What it is fed:
- **The belief accumulates a band value**: the file's phase-1 robust z on the band (§4.5). That
  keeps "1000 = 1 in 100" as the meaning the thresholds were set on, and a file with no evidence
  reads 0 and clears nothing.
- **The order among the members the gate admits** is the fused ranking (§7), which is what phase
  2 measured. The budget's `max` keeps the best by fused rank, and its `min` fills from the top of
  the fused rank.
- The thresholds and `beta` are re-measured per group on the robust z (§10).

Momentum within a turn was measured in rerank §6, against the last reprojection's top 10 alone:
- 13.1 wrong files placed a turn against 16.2;
- 1.5 swaps a reprojection against 2.9;
- for 4 points of recall.

The selector is host state over the read-back ranking and bands: a few hundred numbers.

**Belief lives within a turn.** Each turn starts from zero, as it was measured. Carrying it
across turns waits for multi-turn questions with known answers, which can show whether a file
the conversation stays on should stay placed.

## 9. Kernels

**The aim is adjustments, not new machinery.**
- The scan stays an IMMA kernel (`bdp_v2.cu`, in place of version 1's `bdp_imma.cu`): the same
  tiling, the same chunk grid, the same ballot dense-ranking, rank windows and global per-case
  accumulators.
- What changes is how its operands are loaded and what its epilogue keeps. Five epilogues share
  one main loop.

### 9.1 Capture: `prov_sig_layer`

Version 1's `prov_sign_pack` read one sub-band's Q from an R16 chunk and wrote a u64 of signs per
token. `prov_sig_layer.cu`:
- **Pass 1** runs per (32-token block, signature layer). A CTA of 8 warps covers the layer's 2
  heads × 4 palette bands. It writes:
  - the signs, each dim at its place in the model's importance order;
  - `Σ|q|` per dim group, into 16 KB of shared memory (128 groups × 32 tokens);
  - the level bits against the layer mean;
  - each head's RMS `S_{l,h}` per token, to scratch.
- **Pass 2 runs on the host, at seal** (`sig_v2::capture::assemble`). It computes
  `G = √(mean_{l,h} S_{l,h}²)`, then writes the header: `e_G`, the six `e_{l,h}` and the token id.
  - A block's parts come from two places: the kernel reading a block still native, and the
    parts the gap saved for a block it converted (§9.1a).
  - Joining them is a few float operations a token, off the decode loop, on parts already on the
    host.

**Deterministic, bit for bit with the CPU reference** (`prov_sig_layer.cu`, `sig_v2::capture`):
- **A level compares integer sums.** Each |q| is rounded to a multiple of 2⁻¹², and τ is held in
  quarters, so the device's order of addition cannot move a bit.
- **A head's sum of squares is taken a palette band at a time** and the bands added in order, with
  no fused multiply-add.
- The kernel's parity test checks every byte of every part against the reference on Qwen4Exp's
  own orders (`gpu_capture::tests`).

### 9.1a The gap

The gap converts a block's R16 bands before seal, and Q lives inside them. So for a job on a signed
layer, the gap runs the same kernel before its convert and keeps the 88-byte layer parts on the
host for the catch-up to hand to the installed chunk, as it keeps the sign bits today. A job on a
layer that is not signed captures nothing.

The model's importance order (dim → place) is in constant memory. Reordering costs nothing: each
dim's sign and level are written to its place. The reads are the same as today, plus about two
small passes over data already in registers. Capture is at seal, off the decode loop.

### 9.2 Probe: `prov_probe_rows`

It reads Q or K (by offset) of the probe tokens at the signature layers from the slot's R16
blocks, through a descriptor table. It writes int8 rows, each dim at its place in the model's
importance order as the gallery stores it, plus a scale per (token, layer).
- One launch per selection.
- A sibling expands stored version-2 records to int8 rows for stored probes, with each record's
  own scales (§3.2). The chunk exclusion's sample is its main user (§9.8).

### 9.3 The scan: `bdp_v2_accum_kernel`

| Part | Version 1 (`bdp_imma_accum_kernel`) | Version 2 |
|---|---|---|
| Gallery (B) operand | sign bits expanded to 0/1 bytes in registers, once per chunk | sign + level bits expanded to {−2, −1, 1, 2} in the same once-per-chunk expansion. A K-step's level bits sit at a fixed shift (rotary pairs in steps 0–1, singles in 2–3, fours in 4–7), so it is one more shift-and-mask per nibble |
| Probe (A) operand | sign bits expanded to 0/1 into shared, once per tile | int8 rows copied into shared in the same fragment image: no expansion. 16 KB a tile, as now |
| Accumulator | `m11 = popc(q ∧ t)`, agreement by the identity `512 − pq − pt + 2·m11` | the dot itself. The per-row popcounts and the identity are removed |
| Group axis (`blockIdx.y`) | 3 fold groups | 3 signature layers: the same axis, so one accumulator per layer needs no change |
| Statistics | u32 max, u32 shared sums | i32 max, i32 sum, u64 shared sum of squares (`|acc| ≤ 127 · 2 · 512`, so its square needs 34 bits) |

The epilogue is a template parameter:
1. **Votes:** phase 1 (§4.3), as today, signed. The sweep instantiates a scaled twin (§4.2),
   and the loser is deleted.
2. **Stats:** the statistics mode, as today, signed.
3. **Scaled max:** reverse attention (§6.3). Each element is scaled by the gallery token's
   `G · r_{l,h}` from the page's header strip, then max-reduced per (key row, head, case). The float
   max uses the order-preserving int encoding for `atomicMax`.
4. **Scaled exp-sum:** the optional lse pass (§6.3), with float `atomicAdd`.
5. **Pairs:** phase locks (§5.6). Every weighed layer's dot for every (question token, pool
   token) pair, standardised and layer-weighted, written out whole. The filter and the runs are
   their own small kernels over that matrix, so no tile edge cuts a run.

The finalize takes signed statistics. Its math is unchanged, with one rule: a vote whose runner-up
case is absent takes its margin over the segment's mean, since a signed reading has no least value
to stand for "agrees with nothing".

**As built** (`candle-kernels/src/provenance/`):
- `bdp_v2_chunk.cuh`: the shared chunk staging, case ranking, gallery expansion and probe
  fragments.
- `bdp_v2.cu`: the shape readings, with the vote and statistics finalizes.
  - A case's best is kept as `x ^ 0x8000_0000`, an order-preserving word in which 0 still means
    "no token".
  - Sums are two's complement in u64.
  - Speed is measured in the micro harness `candle-kernels/microbench/bdp_v2_bench.cu`. At 1M
    gallery slots × 256 probe tokens × 3 layers on the RTX PRO 5000 Blackwell it takes 2.30 ms,
    against 2.74 ms for the v1 IMMA scan. The scan's 100.7M IMMAs need 1.43 ms at the card's
    measured peak (about 70 G IMMA/s), and the tensor pipe is busy about 69% of the scan.
  - Each 16-row query block's MMAs run in one straight-line block with the previous block's
    epilogue, whose reductions are predicated. The gallery expands through a 256-entry table of
    stored values.
  - The remaining loss is twofold. The first warp of a CTA to read a probe tile misses L1, because
    the 128 KB fragment image streams through it once per CTA. Each chunk also waits at its
    staging and flush barriers. Both are bounded by the 128-register budget of two CTAs per SM,
    since a warp's 16 gallery tokens hold 64 registers on their own. Tried and dropped, all no
    faster or slower:
    - persistent CTAs with double-buffered staging;
    - prefetching probe tiles into L1;
    - carrying the next block's first fragment across, which spills;
    - 32 tokens a warp, which needs 184 registers.
- `bdp_v2_heads.cu`: the per-head passes, scaled, reverse max and reverse exp-sum.
  - The K-loop is split at the head boundary.
  - A gallery token's head scales come through a 256-entry table the host builds with the
    reference's own decoding, so every element's value is the reference's, operation for
    operation.
  - Each case's best is exact; float sums follow the atomics' order.
- `prov_lock_score.cu`: the phase-lock score, fused — statistics, levels, filter, the layers
  added, and runs in two launches (`run_prov_lock_count`, then `run_prov_lock_score`, the host
  turning the first's hits into row weights between them), on the same chunk machinery (§5.6).
- Each is held to its CPU reference on hand-built pages (`sig_v2::gpu_scan_tests`).

### 9.4 Reductions (new, small)

**As built, each of these runs on the host** over what the launches read back: the tally
(`provenance::tally`), the robust-z cut (`normalization::robust_z`, §9.9), and the three phases'
joins (§7, §9.10) — reverse attention's aggregate is the mean of every question key's density on
L47's heads, with no `w²`, and there is no rank fusion. The list below is the design as first
written.

- **Tally:** per (probe, case), `Σ_l w¹_l Σ_i raise(vote)`; per window per √tokens; windows
  summed; a file's best section.
- **Cut:** median and MAD per kind, z, threshold, then top `P_max` with `P_min` as the floor.
- **Reverse aggregate:** per (file, layer, head), the mean of the best 3 keys' D; standardised
  across the pool; combined with `w²`.
- **Fusion:** ranks per feature and reciprocal rank fusion.

Each is a reduction over at most (files × layers × heads) numbers.

### 9.5 What leaves the device

Each phase's raw readings, from which the host computes the joins (§7):
- **phase 1's scan**: every probe token's votes, tallied on the host (`provenance::tally`);
- **the lock**: each question row's spreads and sample hits, and every pool section's score,
  `[question × sections]` (`gallery_arena::lock_score::LockScores`);
- **reverse attention**: for every shortlisted section, at each question key and layer-head, the
  largest logit and the exp-sum at each temperature;
- **forward attention**: each segment's partial — the largest scaled logit and a sum a
  temperature for each (row, head) — merged on the host by log-sum-exp (§9.11).

No fused ranking is computed on the device.

### 9.6 Removed

- **`bdp_bmma.cu`** (b1 BMMA): one-bit MMA cannot carry the level bits.
- **`bdp_scan.cu`**, the scalar scan.
- **`bdp_imma.cu`**, the version-1 IMMA scan, which `bdp_v2.cu` replaces.
- The host fold (`fold_provenance` and its family), the version-1 record, and the CPU scorers
  (`score_slots*`, `window_score`) with every host fallback that ran them.

INT8 MMA runs on sm_80 and later, and the build ships SASS for every machine in the fleet
(`KERNEL_ARCHES` = 86, 89, 120), so the 3090, the 4090 Mobile and Blackwell all run the IMMA
scan. A CPU reference of each epilogue stays in the tests, as the oracle the kernels are checked
against bit for bit on the integers. It is not a runtime path.

### 9.7 The gallery's pages

A page keeps `PAGE_TOKENS` = 32 tokens, group-major as now. Its strips are:

| Strip | Per token |
|---|---|
| 3 sign strips | 64 B a layer, as today's groups |
| 3 level strips | 16 B a layer |
| 1 header strip | 16 B: `e_G`, the six `e_{l,h}`, the token id, 5 B spare |

- `page_ptr` holds one address per (page, strip).
- Every strip is a whole number of 16 B loads, so a page is exactly 256 B a token, with no
  padding.

**As built:** a page holds each scanned layer's region — 32 tokens' signs (64 B each) then their
level bits (16 B each), 2,560 B — and then the header strip, each slot's record header (16 B: the
scales and the token id), so a page of all three layers is 8,192 B (`gallery_arena/pages.rs`).
`page_ptr` holds one address per (page, layer); the phase-lock launch reads the strip at the
page's address past its regions (`gallery_arena/lock_score.rs`).

**Scoring the whole knowledge base on the card.** `POST /v1/substrate/zend/lock-score` captures
each question as `/probe-q` does and scores it by §5 against every file section, the pool made
resident in the gallery under the lock's keep (`GalleryArena::lock_scores`, one kernel section a
turn, §9.10); the battery's `lock` command reads each answer file's rank from it, and its checks
read each section's kept records on the host as the kernel read them
(`lock_check::kept_records`). Measured on BlackWorld before the lock read under a keep: 16
questions (617 rows) against 45.4 M tokens, 22,276 sections — 11.7 GB uploaded in 3.9 s, the
launch 685 ms.

**It checks itself.** A question may bring its own signatures (a capture's `sigs` and its question
token count), so the route scores exactly the records another scorer read; with `check`, every
section of each question's answer and best files is scored again on the host from the launch's own
spreads (`conversation/lock_check.rs`), in levels and in floats, and each launch's first row's
spreads are measured on the host beside the kernel's. On the depth-2 pool (824 sections, 2.99 M
tokens) with the 16 captured questions, under the weakest-layer score at θ 2 the route then
computed: every one of 316 sections scored as the host scores it, the spreads equal to the last
bit, no level at the clamp, and the answers ranked as the CPU sweep ranks them — first on e11,
e13 and e14, no lock on the other 13. The route computes the layers' sum at θ 2 (§5.4,
`sig_v2::lock_score::THETA`), or at the `theta` its request names (§10.1).

### 9.8 The chunk exclusion

The anomalous-chunk exclusion (`docs/incremental_chunk_exclusion.md`) is learned by scanning a
fixed sample of 4,000 calibration questions, as stored probes, against slices of the gallery.
Each sample token's statistics are kept as a mergeable summary.
- It keeps running on version-2 records: the stats epilogue (§9.3) over stored probes expanded by
  §9.2. Its summaries are the per-layer statistics, signed, in place of the fold groups'.
- The wipe starts it from nothing, so its sample and cut are learned again during the re-ingest,
  as it learns today after a fresh substrate.
- Its cut rule and constants are re-measured on version-2 statistics before the exclusion is
  trusted. Today's were fitted on sign agreement.

### 9.9 The switch, as built

- **The parameters.** The engine takes them at start (`engine/signature.rs`): a model listed by
  its GGUF `general.name` (`sig_v2::models`) takes its own; any other takes the approximation,
  its capture layers from the model's attention spacing (`ModelCoreProperties::capture_first`,
  `capture_step`) and its order from its rotary pairs. They are published process-wide
  (`sig_v2::active`), and every read path refuses a history stamped with others.
- **Capture.** On a signed layer the gap captures a block's parts before its convert (§9.1a,
  `docs/kv_quantize_in_the_gap.md` §3.3); the seal reads a block still R16 with the same kernel
  (`ChunkedKvBacking::run_prov_sig_layer`). The parts are assembled on the host with the turn's
  token ids into the records, stored as one PSV2 history a turn. A record of a token whose id
  cannot be placed carries `u32::MAX`, and the capture says so once.
- **Probes.** A live window's rows come from its R16 blocks in place (`prov_probe_rows.cu`); a
  converted block's, and a stored probe's, are expanded on the host from the records
  (`sig_v2::stored_rows`) — a few hundred tokens a selection.
- **The scan is the GPU's alone.** With no arena a scorer scores every file zero; there is no
  host scan, and a failed launch is logged. The tally is the host's (`provenance::tally`).
- **The normalisation is the robust z (§4.5), and the learned backgrounds are gone**
  (`normalization::robust_z`). Every competition reads its candidates on the probe at hand:
  the tool catalog among its members, a turn group among its exchanges (or files, under
  `cases: file`), the knowledge base's kinds by extension (`normalize: kind`). The tail and the
  question window are read apart and max-fused on the band, and the fused band is cut to the
  pool, `Pool::START` (`z_cut` 0, 30–300); a candidate outside the pool reads 0. The seal-time
  `observe`, the collection, dialogue and ingest warm-ups, their load step and their status bars
  were removed with the cache. The pool is cut on the host and bounds what the selector is
  offered in the groups phase 1's scan scores alone; the knowledge base's locks and reverse
  attention read the lock's own shortlist (§9.10). The tool gate's 800/600 keeps its meaning on the band ("1 in 100") and is
  re-measured with the rest of §10 step 8.
- **Storage keeps its names.** The record type and the substrate's accessors are still
  `WideQSig` / `wide_q_sigs`; only the payload changed, to the PSV2 history.
- **The tools.** `provenance_gates` keeps `capture-q`, `q-stats` and `sig-params`; the
  version-1 harnesses that scored stored signatures on the CPU were removed with their scorer.

### 9.10 The selection probe

`POST /v1/substrate/zend/selection-probe` runs the three phases on the daemon's real path for a
batch of questions. It returns two things: **what production selection places** under the
production formulas, and **the raw data every formula of each phase is computed from**, so that any
other formula can be tried offline on the dump without the daemon or a GPU. The battery and
`provenance_gates` evaluate against this probe, not against a copy of the pipeline built in a
harness.

**The questions.** Each is typed text, captured as `/probe-q` captures it: its signatures, and
its raw Q and K bands at the signed layers, the prefilled turn's tokens. Each names its answer
files.

**The production formulas** (`provenance::three_phase`, one constant each). They started from
hit maps §7.7–§7.8; the sweep of §10.1 on the 102 tuning questions moved them to what is below.
Swept with each question bare and read by the last 64 tokens of its user half (§3.1), with a
shortlist of 150 read so that any shorter one is a prefix, they placed an answer file for 49 of
the 102 and, on the held-out battery, for 54 of 128, against 40 under the settings before them
(θ 1, `lse ×4`, τ 0.5), while phases 2 and 3 read 167 sections a question against 180.
Calibration questions locked beside each section's content (§5.2) cost placements under every
setting (23 of 128 at production's) and stay off. A probe run again on the same settings moves by
about three placements, so a difference of one or two between neighbouring settings is noise.

| Phase | Formula |
|---|---|
| 1 | the lock (§5.4) over the content alone, sum **θ 2**; a file its best section; the best **50** files a question |
| 2 | reverse attention (§6), **`lse ×8`**, the question's keys' densities averaged, a file its best section, **L47's heads** averaged, z across the shortlist; **joined with phase 1's score** (its z across the shortlist, weighted **0.5**), the sum's z **cut at τ 0** |
| 3 | forward attention (§6.6, §9.11) over the survivors, `per-key ×4` on L43's Q2_K keys, **the mean of the question's 3 largest tokens**; **joined with phase 2's cut score** (weight **0.5**) **less the file's size** (its tokens' log, weight **0.5**), each z across the survivors; sections placed in that order into **180,224 tokens** (`formulas::BUDGET`: what is left of the range's 360,448 past the seed's half) **in rounds: each file its best section not yet placed that fits**, a typed file's within its type's **`max_share`** of the budget |

**The sweep's budget was 57,344 tokens.** Every table and count in this section was measured
placing into 57,344, the budget production had when the formulas were swept; production now
places into 180,224, and no figure here was re-measured at it.

**Phase 1's best goes first.** Under the settings above phase 3 ordered a file phase 1 ranked
first past the budget's reach for 4 of the battery's 128 (d11, d19, t30, a18), and phase 2 cut
one ranked second for 2 more. Placing phase 1's best `k` files ahead of phase 3's order, swept at
0, 1, 2, 3, 5 and 8, is best at **1** on the tuning questions: 52 of 102 against 49, and 57 of the
battery's 128 against 54. Reserves of 2 to 5 place 60 of the battery's 128 but no more than 49 of
the tuning 102, so they are not taken. Phase 3's order has since come to read phase 1's evidence
through the cut score (below), and the reserve is 0.

**Phase 2 cuts on phase 1's evidence too.** Once phase 1 joined exact matches (§5.8), its order
carried what reverse attention alone discarded: phase 2's cut on the reverse score kept an
answer for 77 of the battery's 94 shortlisted, and keeping the whole shortlist placed no more (63
against 64), since phase 3 then orders more files into the same budget. Cutting instead on the
reverse score and phase 1's joined score (`exact::joined_scores`), each standardised across the
shortlist, the joined weighted `w`, and the sum standardised again (`formulas::cut_scores`), was
swept at `w` 0, 0.25, 0.5, 1 and 2 against every τ, the other dials at production's, over a
tuning dump and a battery dump probed on the same build:

| Cut | tuning 102: kept / placed | battery 128: kept / placed |
|---|---|---|
| reverse alone, τ 0.25 (before) | 61 / 58 | 77 / 64 |
| `w` 0.5, τ 0.25 | 70 / 67 | 85 / 68 |
| **`w` 0.5, τ 0** | **72 / 65** | **88 / 74** |
| `w` 1, τ 0 | 70 / 64 | 89 / 71 |
| `w` 1, τ 0.25 | 68 / 65 | 84 / 70 |
| `w` 2, τ 0.25 | 65 / 62 | 79 / 69 |

Every weight from 0.5 to 1 at τ 0 to 0.25 places more on both sets, so **`w` 0.5, τ 0** is taken.
The sweep read phase 3 over every shortlisted file's sections, so any cut was a computation over
one dump; phase 3 now reads only what the cut keeps (below), so a sweep of the cut probes again
under each setting.
Live on the battery it shortlisted an answer for 93, kept one for 87 and placed one for 73.

**Phase 3 orders on the same evidence, and on size.** With the cut keeping 72 and 88, phase 3
placed 65 and 74. Its order was swept with the cut score joined to the forward score (weights 0,
0.25, 0.5, 1, 2) and the file's size, its tokens' log, taken from it (0, 0.25, 0.5, 1), each
standardised over the kept files (`formulas::order_scores`), against every forward temperature,
reading and lock reserve, phases 1 and 2 and the budget at production's:

| Phase 3 | tuning 102 placed | battery 128 placed |
|---|---|---|
| `×2`, best 8, phase 1's best first (before) | 65 | 74 |
| **`×4`, best 3, cut score 0.5, size 0.5, no reserve** | **69** | **80** |
| the same, cut score 0.25–0.5, size 0.25–1 | 69–70 | 75–79 |
| `×2`, best 8, phase 1's best 3 first | 68 | 75 |

The gain is within a re-probe's noise of three on either set alone but holds across the
neighbourhood on both, so the centre is taken. The cut score carries phase 1's evidence into the
order, so the reserve that placed phase 1's best first is dropped. Of the answers the cut keeps,
phase 3 now places all but 3 and 8. Live on the battery it shortlisted an answer for 94, kept
one for 88 and placed one for 80.

**Each file gives its best section a round.** A section is sealed on its own, under its file's
heading and with the cut marker where more of the file follows (`files::render`), so the files
set takes any of a file's sections without the rest. The budget is filled in rounds over phase
3's order (`formulas::fill_sections`): each file in order gives the best of its sections not yet
placed, by their own forward scores, that fits in what is left, until a round places nothing.
Every kept file is read by its best section before any is read by its second, so a large file
early in the order cannot drown the files after it. The placed sections go to the files set
files in placing order, each file's in line order (`three_phase::chosen`), a pool section named
to the files set by its member name (`files::names::chunk_name`).

Six fills were swept over phase 3's order (`provenance_gates sweep`, `fills.rs`): whole files
only; every file that fits whole and then the best sections of those passed over; a per-file
cap of 2,048 to 16,384 tokens and then the rest; a geometric share of the budget per rank; every
section ranked together by its forward score plus its file's order score weighted 0 to 8; and
rounds. An answer placed (any of its sections), tuning 102 / battery 128:

| Budget | whole files | whole files first | cap 4,096 | together, weight 1 | **rounds** |
|---|---|---|---|---|---|
| 57,344 | 69 / 80 | 69 / 81 | 72 / 85 | 72 / 83 | **72 / 85** |
| 32,768 | 60 / 68 | 63 / 69 | 71 / 81 | 69 / 73 | **71 / 83** |
| 16,384 | 46 / 52 | 56 / 58 | 67 / 70 | 57 / 65 | **65 / 72** |

Whole files first lets a large file that fits spend the budget on sections that do not answer;
at 57,344 the kept answers are 72 and 87, so rounds leave placement almost nothing to lose. The
answer's own best section by its forward score is placed for 72 and 84 of those 72 and 85. The
price is depth: an answer file is placed whole for 27 of the battery's questions against 80, and
about 3,300 of its tokens are placed a question against 7,100.

**Each type of file is capped in the budget.** The knowledge base holds the code beside
documents, configuration and the journal repository, and phase 1 ranks them all together. Hub
documents and journal notes are written in a question's own words about the mechanism it asks
after, so on a question that names no identifier they outrank the code that answers it. On the
battery's twelve architectural questions selection never placed (2026-12-13), 36 of the 180 files
phase 1 ranked best for them were the journal repository's and 22 were docs. The types of
`working_set.type_shares` (`docs/zend_working_set.md` §4.10: journals 0.15, docs 0.35, config
0.15, each file the first type a pattern of which matches its `<repo>/<path>`) cap what the fill
places: a typed file gives a section in a round only while its type stays within `max_share` of
the budget (`formulas::TypeCaps`). A file of no type is unbounded, and the caps are maxima, not
reservations: room a type leaves goes to the files after it.

**The shortlist is not taken in lanes.** Shortlisting the files of no type by their own best 50
and each type by its own best `max_share × 50` beside them was built and probed on the battery's
128 (2026-12-13): an answer placed for 82 against 90 for the one shortlist of 50, the cut keeping
43.6 files a question against 25.5, and no setting of the other dials over that dump placed more
than 87. The architectural questions it was for went from 25 placed to 21: their answers rank in
the hundreds among the code alone, past any lane's reach.

The pool reads each file's type from the classifier the engine installs at setup
(`Substrate::working_set_type_shares`), and the dump carries the types and each file's, so
`evaluate` and the sweep place as production does.

**Live selection is these three phases** (`provenance::three_phase::run`, the selection probe's
own code). A question's first reading (`scheduler::first_reading`) reads the question alone on a
view its admission leaves native, so its blocks are still R16 when it is read; its raw Q and K
come off them,
and the phases run against the resident gallery. **The questions waiting are chosen for
together** (`scheduler::first_files`), on a thread of their own: the pool is walked once, one
lock launch takes up to 2,048 rows of questions, and only the launches run on the scheduler
thread, between steps. A question's scores do not depend on the others in its launch: its spreads
are over the pool and its rows are weighted among themselves. One batch runs at a time, and the
requests that arrive meanwhile are the next. The placed files'
sections become the knowledge base's working set in placing order (`FilesSet::choose`), and
they stand until the next question: no reprojection scans the knowledge base, and the decode's
hit momentum orders, admits and evicts among them (`docs/placed_section_layout.md` §3.2). No
calibration question is locked beside the content (`docs/calibration_ranking.md` §8), so none
is made resident in the gallery for it.

**Where each phase runs.**
- Phase 1: the lock kernel on the resident gallery (§5.6), every pool section scored, **each
  section read as the first two of each dedup code within it** (`formulas::LOCK_KEEP`,
  `docs/gallery_dedup.md`): the keep the knowledge base's scans read under, so the gallery holds
  one copy of each section, at about 44% of its tokens. A section's run is over its kept tokens,
  packed in order; the spreads are over the pool's kept tokens. A section the gallery holds under
  a wider keep is staged for the launch under the lock's own (`gallery_arena::staged`), so a
  score never depends on what another reader widened.
- Phase 2: the reverse modes of `bdp_v2_heads.cu`, every question's keys as probe rows (int8 with
  a scale a head, from the captured K as `prov_probe_rows` makes them), the sections of the union
  of the shortlists as cases, **each read whole from pages staged for the passes** in the wave
  thread's transient tier, never made resident — so reading a shortlist never widens what the
  gallery holds. Past 256 MB of pages the passes run a chunk of whole sections at a time; each
  section's answers are its own. One max pass, then one exp-sum pass at each of the 5
  temperatures. A scan scores every key against every case, so its accumulators grow with the
  square of the questions — 128 battery questions at once wanted 1.7 GB a buffer — and the
  questions run in groups whose accumulators stay within 16 M elements (about 16 questions),
  phases 2 and 3 a group at a time.
- Phase 3: on the card (§9.11), over **the sections of each question's files the cut keeps**, and
  of phase 1's best `lock_reserve` and `cut_spares` (`place::phase3_files`) — every file placement reads a forward
  score of, and no other, so placement is what it would be were every shortlisted section read.
  Each section's L43 K pages come from the host's cache, or from its stored K chunk records of
  L43, read as `vfs_events` and `blob` read (the owner makes one short call to say where they
  are, the reads run on the caller's thread through the sealed reader, and the owner reads only
  what maintenance moved in between), decoded and quantized to Q2_K, and staged for the launch.
  One launch takes every (question, section) pair of a group.

**Why selection holds so little on the card.** The three phases first read the gallery as the
scan route had not: phase 1 made the whole knowledge base resident at every token, phases 2 and 3
widened every shortlisted section to every token, and phase 3's K pages lived with their turns.
Keeps only widen, and a calibration run's first reading scans the whole knowledge base, so no
turn was ever idle long enough to be given up: on WhiteWorld (2026-12-16) 19,645 knowledge-base
turns held 11.65 GB, 593 KB a turn, against 208 KB a turn when the same turns were read at two
per code (`docs/gallery_dedup.md` §3), and the 24 GB card had ~300 MB left for everything else.
Now the gallery holds the knowledge base once, at the lock's keep, and phases 2 and 3 cost the
card only their launch's pages, only while they run.

**The dump** (`provenance::three_phase::dump`, little-endian, versioned) holds, per question:
- its id, its answer files, its token count;
- phase 1: every pool section's score, and the pool's sections (path, tokens), the declared
  types' caps and each file's type;
- phase 2: for every section of its shortlist, at each of its keys and each layer-head, the
  largest logit and the log-sum-exp at the 5 temperatures, and the section's token count;
- phase 3: for every section of the files its cut keeps and its reserve (`place::phase3_files`
  under the probe's dials), at each of its query tokens and each layer-head, the largest logit
  and the log-sum-exp at the 5 temperatures, and the section's token count — L43's two heads
  filled from the card, the other layer-heads empty (the host reference over every signed layer
  is `provenance_gates lock-reverse`). A dial that changes the cut or the reserve reads no forward
  score for a file the probe's dials did not keep, so it is swept by probing under it;
- what production placed, file by file, with its tokens.

A file's figures are its sections' merged (a log-sum-exp of log-sum-exps, a max of maxes), so a
dump serves file-level and section-level formulas alike.

**Evaluating.** `provenance_gates evaluate <dump>` computes production's answer again from the
dump and checks it equals the route's, then runs every reading and cut of each phase, the
tables of hit maps §7.7–§7.8, in seconds on the CPU. A new formula is a function over the dump.

**The dump goes back whole.** The route answers with it, binary (`application/octet-stream`),
and the timings of each step in its `x-selection-timings` header. `provenance_gates
selection-probe` asks for one and writes it to a file.

**Checks.** The kernels are held to their references by their own tests: the lock exactly
(§5.6), the reverse passes over resident turns to the CPU's `reverse_logit` (the largest logit
to the bit, the exp-sums to 10⁻⁴, `gallery_arena::tests_reverse`). Phase 2's int8 keys against
the float keys of the host path are compared end to end: `provenance_gates lock-reverse` runs
the three phases on the host from the same questions' captures, and its cut and placement are
set beside `evaluate`'s.

### 9.11 Phase 3 on the card: Q2_K keys beside the signatures

Phase 3 reads one layer, **L43**, its K requantized to **Q2_K** (hit maps §7.9: one late layer
places every answer phase 3 can reach, and Q2_K places them as the stored keys do, at a
temperature of ×8 rather than ×16). That was the setting before the sweep of §10.1; production
reads at **×4** (`formulas::FORWARD_TEMP`, §9.10).

**The K pages.** A section phase 3 reads has, for the launch, a run of K pages, one a 32 tokens:
K page `i` holds the L43 K of tokens `32 i ..`, `[head][token]` of one Q2_K block (256 values,
84 B: 16 scale bytes, 64 code bytes, `d`, `dmin`) — **5,376 B a page, fixed**, a partial last
page zero past its tokens. They are **staged for the launch** (`gallery_arena::staged`): copied
into the launch's own carve of the wave thread's transient tier with its partials, read, and
given back when it returns. The gallery holds none, so phase 3 costs the card the pages of the
sections it reads only while it reads them; past 256 MB of pages a launch runs a chunk of whole
sections at a time, each pair's answer its own (`gallery_arena::tests_forward`: a pair reads the
same staged among few turns as among all).

**Where the K comes from.** The stored chunks hold K in their own formats, so a section's L43 K is
read from the log (`Conversation::read_stored_chunks`, off the log's owner), decoded, quantized
to Q2_K per (token, head) row and laid as K pages on the host (`three_phase::kstrip`). The bytes
are kept in a host cache (`three_phase::kstrip_cache`, 2 GiB, least recently used out) keyed by
the section's stream and its signature window's fingerprint, and staged from there for each
launch that reads the section.

Building them, over 400 sections spread through the knowledge base (854,531 tokens, 26,896
records, 512 MiB; `provenance_gates kstrip-bench` on BlackWorld, 32 threads):

- **The reads.** A section's records lie end to end, so they are read together, one open a
  segment and one read a run (`SealedReader::read_records`): 0.29 s, against 1.41 s with an
  open and a read a record.
- **The quantizing.** The encoder's scale search runs eight groups of 16 values at once, each
  group's sums in its own order, so its bytes are the portable loop's
  (`k_quants::q2_k_encode`): 0.80 µs a row on one thread, against 5.19. Decoding the records is
  0.52 µs a row and gathering them 0.14.
- **The build after the read**, a section a thread: 0.69 s, against 0.76 s. It does not scale
  with the threads, so the faster encoder shows in the processor time it takes rather than in
  the wait.

**The kernel** (`prov_forward_q2k.cu`): one launch for every (question, section) pair, the pairs
cut into segments of at most 32 pages. A CTA takes one segment and one head; each of its warps
takes 16 of the question's query rows and works alone.

- **The logits on the codes.** A Q2_K value of scale group `g` (16 values) is
  `d (s_g & 15) c − dmin (s_g >> 4)`, so `q · k = Σ_g d (s_g & 15) Σ_{l∈g} q_l c_l −
  Σ_g dmin (s_g >> 4) S_g`, `S_g` the query's group sum. The tensor cores take each group's
  `Σ q c` as one `mma.m16n8k16` k-step (f16 operands, f32 accumulation), and each product is
  scaled by its token's `d (s & 15)` less its dmin term in f32 as it is added. The codes go in
  exactly: the half bit pattern `c` is the subnormal `c · 2⁻²⁴`, so two bytes are spread to a
  half2 and masked, no conversion, and the 2²⁴ is folded into the scale. Nothing of K is
  rounded but its own quantisation; **the query is rounded to half**, which moves a logit by at
  most `2⁻¹¹ Σ |q| |k|` scaled — about 10⁻³ logits at the magnitudes measured.
- **Registers carry the work.** A warp's 16 query rows are its MMA A fragments, loaded once; a
  lane's code bytes for a token are the same for every group of one byte column, only the
  shift differing; a row's 32 logits of a page lie across a quad's four lanes, so the softmax
  reads the accumulators where they are. Shared memory holds a warp's page scales and row group
  sums, and its next page slice, copied in by `cp.async` while the current one is read.
- **The temperatures are fixed, ×1, ×2, ×4, ×8, ×16**: one exponential a logit, squared for
  each next temperature.
- Each CTA writes its segment's partial — the largest scaled logit and a sum a temperature for
  each (row, head) — and the host merges a pair's segments by log-sum-exp. The page table is a
  flat list of K page addresses with each segment's first entry and page count, so the work
  scales with the pages read and nothing else.

**Measured** (`microbench/prov_forward_bench.cu`, BlackWorld sm_120, 16 questions × 40 query rows
× 50 sections × 8,192 tokens, 6,400 segments): **3.87 ms**, 1.70 G pair-tokens/s, 35 T MAC/s,
every sampled log-sum-exp within 1.2·10⁻³ logits of the host's. The steps that got it there:

| Version | ms |
|---|---|
| scalar, K widened per value | 222 |
| WMMA on K widened to half (3.4·10⁻³ off: K rounded) | 6.9 |
| `mma` on the codes, query in two halves, 64 rows a CTA in shared memory | 30 |
| registers: A fragments and accumulators, query in one half | 15.8 |
| codes as half subnormals, no conversion | 7.4 |
| `cp.async` double-buffered page slices | 6.2 |
| dynamic shared memory, exponentials by squaring, groups outermost | 5.2 |
| 168 registers a thread: three CTAs an SM | 3.73 |
| the group sums from the half query, so the bound holds exactly | **3.87** |

At four CTAs an SM (128 registers) the spills cost more than the occupancy gains (4.7 ms). 12
rows a question take 1.4 ms, 128 rows 10.5 ms.

**On the battery** (hit maps §7.9): the 16 depth-2 questions, 710 sections and 3.07 M tokens read
by phase 3. With every K page already built and on the card, phase 3 took 0.29 s against the
host path's 0.5 s; staging a launch's pages adds their copy over the bus (5.4 MB for 16 sections
of 2,000 tokens, under a millisecond at the 3090's 12 GB/s). A cold first call takes 6.4 s,
almost all of it reading the keys off the log and quantizing them. At the ×8 it was measured
under, before the sweep moved production to ×4, it placed 14 of 16, as on the host, and the
figures equal the host requant harness's for Q2_K at ×8.

## 10. Measuring and sweeping

Every measurement is on **held-out battery questions**, never calibration questions.
- Calibration questions find themselves (hit maps §1).
- The 56 questions measured so far are the development set.
- The battery's other ~96 are the check, run unchanged.

In order, once version-2 signatures exist:
1. **Reverse attention at L15:** max against lse, best 1/3/10 keys, the heads averaged against
   taken apart.
2. **Phase 1, shape alone against scales on both sides** (§4.2).
3. **`w²` and `w¹`**, per model; then `wᴸ`, including whether L15 locks.
4. **`z_cut` and `P_min`/`P_max`** against end-to-end top 1/5/10 and phase 2's cost. The cut
   comes down to where recall stops paying.
5. **Pool-wide θ against per-matrix θ** for the locks.
6. **The vote law on signed dots**: top 8 at power 0.5 was fitted on sign agreement.
7. **The fusion's weights**, and whether reverse attention subsumes the locks.
8. **The selector's thresholds and `beta` per group** on the robust-z band (§8), and the chunk
   exclusion's cut on version-2 statistics (§9.8).
9. The signature's own questions (`docs/provenance_signature_v2.md` §7).

### 10.1 The dials, and how they are swept

Every number the host chooses after the launches is one `three_phase::dials::Dials` value —
shortlist and phase 1's exact-match weight, phase 2's temperature, layers, cut and the weight of
phase 1's score in it, the weights of the cut score and the file's size in phase 3's order,
phase 3's
temperature, layers and reading, the lock reserve and the budget — and `place` computes a
placement under any of them. Production's is
`Dials::production()`, from the constants of `three_phase::formulas`. The selection probe takes
each as an optional field of its request (`zend::api::selection_probe`); an absent one is
production's, so a sweep never moves the member's own. Phase 1's two device-side dials ride the
same request: the run threshold `theta`, sent with each lock launch, and `questions_per_section`,
the calibration questions locked beside the content (`docs/calibration_ranking.md` §8). The
probe's shortlist is also how many files' sections phases 2 and 3 read, so one dump read at a
shortlist of 150 serves every shorter one offline.

`provenance_gates sweep <dump> [held-out dump]` reads every setting of the host-side dials from
the dump: each dial alone around production, then every combination, ranked on a **tuning set**
and reported on a **held-out set**, with the files kept, the sections phases 2 and 3 read and the
tokens placed. The tuning sets are `zend/examples/dependency_battery/battery_tuning.yaml` (80
direct questions drawn by `direct`'s rule under another seed, none asking about a function the
battery asks about) and `battery_tuning_written.yaml` (22 architectural questions); the battery's
128 are held out.

**Where the probe's buffers stand.** The reverse and forward launches carve their accumulators
from the wave thread's transient tier (`gallery_arena::transient`), as a draft walk does between
forwards; held ground, provisioned for what forwards take, spilled a 128-question probe's two
1.7 GB reverse buffers to the driver and ran the card out of memory.

## 11. Decisions

Settled with the user on 2026-12-02, each written into the section it belongs to:
- IMMA everywhere; the b1 BMMA and scalar scans are removed (§9.6).
- Phase 1 sweeps shape alone against scales on both sides (§4.2).
- Robust z by extension for the cut, starting at a pool of 30–300 and lowered with data (§4.5).
- A pool-wide lock threshold, measured against per-matrix first (§5.4).
- Content locks and calibration locks, both measured as separate features (§5.2).
- Starting weights from a quick sweep on about 16 questions (§2).
- Reverse attention competes per section, and a file takes its best (§6.3).
- The byte layout scales the level bits down to 128 a layer, so that every part is a multiple of
  16 B (§9.7). The header holds six head scales and the token id.
- Every group runs the two-phase pipeline, with its own measured parameters (§1).
- The switch is a wipe and a re-ingest (`docs/provenance_signature_v2.md` §6).
- Momentum lives within a turn (§8).
- The dim grouping comes from the literature, not a sweep (`docs/provenance_signature_v2.md`
  §2):
  - the 32 rotary pairs are one level each;
  - the 64 most informative dims without RoPE are singles, scored by `E|q| · p(1 − p)` from the
    captured questions' Q;
  - the other 128 dims are in fours.
- The per-probe robust z is the only normalisation, in every group. The learned backgrounds are
  removed (§4.5).
- The build runs capture and phase-1 scan first, then the wipe (a rename of the substrate folder,
  kept as the backup) and the re-ingest. Phase 2 is built while the re-ingest runs
  (`docs/provenance_signature_v2.md` §6).
- The question window is the turn's user text in every group, and in npcd the inbound event
  (§3.1).

From the design review on 2026-12-02, each checked against the code and the captured Q:
- Q and K are both un-rotated in the R16 blocks, so every reading is position-free and nothing
  is rotated (§3.2).
- The int8 scale leaves the model's massive dims out, and they saturate (§3.2).
- A stored probe is expanded with its record's own scales (§3.2).
- The robust z keeps `kind_z`'s small-sample rule. A group with fewer than 8 scoring candidates
  has no z (§4.5).
- The locks run as three passes, with their scale and threshold fixed for the turn (§5.4, §5.6).
- Phase 2 caches raw readings and re-standardises at every selection (§6.4).
- Fusion has six features (§7).
- Placement is the existing selector: leaky belief (`beta = 1 − λ`), a hysteresis gate on the
  band, and budgets (§8).
- The chunk exclusion runs on version-2 records and is relearned in the re-ingest (§9.8).

On the calibration questions, 2026-12-02. The code profile (`zend/src/prompts/projection.yaml`)
asks three more things, landing before the wipe so its re-calibration asks them:
- **`calls`**: a file that calls a name defined elsewhere asks which files call or use it,
  never where it is defined.
  - A direct question ("where is `f` defined, and which files call it?") is answered by its
    callers as much as by the definition.
  - Direct questions were phase 1's weakest category: a median best rank of 15, against 4 for
    transitive ones.
- **Scoped phrasing**: some definition and call questions name the crate or folder, as a live
  question does ("in the kv_cache code, …").
  - They are worded differently each time, never in the battery's template, which stays held
    out.
  - Signatures carry little of an identifier's identity, so the words around it carry the match
    and the locks.
- **`assumptions`**: a file asks what else relies on a constant, layout or convention it shows.
  The battery's architectural third asks exactly this, and no code prompt did.

The dim-importance statistic (`docs/provenance_signature_v2.md` §2) is taken from the battery
questions' captured Q, by the user's decision. It is per-dim magnitude statistics only.

Conversation journals (`@zen/conversations/…`) stay out of ingest, as today
(`branch_ingest/filter.rs`). Every other journal entry is a signed section: about 2,180 on
BlackWorld, every zen thread entry in the repository among them.
