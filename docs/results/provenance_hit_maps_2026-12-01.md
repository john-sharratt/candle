# What a provenance hit looks like — score samples and hit maps, 2026-12-01

The knowledge base's code-reading selection let in about 99 files at a chat's opening, most of
them noise. This records the measurements made while redesigning its score normalization:
- what the scan's raw scores look like on held-out questions;
- what a cut on them buys;
- what dropping common probe tokens does;
- what a real hit and a spurious one look like token by token.

The last measurement asks whether the scan should match tokens in order (§5). §7 repeats the
attention measurement on version-2 captures, against the knowledge base a depth-2 ingest holds.

The data are BlackWorld's substrate (10,596 code-reading files, 18,508 sections) scanned on its
GPU gallery by the daemon at build 5919 (`86ab62c46`).

## 1. A calibration sample cannot measure retrieval

The first sample scored each of 1,907 calibration questions from 100 files against every
code-reading section (`provenance_gates sample`). It read the question's own section first on
98.2% of questions, with a raw score near 550 against noise under 14. That separation was
nearly perfect.

It is an artefact. A section's scan includes its own calibration questions
(`assemble_member_scans` appends `cal_windows`), so a calibration question sent as a probe
matches itself on every token. This is the self-match trap `provenance_score_normalization.md`
§3.1 describes. The route now takes an `exclude` per probe, which leaves that one calibration
window out and keeps the section's other calibrations (`FileScan::without_calibration`).

What the calibration sample does measure honestly is the noise side: what unrelated sections
score.

## 2. Held-out: the dependency battery's own questions

`provenance_gates battery-sample` probes each battery question as a live turn makes it:
- `/project` prefills the question as a thinking turn and decodes up to 256 tokens of the
  model's reasoning after it.

It then scores four windows of that turn against every section:
- the question;
- the first 64 tokens of reasoning;
- 256 tokens of reasoning;
- the question with the reasoning.

Each score is labelled by whether its section is in one of the files the battery names. No
gallery holds these questions.

The report covers the battery's 138 answer files plus 462 other files picked by seed. Counts of
wrong sections are measured on those and scaled to the kind's 18,508 sections. **n = 56
questions** (d01–d43, t01–t13): the rest were not probed, because each fresh `/project` spent
~216 s in a belief scan that did no work.

**The answer and the noise overlap on a single probe.**
- The best answer section scores raw 7–23 (median, by window).
- The 99th percentile of wrong sections is 13–35.
- 200–900 wrong sections score above zero on each probe.

Raw ÷ √(probe signatures), cut where at most N wrong sections pass per question:

| Window | ≤ 10 wrong: questions / answer files found | ≤ 30 wrong: questions / answer files found |
|---|---|---|
| question | 43% / 27% | 52% / 34% |
| first 64 reasoning tokens | 52% / 27% | 64% / 34% |
| 256 reasoning tokens | 32% / 17% | 57% / 31% |
| question + reasoning | 43% / 22% | 62% / 40% |

The raw score grows with the probe's length: it roughly triples from 10 to 30 signatures, while
the noise barely moves. That is why the score is divided by √length. Dividing by length instead
measured within a few points of √length here.

**Summing a turn's windows (question + early + reasoning) helps.** Answers recur across windows
and noise does not:

| Wrong sections per question | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|
| questions with an answer file | 45% | 59% | 66% | 73% | 84% |
| answer files found | 23% | 34% | 43% | 53% | 66% |

The returns fall off past about 30 wrong sections a question. Past that, ten more wrong sections
buy under 3 points of answer files.

**Normalization moves this by a few points at most.** At 30 wrong sections:
- raw ÷ √length: 66% / 43%;
- ÷ a fixed per-extension noise scale (cross-validated by question): 71% / 46%;
- today's per-probe `kind_z`: 71% / 46%;
- per-probe z or rank: 71–73% / 37–39%.

Every option tops out near 73% of questions. Depending on the window, 12–38% of answers score
exactly 0, and no normalization lifts a zero.

The per-extension scale helps because `.yaml` and `.md` sections fire on reasoning text at 15%
and 6.4%, against 3.5% for `.rs`.

Direct questions (which name an identifier) find their answer first on 28% of questions;
transitive ones on 77%.

## 3. Dropping common probe tokens hurts

`provenance_gates battery-common` measures each probe token's commonness against a seeded 100 of:
- calibration questions, or
- code-reading sections.

A token's commonness is its mean best signature agreement across the 100. Agreement never
reached 0.75, so the hit count was 0 for every token and the ranking ran on that mean. Each
probe keeps its N rarest tokens, and the whole kind is scanned again.

| Rarest tokens kept | Questions bg: questions / files at 30 wrong | Sections bg: questions / files at 30 wrong |
|---|---|---|
| all | 66% / 43% | 66% / 43% |
| 128 | 66% / 41% | 66% / 41% |
| 64 | 64% / 39% | 61% / 38% |
| 32 | 48% / 31% | 48% / 29% |
| 16 | 41% / 24% | 38% / 20% |
| 8 | 25% / 13% | 29% / 15% |
| 4 | 20% / 9% | 21% / 9% |

No count beats keeping every token, and the losses grow with each step. On reasoning windows,
keeping the 64 rarest of 256 tokens cuts questions found from 57% to 21%.

Questions whose every answer scores 0 rise from 4 to 45. By this measure the "rarest" tokens
match nothing at all.

The common tokens carry the evidence. A 1-bit Q signature does not hold word identity in a form
agreement can count like an IDF.

## 4. Hit maps

`provenance_gates hit-map` takes one battery window against one file's best-matching section. It
writes the agreement of every (probe token, section token) pair, and for each probe token its
best match:
- where the match is;
- the agreement per head;
- the XOR bits.

Signatures are 6 heads × 256 bits (1,536 bits): three fold groups of two heads.

Three cases, all on the question window (49 tokens):

| | Probe | Section | Raw score | Fit (Σ best agreement) |
|---|---|---|---|---|
| A | t05 | `expert_lre/cache/policy.rs`, its answer | 48.0 | 33.1 |
| B | t11 | `scheduler/decode/failure.rs`, not an answer | 31.7 | 32.8 |
| C | t11 | `nan_capture.rs`, its answer | 13.0 | 32.8 |

B beats every answer file of t11.

![A — t05 against its answer](provenance_hit_maps_2026-12-01/hit_A.png)
![B — t11 against an unrelated file](provenance_hit_maps_2026-12-01/hit_B.png)
![C — t11 against its answer](provenance_hit_maps_2026-12-01/hit_C.png)

**How to read the images:**
- **Top:** probe tokens (rows, 6 px each) × section tokens (columns, the maximum of each 4).
  Brighter means more agreement. Red marks each probe token's best match, the token its vote
  goes to.
- **Bottom left:** that best match's agreement in each of the 6 heads.
- **Bottom right:** its XOR, one pixel a bit, 256 a head. Dark means agree. Red, blue and yellow
  are the differing bits of heads 0–1, 2–3 and 4–5.

**What the images show:**
1. **Heads 0–1 are at chance in every best match.** They differ on 47% of their bits in all
   three cases, and no bit of theirs is constant. Heads 2–5 decide the match: heads 2–3 differ on
   28% of their bits, heads 4–5 on 22–25%.
2. **About a fifth of the top group's bits never differ.** Of 512 bits per group, 43–61 in
   heads 2–3 and 108–121 in heads 4–5 differ on at most 10% of tokens. They show as unbroken
   dark columns in the XOR panel: a constant offset added to every agreement.
3. **The top panel is stripes, not spots.**
   - Rows are probe tokens that agree with everything, or with nothing; the last few rows, chat
     framing, agree with nothing.
   - Columns are section positions that agree with every probe token.

### 4.1 What the image processing found

Each matrix was split into a row effect, a column effect and the remaining interaction. The
interaction is the residual after double-centring:

![A — residual after double-centring](provenance_hit_maps_2026-12-01/resid_A.png)
![B — residual after double-centring](provenance_hit_maps_2026-12-01/resid_B.png)

| Measure | A (answer) | B (unrelated) | C (answer) |
|---|---|---|---|
| share of variance: probe rows / section columns / interaction | 27 / 25 / 49% | 26 / 26 / 49% | 25 / 26 / 49% |
| first singular component's share of energy | 43% | 38% | 38% |
| residual best match, median σ above its row | 4.2 | 3.8 | 3.9 |
| probe tokens whose best match moves once rows and columns are removed | 23 / 49 | 32 / 49 | 28 / 49 |
| consecutive probe tokens matching section tokens 1–3 apart (chance ≈ 0.04) | 5 / 48 | 3 / 48 | 0 / 48 |
| densest 4 × 16 box of residual against column-shuffled matrices | +11.7σ | +8.0σ | +11.5σ |
| top-3 hits of the 49 tokens in one 32-token stretch, against random | +2.6σ | +3.5σ | −0.8σ |
| mean gradient, along section / along probe (independent pixels: 1.13) | 0.90 / 0.92 | 0.95 / 0.99 | 0.95 / 1.00 |
| Laplacian blobs above 4σ, per 10k pixels | 3.6 | 4.7 | 5.7 |
| column-loudness autocorrelation | lag 1 0.53; lags 2–4 0.39–0.20; ~20: 0.20 | same; ~21: 0.30 | same; ~19: 0.26 |

**No filter tells a real hit from a spurious one.** Every structure is as strong in B as in A
and C:
- the loudness split;
- the rank-1 component;
- local blobs;
- smoothness;
- the line rhythm.

The real hits form no region, no cluster of hits and no diagonal (C has none at all). What makes
A an answer is a diffuse sum of single-token agreements across the section, with no shape a
kernel can find. This agrees with the 2026-11-16 scoring lab, where requiring runs of
neighbouring matches lowered MRR (0.537 → 0.32).

![A — residual box-blurred along the section, 16 tokens](provenance_hit_maps_2026-12-01/blur_A.png)

### 4.2 What the streaks are

The horizontal streaks are one probe token agreeing with a run of neighbouring section tokens.
The residual's correlation along the section decays over 2–4 tokens, and consecutive probe
tokens are correlated the same way.

**This reading is inferred, not yet checked against decoded text.** Q changes slowly across the
tokens of one word or phrase. An identifier split into several BPE tokens is asked about in much
the same way at each of them, so they sign alike, and a probe token that agrees with one agrees
with all.

The bump near 20 tokens is likely the line rhythm of code: each line's newline and indentation
tokens resemble the last line's.

There is no diagonal, so the signatures show no positional drift between probe and section.

Two consequences for the score:
- **Which token inside a streak wins a vote is close to arbitrary**: its neighbours are nearly
  tied.
- **A section's loudness depends partly on how its words tokenize**: more pieces per word give
  more near-duplicate targets.

**What this suggests for the score**, each testable offline against the substrate's stored
signatures:
- remove row and column effects before a token votes (double-centring moves the vote for 47–65%
  of probe tokens);
- leave out heads 0–1;
- mask the bits that never differ.

## 5. Phase-locked matches

The scan matches every probe token against every section token. Each probe token votes for its
best token per case (top-k cases, `z × margin`), and the votes are summed. Order plays no part:
shuffle either sequence and the score is the same. A **phase-locked** match is the other kind:
consecutive question tokens agreeing with consecutive section tokens, a diagonal in the map.

### 5.1 The map by fold group

X is the section's tokens and Y the question's. Each pixel is one pair, coloured by fold group:
- red: heads 0–1;
- green: heads 2–3;
- blue: heads 4–5.

Each channel's brightness is its group's agreement (matching bits summed over its heads) above
the group's median, saturating at its top 0.1%.

![A — t05's question against policy.rs, by fold group](provenance_hit_maps_2026-12-01/rgb_A.png)
![A — code tokens 200–500, 4×](provenance_hit_maps_2026-12-01/rgb_A_zoom.png)

- **Group 0 is speckle everywhere.** Median agreement 0.500, best 0.60: chance.
- **Groups 1 and 2 carry the structure.**

In the zoom, one clean cyan diagonal crosses question tokens ~10–19 and code tokens ~348–357,
groups 1 and 2 agreeing together: a phase lock.

Diagonal runs beat the same matrix read along the anti-diagonal, which has the same smoothness
and no order. Mean strength per token on groups 1+2, best 6-token run:

| Case | diagonal: best (top-5 mean) | anti-diagonal: best (top-5) | same code token down the question |
|---|---|---|---|
| A: t05, its answer | 2.17 (1.98) | 1.46 (1.38) | 1.59 |
| B: t11, an unrelated file | 2.42 (2.17) | 1.44 (1.39) | 1.77 |
| C: t11, its answer | 1.56 (1.43) | 1.27 (1.23) | 1.46 |

Ordered runs are real. The unrelated file B has one too, so a single best run is not enough.

### 5.2 An anti-noise filter that keeps only phase locks

The filter assumes phase locks are the signal. Each group's map (normalized as above) is
filtered with a 7-token diagonal kernel minus the same kernel along the anti-diagonal, floored
at 0:

`F(i, j) = max(0, mean_k z(i+k, j+k) − mean_k z(i+k, j−k))`, k = −3..3

Horizontal and vertical stripes, and plain smoothness, cancel; only ordered runs survive. On
noise it leaves a fine criss-cross texture (the noise less its own mirror); a real lock is a
long unbroken stroke.

Ten cases, all on the question window:
- **five true hits:** the battery sample's strongest answer scores;
- **five false hits:** non-answer sections that outscore every answer file of their question.

Each row is cropped to the 240 code tokens around the case's strongest diagonal: raw on the
left, filtered on the right.

True hits (t05 `policy.rs`, d37 `workflow.rs`, t02 `replay.rs`, d09 `metadata.rs`, d43
`edit.rs`):

![Five true hits, raw and filtered](provenance_hit_maps_2026-12-01/montage_hit.png)

False hits (t11 `failure.rs`, t10 `recurrent_gates.rs`, d33 `projection_turns.rs`, d14
`tests_kv_path.rs`, t03 `candle-kernels/src/lib.rs`):

![Five false hits, raw and filtered](provenance_hit_maps_2026-12-01/montage_miss.png)

The hits show long cyan strokes: groups 1 and 2 locked over several tokens. The misses are
mostly criss-cross texture.

Measured on the filtered groups 1+2, against a threshold shared by all ten:

| | t05 | d37 | t02 | d09 | d43 | t11 | t10 | d33 | d14 | t03 |
|---|---|---|---|---|---|---|---|---|---|---|
| | hit | hit | hit | hit | hit | miss | miss | miss | miss | miss |
| strongest filtered pixel | 1.36 | 1.52 | 1.11 | 1.61 | 1.41 | 1.27 | 1.09 | 1.13 | 1.15 | 0.99 |
| longest diagonal run above p99 | 8 | 11 | 9 | 10 | 11 | 8 | 6 | 9 | 5 | 6 |
| runs reaching 8 tokens, above p99 | 3 | 3 | 1 | 4 | 1 | 1 | 0 | 2 | 0 | 0 |

- **Every true hit has a run of at least 8 locked tokens; three of the five misses never reach
  8.** The raw score could not separate these ten: every miss here outscores its question's real
  answer.
- **The strongest filtered pixel orders hits above misses but one** (t02's 1.11 against t11's
  1.27).
- **t11 and d33 are the confounders.** Each holds a locked run as long as a hit's.

The likely reason is a stretch of wording a section shares with the question without sharing its
subject, such as a doc comment phrased like it. Telling the two apart needs the decoded words
under each run.

**Limits.**
- n = 5 + 5, and the misses were chosen as the worst false hits, so this is the hard end of the
  noise.
- The threshold, the kernel length and the 8-token run were read off these ten maps, not fitted
  and held out.
- Whether the runs are topical or merely shared phrasing is not yet known.

### 5.3 In a hit, the strongest point is a locked run

Each row of the montages is cropped around its case's strongest filtered point. That point
lands at the centre of the crop.

In the hit montage, the bright strokes sit at the centre: the strongest point is part of a long
locked run. In the miss montage they sit off-centre: the strongest point is a short isolated
blob, and the runs are elsewhere.

Measured, with runs above the shared p99 threshold:

| | t05 | d37 | t02 | d09 | d43 | t11 | t10 | d33 | d14 | t03 |
|---|---|---|---|---|---|---|---|---|---|---|
| | hit | hit | hit | hit | hit | miss | miss | miss | miss | miss |
| length of the run the strongest point sits on | **8** | **11** | 3 | **10** | **11** | **8** | 5 | 2 | 3 | 1 |
| question token of the strongest point | 17 | 17 | 5 | 20 | 15 | 15 | 31 | 0 | 20 | 46 |

- **The peak sits on a run of 8–11 tokens in 4 of 5 hits.** t05's and d37's runs are as long as
  each case's longest.
- **In 4 of 5 misses the peak is a spike on a run of 1–5.** t11 is again the exception.
- **The hits lock on question tokens ~8–22**, the middle of the question where its content
  words are. Two misses peak at token 0 and token 46, the first and last of the question window,
  which hold chat framing rather than the question's words.

**In a real hit the strongest evidence comes with order; in a false hit it is a lone spike.**
The scan's bag-of-tokens vote rewards a lone spike as fully as an ordered run.

**What it suggests.** A phase-locked lane beside the bag-of-tokens vote, computed on the scan's
candidates (the cut subset), where per-pair work is affordable, as a second-phase discriminator.
Its candidates, in the order this section and §5.2 found them:
- the length of the locked run through a section's strongest filtered point;
- its longest ordered run;
- its count of runs past a length.

In each case only locks on the question's content tokens count, the framing at either end left
out.

All three were read off these ten maps. The next test is all 56 questions: every answer section
against the cut's wrong sections. That tells whether they lift answers over noise beyond these
ten.

### 5.4 The same on the reasoning

The same maps, filter and measures, with the probe now the reasoning.

**Battery.** Each battery question's reasoning window: up to 256 tokens the model decoded after
the question, 100–255 here. Cases are chosen as before, on reasoning scores:
- **true hits:** the five questions with the strongest answer sections;
- **false hits:** five non-answer sections, on distinct files, that outscore every answer of
  their question.

The reasoning's false hits are dominated by loud prose and YAML (`git_log.yaml`,
`tool-system.md`, `http_request.yaml`), the extension loudness of §2.

**Calibration.** A calibration turn's own reasoning (its kept thinking span, 28–66 tokens),
against:
- **true hits:** its own section's content;
- **false hits:** the wrong file that scored highest on that section's questions in the
  calibration sample.

`hit-map` reads only a section's content stream, never its calibration windows, so a
calibration's reasoning does not meet itself. A case is named `cal<section scan id>:<file>`.

The filter sees edges badly. Within 3 tokens of either end of the window it averages fewer
points, so it is noisier. With them left in, several peaks landed on the window's first or last
token. The measures below leave those rows out, each against a p99 threshold shared within its
source.

| Battery reasoning | t09 | d05 | d37 | t10 | t13 | t06 | d26 | d25 | d07 | d28 |
|---|---|---|---|---|---|---|---|---|---|---|
| | hit | hit | hit | hit | hit | miss | miss | miss | miss | miss |
| file | `device_info.rs` | `retire_replies.rs` | `error_surface.rs` | `transfers.rs` | `chat.rs` | `git_log.yaml` | `tool-system.md` | `incremental.rs` | `http_request.yaml` | `backprop.rs` |
| reasoning tokens | 255 | 150 | 100 | 255 | 249 | 155 | 178 | 112 | 255 | 159 |
| strongest filtered point | 1.17 | 1.00 | 1.36 | 1.07 | 1.58 | 1.07 | 1.14 | 1.32 | 1.18 | 0.70 |
| run through it | **9** | **9** | **11** | **12** | **11** | 7 | 7 | 9 | 8 | 4 |
| longest run | 11 | 9 | 12 | 12 | 11 | 15 | 11 | 9 | 11 | 6 |
| runs of 8+, per 100 tokens | 8.2 | 2.0 | 11.0 | 0.4 | 1.6 | 7.7 | 6.2 | 8.9 | 3.9 | 0.0 |

| Calibration reasoning | `guard.rs` | `tests_cuda_match.rs` | `render_stockpile.rs` | `causal_mask_cache.rs` | `startup.rs` | `switch.rs` | `causal_mask_cache.rs` | `transfer_inventory.rs` | `indexing.cu` | `stream_turn.rs` |
|---|---|---|---|---|---|---|---|---|---|---|
| | hit | hit | hit | hit | hit | miss | miss | miss | miss | miss |
| reasoning tokens | 41 | 42 | 28 | 33 | 66 | 41 | 42 | 28 | 33 | 66 |
| strongest filtered point | 0.84 | 1.05 | 1.49 | 1.29 | 0.98 | 0.91 | 0.89 | 0.81 | 0.79 | 0.90 |
| run through it | 3 | 6 | **9** | **9** | 3 | 2 | 2 | 2 | 2 | 3 |
| longest run | 3 | 9 | 9 | 10 | 7 | 5 | 8 | 6 | 4 | 5 |
| runs of 8+, per 100 tokens | 0.0 | 2.4 | 14.3 | 24.2 | 0.0 | 0.0 | 2.4 | 0.0 | 0.0 | 0.0 |

Each miss column is the same calibration reasoning as the hit column five to its left, against
the wrong file.

**The run through the strongest point carries over to the reasoning. Counting runs does not.**

- **Calibration reasoning keeps the question's pattern, more cleanly.**
  - The strongest point is higher in every hit than in its own miss but one (`guard.rs` 0.84
    against `switch.rs` 0.91): 1.13 mean against 0.86.
  - The run through it is 3–9 in the hits and 2–3 in every miss.
  - Locked runs of 8 or more appear in three hits and one miss.
- **Battery reasoning separates only on the run through the strongest point:** 9–12 in every hit
  against 4–9 in the misses (d25 9, d07 8 overlap).
  - The longest run and the count of runs do not separate at all. The loud prose and YAML
    misses hold as many locked runs as the hits, and the longest of all (15, `git_log.yaml`).
  - A long reasoning window, in the model's own prose, gives prose files many chances to share
    an ordered phrase with it.

Run counts therefore need the same per-extension treatment as the score (§2).

Battery reasoning, true hits then false hits (raw left, filtered right; question tokens down):

![Battery reasoning, true hits](provenance_hit_maps_2026-12-01/montage_battery_reasoning_hit.png)
![Battery reasoning, false hits](provenance_hit_maps_2026-12-01/montage_battery_reasoning_miss.png)

Calibration reasoning, true hits then false hits:

![Calibration reasoning, true hits](provenance_hit_maps_2026-12-01/montage_calibration_reasoning_hit.png)
![Calibration reasoning, false hits](provenance_hit_maps_2026-12-01/montage_calibration_reasoning_miss.png)

These montages were cropped before the edge rows were left out. t09's and t10's crops are
centred on a peak at their window's last token, and their locked strokes lie off-centre.

**What it adds to the phase-locked lane.**
- Its measure is the run through a section's strongest filtered point, taken away from the
  window's edges.
- It holds on the question, the calibration reasoning and the battery reasoning.
- Counts of runs are kept out of it unless they are read against the section's extension.

The question, the calibration reasoning and the battery reasoning are the three windows the
56-question test runs on.

## 6. What 1–2 December established, and where it leads

The learnings across this document, `provenance_rerank_2026-12-01.md` and
`provenance_attention_2026-12-02.md`, in order. The design they lead to is
`docs/provenance_signature_v2.md`.

**Measuring.**
1. **Only held-out questions measure retrieval.** A calibration question's own window sits in
   the gallery, so it finds itself (§1). The battery's questions, with their probes cached, are
   the test set (§2).
2. **The score must be normalised per probe length** (raw ÷ √signatures). Dropping "common"
   probe tokens hurts at every count (§3).

**What a hit looks like (the signatures, Q·Q).**
3. **The scan is a bag of tokens.** It scores every pair and ignores order. A true hit's strongest
   evidence is an ordered run, a phase lock along a diagonal; a false hit's is a lone spike
   (§4, §5).
4. **The match lives in fold groups 1 and 2.** Group 0, the XOR of the lower layers, agrees at
   chance (§5.1).
5. **Two phases.**
   - Phase 1, the scan, holds an answer in its top 300 for 84% of questions and its top 1,000
     for 93%.
   - Phase 2, the scan rank, the question window's lock peak and its long runs fused by
     reciprocal rank, lifts end-to-end top 1/5/10 from 9/39/54% to 29/54/59%.
   - The reasoning window's locks are noise: prose locks with prose (rerank §3, §5.4 here).
6. **Momentum within a turn finds nothing new but filters noise.** At λ ≈ 0.5 it places about
   20% fewer wrong files and halves the swaps per reprojection (rerank §6).

**Attention over the content's own keys (Q·K).**
7. **A section stream holds 13 KV layers, the draft head last.** Group 1 is the `sign(Q)` of KV
   layer 10 (L43), group 2 of KV layer 11 (L47). At exactly those pairings a section's own
   queries put its own keys first; everywhere else they are at chance (attention §2).
8. **Hard attention reads it, soft attention dilutes it.**
   - Per-key mass (free of file length), a sharp temperature or the hardest key, and the best
     1–3 query tokens all work.
   - Raw mass leans on length; the mean over every query token is at chance (attention §3, §3.1).
9. **Attention separates a question's file from the scan's confusions.**
   - Calibration questions among the scan's own top 99: top 10 for 44–50% against the
     signatures' 38–39%.
   - Fused with them, top 5 rises from 29–32% to 39–44% (attention §3.2).
10. **The battery is answered in the middle of the stack.**
    - With the raw Q, layer by layer: L7 alone beats phase 1 (top 5 48% against 38%).
    - L15 and L27 fused lift phase 1 + locks from 29/50/61% to 34–36/54–59/66%.
    - L43/L47, the layers a signature keeps, are among the weakest (attention §5.1).
11. **L15 is the better first group than the fold** at every cut. Averaged equally with L43/L47
    it is diluted, so the groups must be weighted (attention §5.3).
12. **Two bits a dim recover the raw Q.**
    - A sign and a "large" bit (|q_d| ≥ τ·mean|q|), any τ from 1 to 2, matches F16 at L15.
    - One magnitude a vector adds nothing; a third bit adds within noise (attention §5.4, §5.5).
13. **Signs alone keep L15's fused top 5 and top 10, not its top 1.** The magnitudes carry the
    first place (attention §5.2).
14. **The cost of reading keys is the disk, not the attention.** A 300-file pool is 3.4 M keys a
    question; reading them is most of the time. A chunk prefilter (centroid, or a `sign(K)`
    popcount) reads 0.06–0.24% of them exactly with no loss (attention §4).
15. **Reverse attention (content queries against question keys) at L43/L47 is weak alone, and
    deepens phase 1's recall to 98% at 1,000 when fused.** At L15 it waits on version-2 signatures
    (attention §5.6).

**The design that follows** (`docs/provenance_signature_v2.md`).
- 256 bytes a token, spread evenly over L15, L43 and L47, with nothing folded:
  - a 16-byte header: a token scale, six head scales and the token id;
  - 128 shared level bits a layer (64 singles, 32 pairs, 32 fours), with dims stored in a
    per-model importance order (384 bits);
  - every head's signs (1,536 bits).
  - Every part is a multiple of 16 bytes, so the page needs no padding.
- The scan stays one int8 GEMM. The values are {−2, −1, 1, 2} instead of ±1, with an
  accumulator per layer and the scales applied in the epilogue.
- The question's side runs at full int8 resolution.
- Every signature keeps the token it was taken at, distilled records included. Today a
  calibration drops its tokens, so the text behind a match on it cannot be read. A calibration
  keeps its tokens only, not its K/V.

## 7. Version 2: real attention over the depth-2 knowledge base, 2026-12-02

The first measurement on version-2 data. BlackWorld's substrate was wiped for the version-2
switch and re-ingested at `max_depth: 2`: each repository's root files and the files one folder
below them, **390 files in 785 sections, 2.82 M tokens**.

**The questions** (`zend/examples/dependency_battery/battery_depth2.yaml`, e01–e16). Sixteen
held-out questions, each answered by one file that ingest sealed: fifteen documents under
`candle/docs/` and `candle/host/machines.yaml`. None uses its answer file's title words, so a
hit cannot be word overlap. Every expected item was read from the file.

**The captures** (`provenance_gates capture-q`). Each question was put to the live daemon's
`probe-q` route on BlackWorld: prefilled as a chat's opening, the reasoning decoded after it.
Each capture holds every token's raw R16 Q and K at all 12 capture layers, and the turn's
version-2 signature records with their scales. The questions run 30–49 tokens.

**The read** (`provenance_gates attend`). Each question's tokens attend to every key of every
section of all 390 files, at the three signed layers (L15, L43, L47, KV layers 3, 10 and 11),
the keys read from the log and decoded on the host. The softmax for each query token and
layer-head runs over the whole knowledge base, 2.8 M keys. Each question attends twice:
- with its **raw Q**;
- with its **signature Q**: its own 256-byte records rebuilt as Q, each place's sign doubled by
  its level bit and times its head's scale (`G · r`), at the kernel-order dim the place names.
  Nothing of the raw Q is used.

A file is read three ways: the attention **mass** it draws, its mass **per key** (its
log-sum-exp less `ln T`, free of its length), and its **hardest key**. Each is read at five
temperatures (×1–×16 on `1/√d`), over five layer sets, with each query token's value
aggregated by mean, top 3 or top 1, raw or standardised per token across the files. That is
330 readings a query. The whole pass, 16 questions × 2 queries over 2.8 M keys, took 28 s on
BlackWorld's CPU, most of it reading the keys.

### 7.1 The answer is found

The best readings over the 16 questions, among all 390 files:

| Query | Best reading | Top 1 | Top 5 | Top 10 | MRR |
|---|---|---|---|---|---|
| Raw Q | per key, ×16, all three layers, z-mean | **14** | **16** | 16 | 0.917 |
| Raw Q | per key, ×16, all three layers, mean | 14 | 16 | 16 | 0.911 |
| Raw Q | mass, ×16, all three layers, mean | 12 | 16 | 16 | 0.875 |
| Signature Q | per key, ×8, all three layers, mean | **13** | 15 | 16 | 0.881 |
| Signature Q | per key, ×8, L43 + L47, mean | 12 | 15 | 16 | 0.841 |

The misses, under each query's best reading:

| Question | Raw Q | Signature Q | The file above it |
|---|---|---|---|
| e06 — where the speech models stand on the card | 3 | 2 | `npcd_discord_voice.md`, the same models' own design |
| e11 — how a prompt group's budget is divided | 1 | 2 | `continuous_fair_waves.md` |
| e13 — a one-word edit from claude.ai | 3 | 10 | `yenbot_preview.md` / `zen_tool_reach.md` |

### 7.2 What it establishes

1. **Attention over the content's keys finds a file among a whole knowledge base**: the raw Q
   puts the answer first on 14 of 16 questions and in the top 5 on every one, with no phase 1
   in front of it.
2. **The 256-byte signature keeps nearly all of it.** Rebuilt as Q from its signs, levels and
   scales alone, it puts the answer first on 13 of 16 and in the top 5 on 15. The signature is
   enough to be the query side of phase 2.
3. **Per key, at a sharp temperature, is the reading.** Mass leans on a file's length: under
   the reading that won on e01 alone (mass ×2, top 3) the answer is first on 6 of 16, and one
   broad document, `zenj.md`, stands above it on five. Per key at ×1 puts no answer first: a
   soft softmax spreads over every key. Per key at ×8–×16 is the hard attention item 8 of §6 named,
   now over every file rather than a phase-1 pool.
4. **The three layers together beat any one.** Under the best raw reading, L15 alone puts 9
   answers first, L43 8, L47 9; all three 14. The mean over every query token wins here, where
   the battery's code questions wanted the top few (attention §3): these questions are prose
   about prose, and every token of them is about the answer.
5. **The misses are near ones.** Each wrong file above an answer is its closest neighbour in the
   repository, not noise.

**Caveat.** The sixteen questions were chosen to have one clear answer file, and the readings
are chosen and scored on the same questions. A wider set will read lower. These questions are
documents asked in prose; the battery's code questions, which this depth does not hold, are
the harder test.

### 7.3 Reverse attention: the content's signatures against the question's keys

The same sixteen captures, run the other way (`docs/provenance_selection_v2.md` §6,
`provenance_gates reverse`). Every section's stored version-2 records, rebuilt as Q as in §7,
are the queries: all 2.82 M content tokens. Each question's raw K at the three signed layers,
617 keys over the sixteen questions, are the keys. A section's density at question key `j` is
§6.3's `D(j) = (lse_t(T·x) − ln |T_s|) / T`, or its limit, the hardest content token. A section
makes its keys' densities one (the best 3, as §6.4 has it, their mean, or the best), a file takes
its best section, and each layer-head is read standardised across the 390 files or raw. That is
180 readings. Content sections only: the calibration windows, §6.3's other cases, are not read.

| Reading | Top 1 | Top 5 | Top 10 | MRR |
|---|---|---|---|---|
| lse ×2, mean over keys, L43 + L47 | **8** | 12 | 13 | 0.627 |
| lse ×2, mean over keys, standardised, all three layers | 7 | **13** | 14 | 0.603 |
| lse ×4, mean over keys, standardised, all three layers | 7 | 12 | **15** | 0.588 |
| lse ×8, mean over keys, L47 | 4 | 14 | 15 | 0.449 |
| **§6.4 as written:** lse ×8, best 3 keys, standardised, all three layers | 0 | 2 | 5 | 0.09 |
| the hardest token, best 3 keys, standardised, all three layers | 0 | 1 | 5 | 0.06 |

1. **Reverse attention finds the answer, at about half forward attention's rate**: first on 8
   of 16 and in the top 5 on 12–14, against forward's 14 and 16 (§7.1).
2. **The reading §6.3–§6.4 prescribe fails, and its opposite works.** Hard, best-3-key reads
   put the answer first on no question. The same few files win them all: the paper
   (`unbounded_agents.md`), `battle-cities/web/package-lock.json` and
   `tool_selection_provenance_results.md`. A content token is a query here, and a file of tens
   of thousands of them always holds one that meets some question key hard. Per section the
   density is free of length, but its maximum over a file's tokens is not. A soft temperature
   (×2–×4), averaged over every question key, carries it instead. Forward attention wanted the
   opposite (§7.2 item 3), because there the question is the query and the content is the pool.
3. **The layers split.** L43 + L47 carry the best first place; all three layers, the best top 5
   and top 10; L47 alone holds 14 of 16 in the top 5 at ×8.
4. **Cost.** Its arithmetic is forward attention's: every content token against every question
   token, at the same 256 dims. On the host the two take the same time, about 30 s for the
   sixteen questions. What reverse attention spares is the read of the knowledge base's K from
   the log (§6.1), and here the log was warm in the page cache, so that read was cheap. On the
   device it runs as the scan's int8 GEMM against the resident gallery, with the question's 617
   keys as the probe.

§6.3–§6.4 of `docs/provenance_selection_v2.md` are revised by this: the density is soft and
averaged over the question's keys, and the hard, best-3 reading is withdrawn.

### 7.4 Q·Q on signatures alone: the answer among fifteen random sections

The phase-lock maps of §4–§5, redrawn on version-2 signatures with **nothing but the stored
signatures on both sides** (`provenance_gates hit-grid`):
- the question's own 256-byte records and each section's, rebuilt as Q: each place's sign times
  `1 + level`, times its head's scale `G · r`, at the dim the place names;
- a pair's reading at a signed layer is the two rebuilt vectors' dot, both KV heads summed;
- each layer is standardised over its section and filtered for phase locks as §5.2 has it (a
  7-token diagonal less its anti-diagonal, floored at 0).

Each picture is one question against sixteen sections: the best section of its answer file,
**framed in white and magenta**, and fifteen sections of other files drawn at random from the
390. Each tile is the 160 section tokens around that section's strongest lock: section tokens
along X, question tokens down Y, each pixel coloured by layer — **red L15, green L43, blue L47**
— the readings above and the filtered locks below. All sixteen tiles share one colour scale, so
no random section is brightened by being scaled on its own.

| | Question | Answer, framed | Its strongest lock | The strongest random section's |
|---|---|---|---|---|
| e14 | what Flash-Next and Qwen3.6-35B-A3B share in taking pictures | `vision_models.md`, row 2 col 4 | 6.06 | 4.42 (`moe_live_dispatch_design.md`) |
| e05 | what became of the fixed 1,280 MiB block | `held_ground_elimination.md`, row 4 col 2 | 5.37 | 3.95 (`mcp_file_tools.md`) |
| e11 | how a prompt group's budget is divided | `prefill_gangs.md`, row 3 col 3 | 6.69 | 3.57 (`build_agent.md`) |
| e13 | a one-word edit from claude.ai | `mcp_file_tools.md`, row 4 col 3 | 6.44 | 3.15 (`provenance_system_collection.md`) |

Across the four, the answer's lock is 1.4–2.0× the strongest of its fifteen random sections.

![e14 against its answer and fifteen random sections](provenance_hit_maps_2026-12-01/e14_grid.png)
![e05 against its answer and fifteen random sections](provenance_hit_maps_2026-12-01/e05_grid.png)
![e11 against its answer and fifteen random sections](provenance_hit_maps_2026-12-01/e11_grid.png)
![e13 against its answer and fifteen random sections](provenance_hit_maps_2026-12-01/e13_grid.png)

The locked runs decode (each record keeps its token) to the section's wording that mirrors the
question's: e05 locks on "…properties made a fixed block **the wrong shape**", for "why was a
fixed size the wrong shape"; e11 on "**why background ingest is divided differently from**
dialogue", for "why is background file ingestion divided differently from chat"; e14 on the
table header "| Flash-Next | Qwen3.6-35B-A3B |", the two models the question names.

**What is common to all four.** These are read from the pictures; the measurements that test
them are listed after.

1. **The answer's lock is white.** White is all three layers locked on the same diagonal at
   the same place. The texture in the random tiles is single colours, red, green or blue alone,
   or two of them. A stroke in all three layers at once marks the hit.
2. **It runs down and to the right, at 45°.** Consecutive question tokens meet consecutive
   section tokens in order: the question's phrasing lining up with the section's own. Nothing in
   a random tile runs as long unbroken.
3. **In the readings, the lock cuts through a bright patch.** Above each answer's stroke the
   raw map holds a lit block — a stretch of the section that many question tokens agree with —
   and the diagonal runs through it: a broad hot region and an ordered line. Random tiles carry
   vertical and horizontal stripes and no line through them.
4. **The ground is green and blue; red is the hit.** L43 and L47 are bright everywhere, in
   every tile, answer or not: broad stripes and blocks, and the whole of the top rows. L15 is
   mostly dark in the random tiles, a few lone specks; at each answer's lock it lights together
   with the other two, and that is what makes the stroke white. The answer's patch leans warm
   (pink and magenta where red joins blue, e05 and e11) while the random tiles stay cool. So
   **L43/L47 say "the same kind of text", and L15 says "this is the place"**, the reading the
   version-1 attention measurements gave (attention §5.1: L15 the better first group, L43/L47
   among the weakest alone), and the reason the version-2 signature took L15.
5. **The top rows are bright in every tile.** They are the question's first tokens, the chat
   framing, and they agree with everything: §4's row effect, to be masked rather than scored.

**What tests them**, on the sixteen questions, answers against the random and the confounding
sections:
- per layer, the answer's lock against the others', to see whether L15 separates best;
- a lock read by its **weakest layer** (the minimum over L15, L43 and L47 of the filtered value)
  in place of their sum, so that only a stroke all three share counts;
- L15 weighted up in the lock's sum, or a stroke required to hold L15.

**Not every random tile is flat.** In e14, `moe_live_dispatch_design.md` holds a short stroke
of 4.42 against the answer's 6.06: wording the question shares with a section that is not its
subject, §5.2's confounder. The answer's stroke is the longest and the brightest in all four
pictures, not the only one.

### 7.5 The observations as a score

> **Corrected 2026-12-03: the "16 of 16 first" this section reported was a ranking fault, not a
> result.** The sweep ranked an answer behind the files scoring strictly higher, so on a question
> where no file of the pool held a single run at θ, every file scored 0 and the answer tied for
> first. At `min` θ 2, 13 of the 16 questions were such ties: the answer genuinely locks, and is
> first, on **3** (e11, e13, e14). The table below is re-read from the run's CSV
> (`target/provenance-sample/lock_score.csv`), a question counted first only where its answer
> scored above 0; the readings' top 5 and MRR cannot be re-read from it and are withdrawn. The
> numbered findings after the table are superseded by this note where they disagree with it. The
> GPU route reproduces the corrected figures exactly, its every score checked against the host
> (`docs/provenance_selection_v2.md` §9.7).

§7.4's observations, made into one score (`sig_v2::lock_score`, the CPU reference the fused
kernel is held to) and run over the whole knowledge base (`provenance_gates lock-score`):
- all 16 questions, 617 question tokens;
- every section of all 390 files, 785 sections and 2.82 M tokens;
- signatures with their magnitudes on both sides, nothing else.

Per section and question, in order:
1. **Each question row standardised over the pool.** Each layer's readings `x_l(t, i)` become
   `(x − μ_{i,l}) / σ_{i,l}`, with the row's mean and spread over every section token. A framing
   token that agrees with everything (observation 5) reads near 0.
2. **Each layer filtered for phase locks** (§5.2).
3. **The layers combined**: the weakest layer (`min`, observation 1), L15 required with the late
   layers as support (`l15+`: `min(f₀, ½(f₁ + f₂))`, observation 4), or their sum.
4. **The best ordered run** (observation 2): consecutive pairs along one diagonal, each at least
   θ, scored by their sum.
5. **Lifted by its patch** (observation 3): `E = sum · (1 + λ · max(0, patch))`. The patch is the
   mean, over the section tokens the run crosses, of each token's column mean of `z`.

A file takes its best section's `E`. That is 45 readings (3 combines × θ ∈ {0.5, 1, 1.5, 2, 3}
× λ ∈ {0, 0.5, 1}). The two passes took 8 s and 18 s on BlackWorld's CPU.

| Reading | Top 1, as reported | Top 1, corrected |
|---|---|---|
| `min`, θ 2, any λ | 16 | **3** (e11, e13, e14) |
| `min`, θ 3, any λ | 16 | 0 |
| `l15+`, θ 3, any λ | 16 | 0 |
| `l15+`, θ 2, any λ | 15 | 2 |
| `min`, θ 1.5, λ 1 | 15 | 5 |
| `min`, θ 1, λ 0 | 8 | 7 |
| `sum`, θ 1, λ 0.5 or 1 | 11 | **10** |
| `min`, θ 0.5, λ 1 | 10 | **10** |
| forward attention, raw Q (§7.1) | 14 | 14 |
| forward attention, signature Q (§7.1) | 13 | 13 |

The findings as first written, superseded where the note above disagrees:

1. **The answer file is first on every question.** Nine of the 45 readings put all 16 answers
   first among 390 files. They are the `min` combine at θ 2 and 3, and `l15+` at θ 3, each at
   every λ. Forward attention over every stored key, with the full raw Q, managed 14.
2. **The combine is the decision; the sum fails.** Summing the layers lets a stroke one or two
   layers carry stand up: its best is 11 of 16, with misses at rank 38 and beyond. The weakest
   layer, observation 1 made a rule, takes all 16. A stroke only counts where all three layers
   share it.
3. **The threshold is the second decision.** Below θ 1.5 the run walks through noise and every
   combine falls apart: `min` at θ 1 is 8 of 16. From θ 2 the run is the stroke alone. The
   perfect readings are a region, not one point: `min` at θ 2 and 3 and every λ.
4. **The patch decides nothing here.** Within each perfect reading, λ 0, 0.5 and 1 give the
   same ranks. It lifts `min` at θ 1.5 from 14 to 15 and no more. It is kept for the calibration,
   where the margin it adds may matter, and is otherwise a candidate to drop.
5. **Two questions sit at the edge.** e04 (`elastic_warm_tier.md`) ranks 4 at θ 1.5 under both
   `min` and `l15+`. e14 (`vision_models.md`) ranks 3 at θ 1.5 and 2 under `l15+` at θ 2. Both
   are first from θ 2 under `min`.

**Caveat**, as §7.2's: sixteen prose questions with one clear answer each, readings chosen and
scored on the same questions. The perfect region spans two θ and every λ, so it is not one lucky
setting. The margin between the answer's `E` and the next file's, which the 0–1000 calibration
needs, is the next measurement, and the battery's code questions are the harder test.

### 7.6 Q·Q with the lock filter against Q·K attention

> **Corrected 2026-12-03** (§7.5's note): the phase-locked row below was a ranking fault. Its
> best genuine reading puts the answer first on about 10 of 16 (`min` θ 0.5 λ 1, or `sum` θ 1),
> below forward attention's 14; at the kernel's θ 2 it is first on 3. The comparison that
> follows, and its "why", argued from the faulty figure.

On the same sixteen questions and the same 390 files, as first written:

| Selector | Question side | Content side | Top 1 | Top 5 | MRR |
|---|---|---|---|---|---|
| Forward attention, Q·K (§7.1) | raw Q | every stored K | 14 | 16 | 0.917 |
| Forward attention, Q·K (§7.1) | signature Q | every stored K | 13 | 15 | 0.881 |
| Reverse attention (§7.3) | raw K | signature Q | 8 | 12 | 0.627 |
| Q·Q, layers summed (§7.5) | signature | signature | 11 | 12 | 0.720 |
| **Q·Q, phase-locked, weakest layer (§7.5)** | **signature** | **signature** | **16** | **16** | **1.000** |

Each selector's best reading is the one shown: attention over 330 readings, reverse over 180,
the lock score over 45. The comparison is like for like. Under raw-Q attention, both misses
lose to the answer's nearest neighbour:
- e06, where the speech models stand on the card, loses to `npcd_discord_voice.md`, those
  models' own design;
- e13, a one-word edit from claude.ai, loses to `yenbot_preview.md`.

The lock score puts both first.

**Why.** Attention scores each question token alone: its best key, at a sharp temperature,
averaged over the question's tokens. Order plays no part, so a neighbour that shares the
vocabulary scattered through its text reads nearly as high as the answer. The lock score asks
for three things at once:
- order: consecutive question tokens on consecutive section tokens;
- all three layers, L15's place included, through the weakest-layer combine;
- each pair at least θ standard deviations over its question token's own mean across the pool.

A neighbour shares the words; the answer holds the sentence.

**What the sections hold.** The questions are not in the knowledge base. Every section is the
text of an ingested file, signed when the file was ingested. Each question's signatures come
from the probe capture, outside it. A question turn stored anywhere would sit under a path that
is not its answer file's, so it could only compete with the answer, never lift it.

**Against the published figure.** The v2 paper's file retrieval (`docs/unbounded_agents_v2.md`
§9.12) put an answer file first of 7,943 on 49% of the battery's 121 ranked questions, and in
the top five on 69%. It read version-1 signatures by sign agreement alone. The questions were
written the same way: natural-language, each with a known answer file. The setting differs in
two ways:
- the pool is 20× larger;
- the questions are about code (direct, transitive, architectural), not design documents.

The paper's misses lost to the same few files on every question (`tests_grid.rs`,
`file_grep.yaml`, `tasks.rs`, `AGENTS.md`). Those are the files that agree with everything, and
the lock score's per-row standardisation and order requirement are built to remove them. The
like-for-like figure is the lock score on that battery, at the ingest depth that holds its
answer files. That is the next measurement, after the ingest.

### 7.7 Two phases: the lock shortlists, reverse attention cuts (2026-12-03)

§7.5's corrected figures make the lock a recall filter, not a selector: at its best readings the
answer is in the top 20–50 files on nearly every question, first on about half. So the lock
shortlists and reverse attention (§7.3) works within the shortlist
(`provenance_gates lock-reverse`):

1. **Phase 1, the lock** at `sum` θ 1 λ 0, every file its best section's evidence, keeps each
   question's **50** best files.
2. **Phase 2, reverse attention** over those 50 files' sections alone: their signatures, rebuilt as
   Q, attend to the question's raw K, under every reverse reading of §7.3 — temperature, how a
   section's key densities become one, layer set, standardised across the shortlist or raw.

The same 16 questions, captured again on 2026-12-03 (`captured-v2-now`), against the depth-2
knowledge base as it stands: 391 files, 824 sections, 2.99 M tokens. Ranks are honest: an answer
that scores nothing has no rank.

**Phase 1.** The answer is in the top 50 on **14 of 16**; first on 7, top 5 on 11, top 10 on 12.
The two it loses rank 95th (e01) and 60th (e16).

**Phase 2 as a ranker**, within each question's 50 (14 answers there to find):

| Reverse reading | Top 1 | Top 5 | Top 10 | MRR |
|---|---|---|---|---|
| lse ×2, mean over keys, all layers | **8** | 12 | 13 | 0.616 |
| lse ×2, mean over keys, standardised, all layers | 7 | 12 | 12 | 0.579 |
| lse ×4, mean over keys, all layers | 7 | 13 | **14** | 0.563 |
| lse ×4, mean over keys, standardised, all layers | 7 | 13 | 14 | 0.561 |
| lse ×2, mean over keys, L43 + L47 | 6 | 11 | 13 | 0.533 |

**Phase 2 as a cut.** Each shortlisted file's reverse score standardised across its shortlist,
and every file at or above τ kept:

| τ | lse ×4: files kept a question | answers kept | lse ×2: files kept | answers kept |
|---|---|---|---|---|
| −1.0 | 42.6 | 14 | 43.3 | 14 |
| 0.0 | 27.1 | 14 | 25.8 | 14 |
| 0.5 | 15.6 | 14 | 14.9 | 14 |
| **1.0** | **7.0** | **14** | 7.2 | 12 |
| 1.5 | 2.4 | 10 | 2.6 | 11 |
| 2.0 | 0.4 | 4 | 0.9 | 8 |

1. **The two phases take 391 files to about 7 a question and keep every answer the first found.**
   At lse ×4 and τ 1.0 the cut keeps 7.0 files a question and all 14 shortlisted answers: one
   right file in seven, against one in 391. Past τ 1.0 answers go fast — 10 at 1.5, 4 at 2.
2. **Phase 2 ranks only a little better than phase 1, but it cuts well.** First on 8 against the
   lock's 7, top 5 on 12–13 against 11; its value is the cut, not the order inside it.
3. **Soft and averaged, as §7.3 found.** The best readings are lse ×2–×4, every question key's
   density averaged, all three layers; the hard reading (the hardest token, best 3 keys) is not
   among them.
4. **Phase 1 is the loss.** Both misses are answers the lock ranked past 50, so phase 2 never saw
   them; a shortlist of 100 would have held both, at about twice phase 2's cost.

**Cost on the CPU.** Phase 1 is §7.5's sweep, 332 s for the pool; phase 2 attended 625
sections — the union of the 16 shortlists — to the questions' 617 keys in 88 s. On the card,
phase 1 is the lock kernel (`prov_lock_score.cu`, which computes sum θ 1 since §7.8's phase-1
run) and phase 2 the reverse modes of `bdp_v2_heads.cu`.

**Caveat**, as §7.5's: sixteen prose questions with one clear answer each, both phases' settings
chosen on the same questions. At 14,000 files a top 50 is a far tighter cut than at 391, and
phase 1's recall will fall unless the shortlist grows with the pool. Phase 3, forward attention
over what phase 2 keeps, is to bring the survivors within the projection's budget.

### 7.8 Three phases: forward attention orders what the cut keeps into the budget (2026-12-03)

§7.7 again with a shortlist of **100**, and a third phase: the question's raw Q attends to every
stored key of the files reverse attention's cut keeps (lse ×4, mean over keys, all layers, τ 1.0),
under every forward reading of §7.1, those files the pool. The survivors are then taken in
forward order into a budget of files or of tokens, a file costing its sections' tokens, one too
large for what remains passed over.

| Phase | What it leaves |
|---|---|
| 1. lock (`sum` θ 1), top 100 of 391 | the answer on **16 of 16** (ranks 95 and 60 now inside) |
| 2. reverse attention, cut at τ 1.0 | **12.8 files** a question; the answer on **15 of 16** — e16's `host/machines.yaml` (953 tokens) ranks 60th of its 100 and is cut |
| 3. forward attention, per-key ×16, L43 + L47, mean over question tokens | the answer **first on 12**, in the top 2 on 15 of the 15 kept |

Into the budget (the files range is 114,688 tokens; the seed takes at most half, leaving 57,344):

| Budget | Answers placed | Files a question | Tokens a question |
|---|---|---|---|
| 1 file | 12 of 16 | 1.0 | 10,270 |
| 2 files | 15 of 16 | 2.0 | 51,413 |
| 16,384 tokens | 13 of 16 | 2.0 | 14,450 |
| 32,768 tokens | 14 of 16 | 2.9 | 28,096 |
| **57,344 tokens** | **15 of 16** | 4.7 | 51,947 |

Per question, the three that a token budget loses besides e16:

| Question | 16 K | 32 K | 57 K | Why |
|---|---|---|---|---|
| e06 | placed | **not** | placed | its answer (8,900) ranks 2nd behind `npcd_discord_voice.md` (24,530); at 32 K the first fills the room the answer needed, at 16 K it does not fit and is passed over |
| e09 | **not** | placed | placed | its answer is 21,434 tokens |
| e14 | **not** | placed | placed | its answer ranks 2nd behind `flash_next_vision.md` (14,952) |

1. **Three phases place 15 of 16 answers within 57 K tokens**, from 391 files, the only miss the
   answer phase 2's cut dropped.
2. **Forward attention is the ranker it was over the whole pool.** Its two misses over every key
   (§7.1) were e06 and e13, each behind its nearest neighbour; over the survivors it makes the
   same two, behind the same files.
3. **A file's whole length is the wrong unit.** Phase 2 keeps large files — its 12.8 survivors
   average 41 K tokens, 525 K a question against answers of 1–21 K — and a whole-file budget lets
   one large wrong file ranked above the answer take its room (e06). Sections are the unit to read
   and place.

**The keys, read where they lie** (`provenance_gates qk-bench`, BlackWorld, the depth-2 pool's
2.99 M tokens at L43 and L47): forward attention's logits computed from the stored codes directly
(`candle_nn::kv_cache::cold_key_logits`, `docs/provenance_selection_v2.md` §6.6) against decoding
the keys to floats and multiplying:

| | Decoded, then float GEMM | Direct from the codes |
|---|---|---|
| bands on the direct path | — | 1,499,376 of 1,499,376 |
| one question (39 tokens), every key | 2.59 s | **1.59 s** |
| 617 question tokens, every key | **9.86 s** | 21.65 s |

The keys' read from the log took 3.4 s for the pool. The logits agree to 6.8 × 10⁻⁵ relative.

**Phase 3 run on the stored codes.** The same 16 questions through all three phases with phase 3's
logits from `cold_key_logits` — every kept file's chunk records read as stored, nothing decoded —
give **the same result to the last figure**: every reading's ranks, every budget's answers, files
and tokens, and every question's order of its kept files, the tables above unchanged. Phase 3
took 17.1 s for the 16 questions against 32.2 s decoded: the keys' read 3.2 s against 22.5 s,
the attention 13.9 s against 9.7 s — the direct path still a scalar loop over all three layers.

**The direct path optimised.** Each band's codes are made floats once (`[rank][token]`), the
query's weights folded once (`[query][rank]`), and the two multiplied as one small product of
fixed 32-token rows, compiled for AVX-512, AVX2 + FMA and the baseline and chosen at runtime; and
phase 3 folds a section's logits into its softmax once, not a chunk at a time. `qk-bench` again:

| | Decoded, then float GEMM | Direct, first | Direct, optimised |
|---|---|---|---|
| one question (39 tokens), every key | 2.65 s | 1.59 s | **0.80 s** |
| 617 question tokens, every key | 10.64 s | 21.65 s | 11.78 s |

The logits agree to 1.0 × 10⁻⁴ relative. Phase 3 on the 16 questions: the same output to the last
figure, its attention 9.8 s (13.9 s before) and its keys' read 3.0 s. What remains of phase 3's
time is the softmax, not the logits: the sweep folds every logit in at 5 temperatures on 3
layers to compare every reading, ~30 exponentials a logit; the reading phase 3 keeps (per-key ×16
on L43 + L47) needs 1 temperature on 2 layers.
One question at a time, as phase 3 runs, the direct path wins outright: about 0.28 s for a
question's 525 K survivor tokens, tens of milliseconds at section level. Batched, the decoded
GEMM wins until the direct path is an int8 GEMM itself.

**Phase 3 timed, then spread and narrowed.** Timing each question's share split the attention
into logits and their summing. It also showed why 9.8 s of wall time was far more than the work.
Phase 3 ran one task per question, so the wall time was the slowest question's: e14, with 774 K
kept tokens, against e10's 175 K. Two changes followed. Each (question, kept file, section) is now
its own task, 1,440 in all, and a file's sections are merged after (log-sum-exp per temperature,
max per layer-head). A chosen reading can also be named, and phase 3 then reads and computes only
its layers and its temperature. On the 16 questions, with the same ranks, budgets and orders to
the last figure:

| | Wall | Logits, CPU | Summing, CPU | Keys read |
|---|---|---|---|---|
| Every reading (3 layers × 5 temperatures), a task a question | 9.8 s | — | — | 3.0 s |
| Every reading, a task a section | **6.0 s** | 104.0 s | 82.9 s | 3.4 s |
| Per-key ×16 L43 + L47 alone (2 layers × 1 temperature), a task a section | **3.9 s** | 89.4 s | 32.4 s | 2.2 s |

The CPU columns are summed over threads. Per question they run from 2.0 s + 0.5 s (e10) to
8.3 s + 3.9 s (e14), roughly in proportion to kept tokens × query tokens.

With one reading, summing drops by 2.6×, and the logits are now about three quarters of what is
left. The logits do not drop by the one layer in three that is no longer read: 89 s on 2 layers
against 104 s on 3.

**The second round, measured before it was changed.** About 2 GFMA a thread-second is far below
what the CPU does, so timers went into each stage of the logits. Over the chosen reading's run:

| Stage of the logits | CPU |
|---|---|
| Queries laid into each chunk's palette order | 7.6 s (36%) |
| The product | 8.5 s (41%) |
| Per-band query weights (`q_r · d_r / s`) | 2.7 s (13%) |
| Codes decoded to floats | 1.1 s (5%) |

The assembly of the product showed separate `vmulps` and `vaddps` with the codes reloaded for
every query, and no fused multiply-add: Rust does not fuse a multiply and an add, because fusing
changes the rounding. Four changes followed, each with the 16 questions' output unchanged to the
last figure:

1. **A section is read once for every question that keeps it.** The 1,440 (question, section)
   tasks become 347 sections, each carrying every reader's queries stacked into one call a chunk,
   about 170 query tokens. The codes are decoded once for all of them, not once a question.
2. **Each chunk's logits are summed as they come.** `AttnAcc` keeps a running maximum and a sum
   per row (an online softmax), and its exponential is vectorised (`exp_sum.rs`: the 1.5 · 2²³
   shift and a seventh-order Taylor series, within 2 × 10⁻⁷ of the library's). This removes the
   section-wide logits buffer and its copy.
3. **The queries read along their own rows**, not across them, when laid into palette order:
   43.7 s → 25.3 s CPU on the logits.
4. **The scales go into the keys, not the queries** (`docs/provenance_selection_v2.md` §6.6).
   Each chunk's codes are widened with their scale, minimum and outer scale into a 32 KB
   `[dim][token]` tile in cache. The queries are multiplied against it where they lie, eight at
   a time with fused multiply-adds on AVX-512 and two on AVX2. That takes out the palette reorder
   and the weights pass, the 49% above. AVX-512 and AVX2 sum in the same order with the same
   rounding, so the three dev machines give the same bits.

| Phase 3, 16 questions | Wall | Logits, CPU | Summing, CPU | Keys read |
|---|---|---|---|---|
| Every reading, a task a section (round 1) | 6.0 s | 104.0 s | 82.9 s | 3.4 s |
| Every reading, a section for all its readers | **1.2 s** | 14.3 s | 12.6 s | 3.1 s |
| Chosen reading, a task a section (round 1) | 3.9 s | 89.4 s | 32.4 s | 2.2 s |
| Chosen reading, a section for all its readers | **0.5 s** | 9.6 s | 3.1 s | 1.9 s |

`qk-bench` again, the whole depth-2 pool: one question 0.31 s direct against 2.74 s decoded,
and 617 query tokens 4.05 s against 10.47 s. The direct path now passes the decoded float GEMM
batched as well. Phase 3's attention is now a quarter of its keys' read from the log, which runs
on one thread.

**Phase 1 on the card.** The lock kernel (`prov_lock_score.cu`) and its host reference
(`sig_v2::lock_score`) now compute phase 1's reading, sum θ 1: the three layers' filtered values
added, a run's threshold 1 standard deviation of the 7-pair mean (`7 · 1024` levels). Before,
they took the weakest layer at θ 2. Under a sum a pair below θ after one layer can still reach it,
so the kernel reads every layer of every chunk. On the depth-2 pool, now 832 sections and 392
files, 3.02 M tokens:

- **Kernel against host:** every one of 13,312 section scores equal, the spreads within
  1.2 × 10⁻⁷; 91 ms a launch, median of 10 (43 ms for the weakest layer, most of whose chunks
  stopped after L15);
- **Phase 1 in the harness:** 0.7 s with the pool's layout and copy, against 32.4 s on the host.
  The answer ranks are the float sweep's, `[96, 3, 49, 2, 1, 1, 6, 1, 12, 1, 1, 1, 1, 2, 4, 61]`
  against `[95, 3, …, 60]`. The two that moved, e01 and e16, each moved by the one file the pool
  gained. Top 1 7, top 5 11, top 10 12, the answer in the top 100 on 16 of 16;
- **The three phases end to end, phase 1 on the card:** the same result, 15 of 16 placed within
  57,344 tokens, every question's file order the same. Phase 2 (reverse attention, 690 sections
  against 617 keys) is still on the host, 23.8 s.

### 7.9 Phase 3 on the card: one layer, Q2_K keys (2026-12-03/04)

**The selection probe** (`POST /v1/substrate/zend/selection-probe`, `docs/provenance_selection_v2.md`
§9.10) runs the three phases on the daemon's own path and returns every phase's raw data. Phases
1 and 2 ran on the card and phase 3 on the host, over the stored keys at every signed layer.
Production placed 14 of 16. e01 was lost at phase 1: its lock rank moves between captures,
because 2–3% of a question's signs differ from one capture to the next. e16 was lost at phase 2's
cut.

**One layer is enough.** `evaluate`'s table by layer set showed L43 (signed layer 1) alone placing
14 of 16 within 57,344 tokens, as L43 + L47 did.

**Q2_K is enough** (`provenance_gates requant`: the dump's kept files, their stored L43 and L47
keys requantized per (token, head) row and read per key at ×1 to ×16). At Q2_K, L43 holds the
ranking at **×8: top 1 11, MRR 0.745, 14 of 16 placed**. Bare signs (1.5 bits) fall to 10 top 1
at ×4. The coarser the keys, the lower the temperature they read best at.

**On the card** (§9.11 of the design): each section's L43 K as Q2_K K pages beside its
signature pages, 5,376 B for every 32 tokens, and `prov_forward_q2k.cu` over every (question,
section) pair in one launch. The 16 questions on BlackWorld, the depth-2 pool (858 sections, 392
files, 3.13 M tokens), 710 sections (3.07 M tokens) read by phase 3:

| Phase 3 | First call | Next call |
|---|---|---|
| K pages found or built on the host | 5.18 s (710 built: read off the log, decoded, quantized) | 0.11 s (13 built, the pool's ingest moving) |
| The card: K pages written, launch, partials back | 1.24 s (710 sections' K pages written, 512 MB) | 0.16 s (13 written) |
| **Phase 3 in all** | 6.44 s | **0.29 s** |

The host path before it took 0.5 s for the chosen reading, and 1.9 s of that was the keys' read
off the log.

**The answer is the requant harness's, exactly.** `evaluate` recomputes all 16 placements from the
dump and they match the daemon's. Phase 3 reads `per-key x8 L1 mean` at **top 1 11, MRR 0.745,
14 of 16 placed within 57,344 tokens**, the same figures `requant` gave for Q2_K on the host.
Production places 14 of 16, the same as the host path: e01 is lost at phase 1 (lock rank 135),
e16 at phase 2's cut (lock rank 60, shortlisted, not kept). Every question the cut keeps the
answer for is placed. Other temperatures on the same data:

| Reading on L43 Q2_K | top 1 | top 3 | MRR | placed in 57,344 |
|---|---|---|---|---|
| per-key ×4 mean | 10 | 14 | 0.740 | 14 of 16 |
| **per-key ×8 mean** (production) | **11** | 12 | **0.745** | **14 of 16** |
| per-key ×16 mean | 10 | 12 | 0.701 | 14 of 16 |

**Run to run.** Four runs over two builds placed 14 of 16 every time, losing e01 at phase 1 and
e16 at the cut each time. The final build's second run, after the group sums were taken from the
half query, read ×8 at top 1 10, MRR 0.712, and ×4 at 11, MRR 0.771. A question's captured signs
differ by 2–3% from one capture to the next, so the kept files differ, and ×4 and ×8 trade places
within that spread. Phase 3 there: 0.22 s warm (0.04 s of keys, 0.16 s on the card). After a
restart the host cache is empty, so the first call takes 5.1 s (4.8 s of keys, 0.22 s on the
card, all 709 sections' K pages written).

## 8. Reproduction

The version-1 commands below were removed with the version-2 switch (`d1b906b13`), with the
scorer they read signatures through. §7's are the version-2 harness:

```bash
# §7: capture each question's Q, K and signatures, then attend over the knowledge base
cargo run -p candle-conversation --release --example provenance_gates -- \
  capture-q target/provenance-sample/captured-v2 \
  zend/examples/dependency_battery/battery_depth2.yaml \
  --daemon http://192.168.1.2:8081 --node 8f493d302853e184
cargo run -p candle-conversation --release --example provenance_gates -- \
  attend target/provenance-sample/captured-v2 \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog \
  target/provenance-sample/attend_v2.csv
# §7.4: one question against its answer and fifteen random sections (the last argument the
# seed; e14 7, e05 3, e11 5 and e13 2 drew the four pictures)
cargo run -p candle-conversation --release --example provenance_gates -- \
  hit-grid target/provenance-sample/captured-v2 \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog \
  docs/results/provenance_hit_maps_2026-12-01 e14 7
# §7.3: reverse attention on the same captures
cargo run -p candle-conversation --release --example provenance_gates -- \
  reverse target/provenance-sample/captured-v2 \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog \
  target/provenance-sample/reverse_v2.csv
# §7.5: the phase-lock score over the whole knowledge base
cargo run -p candle-conversation --release --example provenance_gates -- \
  lock-score target/provenance-sample/captured-v2 \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog \
  target/provenance-sample/lock_score.csv [max depth]
# §7.7: the lock's best 50 files, then reverse attention within them (the lock reading, the
# shortlist and the depth are the last three arguments)
cargo run -p candle-conversation --release --example provenance_gates -- \
  lock-reverse target/provenance-sample/captured-v2-now \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog 50 2
# §7.8: the same with a shortlist of 100; phase 3 runs over the cut's survivors. Phase 1 is the
# lock kernel (sum θ 1) on the card; the commands above ran it as a host sweep, before the kernel
# carried that reading
cargo run -p candle-conversation --release --example provenance_gates -- \
  lock-reverse target/provenance-sample/captured-v2-now \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog 100 2
# §7.8: phase 3 under its chosen reading alone, that reading's layers and temperature only
cargo run -p candle-conversation --release --example provenance_gates -- \
  lock-reverse target/provenance-sample/captured-v2-now \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog 100 2 "per-key x16 L1+L2 mean"
# §7.8: the lock kernel against the host reference, every section score, over the depth-2 pool
cargo run -p candle-conversation --release --example provenance_gates -- \
  lock-score-gpu target/provenance-sample/captured-v2-now \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog 10 2
# §7.8: forward attention's logits from the stored codes against decoding them
cargo run -p candle-conversation --release --example provenance_gates -- \
  qk-bench target/provenance-sample/captured-v2-now \
  zend/examples/dependency_battery/battery_depth2.yaml D:/prog 2
# §7.9: the three phases on the daemon's path, phase 3 on the card, then the dump evaluated
cargo run -p candle-conversation --release --example provenance_gates -- \
  selection-probe target/provenance-sample/sel.tpd \
  zend/examples/dependency_battery/battery_depth2.yaml 2 \
  --daemon http://192.168.1.2:8081 --node 8f493d302853e184
cargo run -p candle-conversation --release --example provenance_gates -- \
  evaluate target/provenance-sample/sel.tpd
# §7.9: the phase-3 kernel alone, synthetic pages checked against a host reference
nvcc -O3 -std=c++17 -arch=sm_120 -o target/microbench/prov_forward_bench.exe \
  candle-kernels/microbench/prov_forward_bench.cu
target/microbench/prov_forward_bench.exe 16 40 50 8192 20
```

`attend` prints each question's best readings and the files above the answer, then each query's
best readings over every question; the CSV holds every reading's rank on every question.

The version-1 commands of §2–§5:

```bash
# held-out battery sample (probes are cached under target/provenance-probe-cache)
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog battery-sample 600 1 target/provenance-sample/battery.csv 56 \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
# common-token sweep
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog battery-common 600 1 target/provenance-sample/battery_common.csv 56 0.75 \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
# hit maps, any number of <question>:<file> cases in one run
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog hit-map question target/provenance-sample/maps \
  t05:candle/candle-transformers/src/models/expert_lre/cache/policy.rs \
  t11:candle/candle-conversation/src/scheduler/decode/failure.rs \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
```

Each case writes three files:
- `<id>_<file>.csv`: every pair's agreement;
- `.pairs.csv`: each probe token's best match, its per-head agreement and its XOR;
- `.groups.csv`: every pair's agreement per fold group.

The images were drawn from those CSVs. The analyses in §2–§5 were run over the CSVs; the
battery CSV is 272,160 rows and the common-token CSV 3,470,040.
