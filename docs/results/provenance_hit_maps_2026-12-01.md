# What a provenance hit looks like — score samples and hit maps, 2026-12-01

The knowledge base's code-reading selection let in about 99 files at a chat's opening, most of
them noise. This records the measurements made while redesigning its score normalization:
- what the scan's raw scores look like on held-out questions;
- what a cut on them buys;
- what dropping common probe tokens does;
- what a real hit and a spurious one look like token by token.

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

## 5. Reproduction

```bash
# held-out battery sample (probes are cached under target/provenance-probe-cache)
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog battery-sample 600 1 target/provenance-sample/battery.csv 56 \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
# common-token sweep
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog battery-common 600 1 target/provenance-sample/battery_common.csv 56 0.75 \
  --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
# hit maps
cargo run -p candle-conversation --release --example provenance_gates -- \
  D:/prog hit-map t05 question candle/candle-transformers/src/models/expert_lre/cache/policy.rs \
  target/provenance-sample/hit_A.csv --daemon http://192.168.1.2:8081 --node 5a001edcba750e15
```

The images were drawn from those CSVs. The analyses in §2–§4.1 were run over the CSVs; the
battery CSV is 272,160 rows and the common-token CSV 3,470,040.
