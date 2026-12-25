# Calibration ranking: forced ranks for questions and content, and the dials that cut by them

**Status:** the question ranking and its dial are built (`zend/src/session/ranking.rs`,
`candle-conversation/src/projection/resolver/question_ranks.rs`, `projection/question_order.rs`,
`tuning/ranking.rs`); the page ranking (§3.2, and the pages of §3.3–§3.4) and
`content_page_share` (§5.1) are not built (§7). Builds on `docs/provenance_selection_v2.md` (the scan, stored probes),
`docs/placed_section_layout.md` §3.5d (calibration by section) and the calibration review of
2026-12-04 (`docs/results/calibration_review_2026-12-04/`).

## 1. Why

Before live selection locked content alone (§8), every selection's phase 1 read the whole
gallery: every section's content signatures and every one of its calibration questions'
(`provenance_selection_v2.md` §4.1). On BlackWorld (2026-12-04) that was 9.71 GB resident:

| Signatures of | Turns | Bytes | Share |
|---|---:|---:|---:|
| Knowledge-base content | 22,322 | 5.81 GB | 59.8% |
| Calibration questions | ~168,000 | 3.82 GB | 39.3% |
| Tool-catalog calibrations | 4,495 | 0.09 GB | 0.9% |

With the 3,639 sets then awaiting recalibration back, questions are ~44% of a ~10.5 GB gallery: a
section carries ~12.5 questions, ~280 KB of question signatures beside ~260 KB of its own content.

Not all of it earns its place. The review found sets whose questions name nothing their section
holds, and — unmeasured until now — nothing says which questions find their section and which
pages of a section a question finds it by. A ranking says so, once, and stores it; a dial then
cuts the scan to the best of each section, and moves without recomputing anything.

## 2. The rule

**An unranked section is scanned whole.** Every question and every page of a section with no
current rank is scanned, exactly as today. A rank only ever narrows a section that has one, so
the phase never running, running late, or being behind a recalibration costs nothing against
today. Its cut is bounded below by floors (§5.2), so no section a rank exists for becomes
unfindable.

## 3. The phase

**Ranking runs on one thread of its own, woken by what owes a rank** (`session::ranking`,
`calibrate::rank_wake`): each section's calibration as it is sealed, and either end of an ingest
pass. A section is ranked behind its seal; the sections calibrated before the ranking existed are
ranked by the same path. A wake while it ranks owes it one more look when it is done; calibration
never waits on it. Its launches are paced (§4.1). Its plan is calibration's:

- **Its unit is a section**, as calibration's is, named by its scan id.
- **A unit is owed a rank** when it has a current calibration and no stored order that ranked
  exactly the questions that calibration holds now (`question_order::owing_ranks`,
  `QuestionOrder::covers`, by signature stream). A recalibration holds other streams and so owes
  a new rank; a file's new version is new units.
- **A unit takes no lease**: a member ranks the sections it finds owed, and the order it stores
  replicates (§3.4).
- **It runs at the background band**, behind calibration: a pass ranks only units calibration has
  finished, and a pass that finds calibration still owed ranks what it can and leaves the rest.

### 3.1 Scoring a question

Each of a section's questions is scored as a **stored probe** — its calibration record used as
the question (`provenance_selection_v2.md` §3.2) — through **phase 1** over the **content** of
the sections it competes with, every calibration left out. No prefill and no capture: the record
is the question as production scans it.

**Its field, not the whole kind.** A section's order needs its questions compared on the same
evidence against the sections that could be taken for it — its file's other sections and its
neighbours' — not against every section of the knowledge base. The kind's sections are taken in
path order and ranked a batch at a time, so a batch is a neighbourhood: its questions compete among
the batch's own sections, widened by the sections nearest them until there are at least 512
(`rank_field`) — which is what a section ranked behind its seal competes among. The scan costs its
gallery's tokens, so this is the whole saving: ~0.6M tokens against the kind's 25.7M, a question
~1 ms where it was ~35 ms.

**Content alone, so the questions share launches.** A question is worth scanning when it finds its
section's content, and with no calibration in the gallery no question can find itself. Leaving out
only its own window (§4.1, `exclude`) gives every question a gallery of its own and so a launch of
its own; leaving out its section's gave a launch a section, ~16,900 over the knowledge base, each
behind a ~2-minute assembly — most of a day, measured on the first build. Against content alone
every question faces one gallery, half the size, and any number of questions share a launch and
one cached index — the content-only index sits in the arena's index cache beside the live one (the
cache is bounded by bytes, not count), so the live scans keep theirs.

From each question's phase-1 scores:

- **own rank**: where its own section's content lands among its field, 1 the best;
- **margin**: its own section's normalised score less the best other section's;
- **best other**: that section, when it is not its own.

### 3.2 Attributing a question's hit to pages

Phase 1 keeps per-(probe token, case) statistics, not which gallery token won. To learn which
pages of a section a question finds it by, the phase runs the same scan a second time over a
**bounded** set — the question's own section and its top `R` others (`R` = 8) — with **each page
of those sections registered as its own case**. A case is whatever the scan's descriptor table
names (invariant 2b), so this is the production kernel over a different table, not a new kernel.
Per page it keeps the question's best vote.

### 3.3 Forcing the ranks

Within each section, **every question and every page takes a unique rank**:

- **Questions**, by own rank ascending, then margin descending, then their signature stream
  (`QuestionOrder::forced`). The
  best question of a section is the one that most surely finds it.
- **Pages**, by the votes they took from **their own section's** questions, summed, less those
  they took from **other sections'** questions. A page every file's questions hit — imports, a
  licence header, a common helper — sinks: it attracts and decides nothing. A page no question
  hit ranks last, its order among those the page order.

### 3.4 What is stored

Keyed objects in the substrate, beside the failure counts (`calibrate::failures`), so they
replicate as records do and outlive a compaction:

- `calibration/rank/{section scan id}` — the section's questions, best first; per question, its
  signature stream, own rank, margin and best other (`projection/question_order.rs`).
- `content/rank/{unit}` — per page (by index in the section), its rank and the own and foreign
  votes it was ranked by. Not built (§7).

An order that did not rank exactly the questions the section's calibration holds now is no rank
(§2): read as unranked, replaced by the next pass.

## 4. The cost

- **Scoring** — every question once through phase 1 over its field's content: ~200,000 stored
  probes. The scan is compute-bound — a question costs its probe tokens times the gallery's — so
  against the whole kind it was **~35–45 ms a question** over BlackWorld's 25.7M content tokens
  (measured live, 2026-12-04: 1,024 questions in 36 s), ~2.2 hours of the wave thread; against a
  512-section field (~0.6M tokens) it is **~0.75–1.5 ms** (`bench_question_ranking_field`), ~4
  minutes. Batching does not change that sum (§4.1).
- **Attribution** — per question, `R + 1` sections' pages, a few hundred cases.
- **The backfill** is the first pass over every unit; afterwards ranking follows each seal, ~0.5 s
  of wave thread a section against the ~300 s of decode its calibration took.

### 4.1 The pace

Every gallery launch runs on the scheduler's wave thread, which issues no forward until it is done
(`scheduler::remote_arena`, `background_scans`: one background launch a loop pass). A launch of
1,024 questions held it 36 s — every live turn waited it out, and calibration turns failed for
making no progress in 60 s. So the ranking is paced (`RankPace`), by two limits:

- **A launch fits a budget**: 80 ms, sized from the last launch's *own* time a question — the
  kernel at its device time, not the wall, which also counts the forward queued ahead of it and
  the wait in the background queue — from 8 questions up to 256.
- **A duty cycle**: after a launch that held the wave thread `t`, the ranking rests
  `t × (1 − duty) / duty` before the next — at most a tenth of the wave thread, whatever the
  loop's cadence.

The scheduler serves one background launch a loop pass — ~2.3 s under load — so a launch's width
is the ranking's rate: against its field a question is ~1 ms, ~80 to a launch, ~35 questions a
second, the knowledge base's ~200,000 in ~1.5 hours at ~3% of the wave thread. Against the whole
kind a question was ~35 ms, two to a launch: ~2.5 days.

Width costs nothing per question: `bench_question_ranking_launch` (21,000 sections, the `scopes`
policy, BlackWorld 2026-12-04) — a question's cost falls with the launch's width only until the
tail of its last 32-token query tile is shared, and is flat beyond:

| Question tokens | 1 a launch | 2 | 8 | 64 |
|---:|---:|---:|---:|---:|
| 48 | 3.74 ms | 2.61 | 2.11 | 2.05 |
| 128 | 5.82 | 5.14 | 5.24 | 5.56 |
| 256 | 10.04 | 10.10 | 11.64 | 11.43 |

(wave-thread time a question over 5.4M gallery tokens; the kernel is 90–95% of it and scales with
the gallery). Against a field (`bench_question_ranking_field`, 512 sections × 1,224 tokens):

| Question tokens | 8 a launch | 32 | 80 | 256 |
|---:|---:|---:|---:|---:|
| 128 | 0.82 ms | 0.84 | 0.89 | 0.75 |
| 256 | 0.74 | 1.52 | 1.43 | 1.02 |

— the kernel ~0.3–0.8 ms of it and the row cache, which a probe asked once never reads back,
0.3–1.0 ms. A question's scores do not depend on the launch it rides
(`a_questions_scores_do_not_depend_on_its_launch`: bit-identical).

## 5. The cut

### 5.1 The dials

One entry in the tuning store (`/v1/tuning`, `ranking.questions_per_section`,
`tuning/ranking.rs`), read per scan, and one designed beside it:

- **`questions_per_section`** — scan a ranked section's best `k` questions. `0` reads every one,
  which is `all` below.
- **`content_page_share`** — scan a ranked section's best `p` per cent of its pages. `100` is
  every page. Not built (§7): its column below is the design's.

They cut by stored ranks, so moving one changes the next scan and recomputes nothing.

**Defaults by card**, chosen at start from the total VRAM the device reports, never assumed, and
held per member (the tuning store is each member's own):

| Card | `questions_per_section` | `content_page_share` | Shortlist read whole |
|---|---:|---:|---:|
| More than 64 GiB (BlackWorld, 71.2 GiB) | 6 | 100 | top 100 sections |
| 20 to 64 GiB (the 3090, 24 GiB) | 4 | 40 | top 40 sections |
| Less than 20 GiB (the 4090 Mobile, 16 GiB) | 4 | 10 | top 10 sections |

Modelled on BlackWorld's gallery of 2026-12-04 at full strength — ~201,000 questions over 16,894
calibrated sections at 22.7 KB a question turn, 5.81 GB of content, 0.09 GB of tool
calibrations, 10.46 GB in all — with each section keeping at most `k` of its questions:

| Card | Gallery resident, if the cut were evicted (§7) | Read per selection | Against today |
|---|---:|---:|---:|
| More than 64 GiB | ≤ 8.20 GB (11.5% of 71.2 GiB) | ≤ 2.33 GB | 4.5× less read |
| 20 to 64 GiB | ≤ 3.95 GB (16.5% of 24 GiB) | ≤ 1.54 GB | 6.8× less read |
| Less than 20 GiB | ≤ 2.20 GB (13.8% of 16 GiB) | ≤ 1.53 GB | 6.8× less read |

A section's floor (§5.2) holds under every row: at 10 per cent a section of fewer than ten pages
keeps its best one.

Questions are 99% of what either reads: `questions_per_section` sets a scan's speed, and
`content_page_share` a small card's VRAM. The defaults stand until the dial curve (§6) is
measured; a cell of it that loses a placement against `all`/`100` replaces them.

### 5.2 Floors

Whatever the dials, a ranked section keeps **its best question and its best page**. A section is
never cut below being findable by its own best evidence.

### 5.3 How the scan applies it

The scan reads the gallery through descriptor tables (invariant 2b; the gallery's
`region_ptr_cache`). A cut is a table that lists only the kept turns — a question is a turn — and,
for a section's content, only its kept pages. The table is rebuilt when a dial moves or a rank
lands; a scan never filters per row.

## 6. Measuring it

- **The dial curve.** The 16-question battery and the 56 of the full sweep, at
  `questions_per_section` ∈ {1, 2, 3, 5, all} × `content_page_share` ∈ {25, 50, 75, 100}: answers
  placed, phase-1 hit rate at 300 and 1,000, and bytes scanned per selection. The defaults are the
  narrowest cell whose placements equal `all`/`100`'s.
- **The circularity check.** A section's questions were drafted from it, so its pages look well
  hit by them almost by construction. The dial curve is measured on **battery questions only** —
  none drafted from any file — and the content ranking is checked against the pages live
  selections place (the selection telemetry), not only against calibration's own hits.
- **The review.** The calibration review route gains each set's own ranks: its median own rank and
  its share at rank 1. A set flagged `invented` (`calibrate::grounding`) is expected at the bottom;
  one that grounds and still ranks low is a finding.

## 7. Residency

**A question below the cut is given up.** A scan names the calibration turns its cut leaves out
(`assemble_member_scans`), and the gallery drops each one it holds unpinned at its next index
build (`gallery_arena::released`), beside the turns past their keep time. A turn no scan reads
would otherwise stand until its keep time ran out, and a card under no pressure sets none: on
BlackWorld (2026-12-05, `keep_within_secs: null`) a question cut on the first scan after its rank
landed held its pages for the life of the process. A reader that wants one again — a dial raised,
a probe that locks every question — uploads it again, as any turn not resident. Live selection
reads no calibration question at all (§8), so after a start none is resident for it.

Pages are not cut yet: `content_page_share` needs the page ranks of §3.2 and a keep by page in
the gallery's dedup overlay, neither built.

## 8. Under the three phases

The selection of `docs/provenance_selection_v2.md` locks content in phase 1. The selection
probe takes `questions_per_section` per request: with it set, phase 1 also locks each section's
kept questions, and a section's lock is the best of its content's and its questions'
(`provenance::three_phase::run::fold_calibrations`). The questions are read in phase 1 only —
they hold no K. The dial curve under the three phases is measured with `provenance_gates
evaluate` on the probe's dumps (`docs/provenance_selection_v2.md` §10).

**Measured on the 102 tuning questions (BlackWorld, 2026-12-05), phase 1 alone:**

| Calibration questions locked | Top 10 | MRR | Answer file shortlisted | Placed |
|---|---:|---:|---:|---:|
| none (content alone) | **26** | **0.198** | **59** | **18** |
| best 6 a section | 10 | 0.035 | 29 | 8 |
| best 4 a section | 10 | 0.042 | 26 | 10 |
| best 2 a section | 7 | 0.031 | 26 | 8 |
| every one | 10 | 0.054 | 36 | 9 |

A calibration question locks on far more questions than its own section answers, so every
section that has them climbs past the content that answers. **Live selection locks the content
alone**: the knowledge base is chosen at each question's first reading by the three phases with
no calibration question in the pool, and no live scan reads a section's calibrations any more —
none is made resident in the gallery for selection. The ranking (§2–§4) and its dial remain for
the `section-scores` route and the probe.
