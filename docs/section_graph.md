# The section graph: calibration edges, spread at every reprojection

**Status: plan.** Builds on `docs/calibration_ranking.md` (stored probes, the ranking pass,
its pace), `docs/provenance_selection_v2.md` (the three phases, §3.1's reasoning windows),
`docs/placed_section_layout.md` §3.5 (the range, residency, step admission) and the
calibration review of 2026-12-04 (`docs/results/calibration_review_2026-12-04/`). It replaces
the think-steering direction of `docs/reasoning_driven_retrieval.md`, which is parked.

This document is in the knowledge base and is calibrated like any other. It names no battery
question and no answer file, and neither may any design document: a calibration question drafted
from one would be an edge straight to the answer (§7).

## 1. Why

Selection is matching. Of the 36 live questions whose answer file the selection probe did not
place (120 questions), 29 fall out in phase 1: the question shares no signature with the answer
file. Misses grow with hops: 21% of direct questions, 29% of transitive, 42% of architectural.

An architectural question is a rule or boundary stated in prose, plus the code that carries it
out. Phase 1 finds the prose, the document that states the rule, and not the code, because the
question's words are the document's. A graph that links sections to the sections that carry
out, feed, or share an assumption with them lets selection follow one or two hops from what
phase 1 does find.

Reasoning windows (`provenance_selection_v2.md` §3.1) already widen the knowledge base mid-think.
They bring in 12.5–20% of the opening's misses, but each costs a phase-1 lock launch on the wave
thread (144–390 ms), so they run every 256 tokens. A graph spread is a table lookup on the host,
under a millisecond and with no launch, so it can run at **every** reprojection.

## 2. What calibration gives today, and why it is not a graph

- **The ranking** (`calibration_ranking.md` §3.1) scores each question against a 512-section
  **path neighbourhood** (`rank_field`) and keeps one **best other** section. An edge to a
  section outside the question's directory can never appear, and only the single best one is
  kept.
- **`elsewhere`** (`calibrate::grounding`) flags a set whose names belong to **another section of
  the same file**. It is a within-file signal, not a cross-file edge, and the file's own sections
  already travel together through the files set.
- **The docs profile avoids code names on purpose.** `concepts` forbids "where is X defined";
  `implements` asks at most 8 questions, one per 1,600 tokens; `architecture` asks about the
  design "as a whole". The rule dates from when phase 1 locked calibration questions, so a
  document's question naming a function voted the document above the file that defines it.
  Live selection no longer locks any calibration question (`calibration_ranking.md` §8), so that
  reason is gone. For a graph, a document question naming the code that carries out its rule is
  exactly the edge wanted.

## 3. The plan

Six steps. Each ends in a measurement, and the graph's live path is built only if step 4 passes.

### Step 0 — Guards

1. **No battery specifics in an ingested document.** The battery's answer key and results are
   ignored (`motherd.yaml` `ignore`), but three live design documents name battery question ids,
   and one names a question's answer files:
   - `provenance_selection_v2.md`
   - `provenance_system_collection.md`
   - `reasoning_driven_retrieval.md`

   Each run-specific passage moves to its run's note under `docs/results/` (ignored), and the
   design text keeps only aggregate numbers. A check in `zend/examples/dependency_battery` lists
   every ingested path holding a battery question id or a question's wording, and fails the run
   on any hit.
2. **The prompt edit seals nothing.** The `calibrate:` block is not ahead of the files range, but
   `cargo test -p zend --features cuda --test seal_prefix` must pass before the deploy.
3. **Battery conversations teach nothing.** They are tombstoned after every run (`sweep`), and
   the learned edges of step 5 are drawn only from conversations whose identity is not
   `service:battery`.

### Step 1 — The reach check on today's edges (baseline)

A `graph-reach` subcommand of `provenance_gates`, run over the selection probe's dumps.

1. Build the graph from whatever edges are stored. Today that is `best_other` alone.
2. Seed each question from phase 1's top files and the opening's placed sections.
3. Spread one hop and two hops.
4. Report three numbers:
   - **reach**: the share of the opening's missed answer files the spread names;
   - **fan-out**: the sections it adds, at the 50th and 95th percentile;
   - **precision**: the share of added sections that are an answer file of any question.

This fixes the yardstick before anything changes, and tests the spread's code offline against
real dumps.

### Step 2 — Expand the docs profile (architecture)

The docs profile's prompts grow from three to five, up to the 64 questions one calibration holds.
Every prompt still asks only about what the document itself names.

| Prompt | Today | Planned | Asks |
|---|---|---|---|
| `concepts` | 600/tok, ≤14 | unchanged | What a rule, decision or term is, and why. No code names. |
| `implements` | 1,600/tok, ≤8 | **600/tok, ≤16** | Which part of the system the document names carries out a rule it states, and what goes wrong when it is broken. |
| `mechanisms` | — | **800/tok, ≤12** | For each rule, invariant, boundary or limit the document states: which check, function, kernel, type or setting **named in the document** enforces or carries it, asked in the document's own words for the rule ("which check refuses what this rule forbids?"). |
| `flows` | — | **1,200/tok, ≤10** | How the parts the document names hand off: what one produces that another consumes, in which order, and which parts share a constant, layout or convention with no call between them. |
| `architecture` | per file, ≤16 | per file, **≤12** | Unchanged in wording; its cap gives way to the two new prompts. |

Together the caps make 14 + 16 + 12 + 10 + 12 = 64. The new prompts keep the profile's
safeguards:
- write from the document as it is in the knowledge base above;
- never "if this were changed, which file would…";
- never a path or mechanism the document does not mention;
- write fewer rather than invent.

The prompt text is drafted from the documents' own shape (rules, boundaries, handoffs), never
from a battery question.

**The rerun is calibration only.** A unit's calibration marker digests its profile's prompts
(`calibrate::spec::marker`). Changing the docs profile therefore owes a new calibration to the
docs units alone, and the calibration plan finds and redrafts them with no ingest and no reseal.
Their ranking follows by its own marker.

The size, measured from the tree: 702 ingested document files, ~8.2 MB of text, about 1,800
sections. The rate is read from the last recalibration pass before starting, and the pass runs
at calibration's background band.

### Step 3 — The edge pass: the wider graph

A pass of its own (`calibrate::edges`, one concern per file), woken as the ranking is, behind it,
and paced by the ranking's `RankPace`.

- **Against the whole kind.** Each question is scored as a stored probe through phase 1 over the
  **content of every section of its kind** (`scopes`: code and documents together), every
  calibration left out. This is what lets a document question find code in another crate.
  Measured cost: ~35–45 ms a question over 25.7M tokens (`calibration_ranking.md` §4). About
  20,000 docs questions take ~15 minutes of wave thread, ~2.5 hours at the ranking's tenth duty
  cycle.
- **The top `K`, not the best one.** Per question, the `K` = 8 best sections other than its own,
  each with its pooled-band score and its own section's score. A section is kept only within
  `δ` of the question's own section, or above the band's 95th percentile when its own section is
  not in the top `K`. The δ is set on the step 4 check, not guessed.
- **Stored** as `calibration/edges/{unit}`: the edge marker `edges|{scheme}|{calibration
  marker}`, and per question its `K` (section, score) pairs. It replicates and survives a
  compaction like the ranks, and a recalibration owes new edges.
- **Code questions second.** The code profile's `uses`, `calls` and `assumptions` prompts are the
  cross-file questions code has; at the whole kind's cost, all ~170,000 code questions would take
  days. So the pass covers docs units first, then these three prompts' questions. A calibration
  record does not yet say which prompt wrote a question, so the sealed record gains each turn's
  prompt name.

**The graph** is built from the stored edges at start and updated as edges land, in memory, per
member:
- `w(s→t)` sums, over `s`'s questions, the score margins of `t`;
- each target is damped by its in-degree, so a hub section every question reaches (a crate root,
  a README) attracts and decides nothing, as the ranking's pages are (`calibration_ranking.md`
  §3.3);
- each section keeps its 16 strongest edges.

The edges are read in both directions: a document's edges to code are also the code's edges back
to the document.

### Step 4 — The reach check on the new edges (the gate)

Step 1's `graph-reach` again, on the same dumps.

**The gate:** the spread reaches at least 30% of the opening's missed answer files at a 95th
percentile fan-out of 16 sections or fewer. Below that, the live path is not built. The check's
breakdown says which way to go next:
- if architectural misses gain, extend the edge pass to the code prompts;
- if nothing gains, the edges themselves are noise. Their precision is checked against a free
  ground truth: the defining files of the names a document puts in backticks.

### Step 5 — The spread at every reprojection

The live path, built only after step 4 passes.

1. **Seeds.** Each reprojection boundary (`reproject_prepare`, beside `widen_by_reasoning`) seeds
   from the placed sections the slot read hardest at this boundary, plus the question's phase-1
   top files held in its `Captured`.
2. **Spread.** One hop at full weight, a second at half weight, capped at 16 sections, and
   filtered by the reader's scope exactly as selection filters, so an edge never reaches a
   section its reader may not see.
3. **Admission.** The candidates join the files set through `files_widen` (as a reasoning
   window's do), at a momentum below the chosen sections'. Residency (2× the range) and step
   admission's shadow scans then decide what is actually placed: the graph proposes, attention
   decides.
4. **Cadence.** At every reprojection. The reasoning windows keep their 64-then-256 cadence, and
   are made rarer only if the light battery shows the spread covers them.
5. **Telemetry.** A log line per spread (`seeds`, `candidates`, `joined`, `µs`) and, per answer,
   the share of placed sections that entered through an edge, so the battery can attribute
   placements to the graph.

**Learned edges** come after, if step 5 gains. In a tools-on conversation, a file a tool read
after the memory had not placed it becomes an edge from the sections placed at that point. These
are stored as calibration edges are, never drawn from the battery's identity, and scoped by the
conversation's reader.

## 4. Measuring

- **Offline:** `graph-reach` (steps 1 and 4): reach, fan-out, precision, by category.
- **Live:** the light battery (C1, one run), against 12-14's 36.7% recall and 65.0% placed at the
  first answer token. The target is 75% placed. Recall is read beside it, since placing an answer
  file has not yet meant reading it (48.9% recall when placed).

## 5. What it does not change

- Live phase 1 locks content alone; no calibration question is scanned live.
- The first reading's choice, the range and step admission are unchanged; the spread only widens
  the set they choose from.
- No model output is steered or written into: every token of the think block stays the model's
  own sample.

## 6. Order of work

| Step | Builds | Ends with |
|---|---|---|
| 0 | Contamination check; passages moved to `docs/results/` | A clean check, and `seal_prefix` passing |
| 1 | `provenance_gates graph-reach` | Baseline reach on `best_other` |
| 2 | Docs profile prompts | Docs units recalibrated on BlackWorld |
| 3 | `calibrate::edges`; prompt name in the record; graph table | Edges stored for every docs unit |
| 4 | — | The gate: reach ≥ 30% at fan-out ≤ 16 |
| 5 | Spread in `reproject_prepare`; telemetry | Light battery |

## 7. Circularity

Calibration drafts only from the knowledge base. The battery's questions, answer key and results
are outside it, and step 0's check keeps them out of every document inside it. A design document
that cites a battery question by id or wording, or names its answer files, would be drafted into
questions whose edges lead straight to the answer: the cheat the light battery exists to rule
out.
