# Calibration as experience: runs in rounds, proposals at every reprojection

**Status: plan.** Builds on:
- `docs/calibration_ranking.md`: stored probes, the ranking and its pace, cuts by descriptor table;
- `docs/provenance_selection_v2.md`: the three phases, and §3.1's reasoning windows;
- `docs/placed_section_layout.md` §3.5: the range, residency, step admission;
- `docs/replicated_substrate.md`: local-only records, tombstones, maintenance;
- the calibration review of 2026-12-04 (`docs/results/calibration_review_2026-12-04/`).

It replaces the think-steering direction of `docs/reasoning_driven_retrieval.md`, which is parked.

This document is in the knowledge base and is calibrated like any other. It names no battery
question, no answer file and no answer, and neither may any design document (§8).

## 1. Why

Selection is matching. The selection probe ran 120 live questions; for 36 it placed no answer
file. Of those 36, 29 fall out in phase 1: the question shares no signature with the answer file.
Misses grow with the hops between a question's words and its answer:

| Category | Miss rate |
|---|---:|
| Direct | 21% |
| Transitive | 29% |
| Architectural | 42% |

A question that needs a hop is answered, with tools on, by the model walking the hop: it reads
what it was given, names what it lacks, and opens the next file. In the light battery of 12-14,
91% of the answers that recalled nothing ended by stating a gap, and 70% named the missing file
or identifier.

That walk is the knowledge wanted: from this state of a reasoning, this section was found and
used next. Nothing keeps it today.

Calibration already asks every section's questions with thinking on, but:
- each question is asked **alone, behind an empty knowledge base**, for 64 tokens of thinking;
- the only record kept is its signature;
- the ranking scores it against a 512-section **path neighbourhood** and keeps one **best other**
  section (`calibration_ranking.md` §3.1).

So no link to another directory can appear, and no record says what was used.

This plan lets calibration go on. Each question runs as an ordinary conversation, and what its
reasoning finds and uses is kept as **experience** that live reprojections draw on.

## 2. The calibration run

**One change from production.** A section's question is asked as a normal conversation under
the production projection, with that section **forced in at top-1** of the first reading's order.
Everything else runs as it does live:
- the first reading's three phases;
- the reprojections and the reasoning windows;
- thinking;
- tool calls, with the reasoning after each.

**The answer is never decoded.** The run stops at the final `</think>`, the one not followed by
a tool call.

- **Identity.** A calibration service identity. Its conversations are never a live reader's
  history, and the battery's identity is never used.
- **Which questions.** Only sets the calibration review does not flag `invented`, and only each
  section's best one or two questions by the ranking's forced order (`calibration_ranking.md`
  §3.3).
- **Tool rounds** are capped at 6. A run that reaches the cap stops there, keeping what it
  recorded.
- **A tool read of a knowledge-base file is a placement.** A `file_read` of a file the knowledge
  base holds is answered by forcing the read section into the next projection, not by appending
  its text. It costs no prefill and adds no KV. The pilot (§6) measures it against a text read,
  since sealed K/V is read less reliably than fresh text.

### 2.1 The phases of a turn

A run is cut at its **phase boundaries**: the points where the projection is chosen again.

| Phase kind | Its window |
|---|---|
| `question` | The question, at the first reading. |
| `opening` | The first reasoning window (64 decoded tokens). |
| `thinking` | Each later reasoning window. |
| `tool_call` | The reasoning that ends in a tool call. |
| `after_tool` | The first reasoning window after a tool result. |

### 2.2 The experience record

Each phase boundary writes one record:
- **phase kind**;
- **signature** of the boundary's window, as the gallery stores any turn's;
- **hits**: the top N = 16 sections the projection's three phases ranked, each with its phase-3
  score;
- **used**, per hit: whether the reasoning went on to use it. A hit is used when, before the
  next boundary, any of these happens:
  - attention reads the placed section above the step-admission threshold;
  - a tool opens it;
  - the next boundary's projection holds it through its cut.

`used` is the label. Without it a record says only what was similar; with it, what was needed.
A tool read is the strongest label, because it is a hop the memory missed.

Records are keyed objects, `calibration/experience/{unit}/{question}/{boundary}`, under an
experience marker `experience|{scheme}|{calibration marker}`. A recalibration owes new runs.
They replicate and survive maintenance as ranks do.

A record is kept only if one of its hits was used. A boundary that found nothing it used teaches
nothing, and the bound matters: the gallery holds the records' signatures (§4).

## 3. Rounds

Calibration runs advance **one phase per round, every unfinished run together**:

1. **Round 1.** Every owed question's first reading. The `question` records are stored.
2. **Round *r*.** Every unfinished run decodes to its next phase boundary, or answers its pending
   tool call and decodes to the boundary after it. The round's projections draw on the records of
   rounds 1 to *r*−1 exactly as live reprojections do (§4).
3. A run that reaches its final `</think>` or the tool-round cap finishes (§3.3).

- **Uniform work.** A round is the same shape across thousands of runs: all first readings, or
  all decodes of one window. That fills waves as production traffic seldom does.
- **The graph grows as it is built.** Round *r* reaches what other sections' runs found in
  earlier rounds, so a hop discovered from one section is offered to every run whose reasoning
  reaches a similar state.
- **No dependence on order.** Round *r* reads a **snapshot** of the records rounds before it
  stored, never what its own round writes. A run's records do not depend on which run went
  first, and two passes over the same knowledge base are comparable.
- **Rounds are not lockstep.** Runs finish at different rounds. A round is every *unfinished*
  run's next phase, and it never waits for a run that has finished.
- **Damping.** Later rounds lean on earlier records, so a section many records point to would
  draw ever more. Proposals are damped by how many records point to a section (§4), as the
  ranking sinks a page every file's questions hit (`calibration_ranking.md` §3.3).

### 3.1 Between rounds: the run is suspended in the substrate

A run is not tombstoned until it finishes. Between rounds its KV stays in the substrate, and the
next round resumes it with no prefill. The substrate grows while runs are unfinished, and only
then.

**To build: suspending a turn part way.** A turn is persisted whole when it ends. A tool round
sits inside the turn, and the slot holds it live from the question to the answer. A calibration
run must be persisted at a phase boundary inside its turn and resumed from it, possibly after a
restart. Two routes:

1. **Seal the partial turn** with every segment real, its reasoning included, and resume it as a
   continuation of the same assistant message: no template tokens between the halves, positions
   unbroken. The slot's whole decode state is parked with it, as the scheduler parks durable
   state today. Durable, so a deploy loses no round.
2. **Move the live slot's KV down the tiers** and back. Cheaper per boundary, but it does not
   survive a restart.

Route 1 is the plan. Each run's progress (its round, its pending tool call, its records) is a
keyed object, so a restart resumes every unfinished run where it stood.

### 3.2 The scratch is local

Today a record stays on its member only by its type (`RecordType::is_local_only`): the header
index, the model binding, the branch-checkpoint cache, housekeeping. A calibration run's turns are
ordinary turn records and would replicate to every member, though they are scratch.

**To build: a local timeline.** A timeline created local writes its records with a local mark.
Replication skips them as it skips the local-only types, and its tombstone needs no replicating
either.
- One member runs a unit, under the calibration lease (`ingest_lease::share_calibration`).
- **Only the experience records replicate.**
- If the member is lost, its unfinished runs are lost with it and run again from their question.

### 3.3 Retirement

When a run finishes:
1. its records are written, if not already;
2. its timeline is tombstoned;
3. maintenance reclaims the segments as they go dead.

Each run retires **as it finishes**, not when the pass ends: no later round reads another run's
KV, only its records. The substrate's peak is the unfinished runs' KV alone.

**Never `compact`.** A full compaction of a live substrate lost every stream on 2026-11-28, and
its cause is still open. Retirement is tombstones and ordinary maintenance.

## 4. Live use: proposals by phase

At each live reprojection boundary, of phase kind *P*:

1. **Content ranks as today.** Phase 1 locks content alone; no experience record is ever in the
   content ranking. This is §8 of `calibration_ranking.md`: calibration questions scanned beside
   content outranked the content that answers.
2. **Experience proposes, from its own pool.** The boundary's window is scanned against the
   **records of kind *P* only**, through a descriptor table listing them (§5.3 of that document;
   no new kernel).
   - Like is matched with like: a reasoning window against stored reasoning windows, a post-tool
     window against stored post-tool windows.
   - The pool is small next to the content gallery, so the scan is short.
   - A matched record votes **for its used hits, not for its own section**. A section's weight is
     the sum over matched records of the match score times its `used` share, damped by how many
     records point to it.
3. **Capped and scoped.** At most 16 sections are proposed. Each is filtered by the reader's
   scope exactly as selection filters, so experience never reaches a section its reader may not
   see.
4. **Attention decides.** The proposals join the files set through `files_widen` at a momentum
   below the chosen sections'. Residency (2× the range) and step admission's shadow scans decide
   what is placed.
5. **Telemetry.** A log line per boundary: kind, records matched, proposed, joined, time. Per
   answer, the share of placed sections that entered by experience, so the battery attributes
   placements.

The reasoning windows keep their 64-then-256 cadence. They are made rarer only if the light
battery shows proposals cover them.

**Learned live.** A live tools-on conversation writes records the same way at its boundaries,
under its own reader's scope. The battery's identity never does.

## 5. Measuring

- **Offline: `experience-reach`**, a subcommand of `provenance_gates` over the selection probe's
  dumps. For each question it replays the opening and the first boundaries, takes the
  proposals, and reports:
  - **reach**: the share of the opening's missed answer files proposed;
  - **fan-out**: the proposals, at the 50th and 95th percentile;
  - **precision**: the share of proposals that are an answer file of any question;
  - each by category.

  **Baseline:** the same command over today's `best_other` links, as a one-hop spread.
- **The gate:** reach at least 30% at a 95th-percentile fan-out of 16 or fewer. Below it, the live
  path is not built, and the records' `used` labels and damping are revisited first.
- **Live:** the light battery (C1, one run), against 12-14's 36.7% recall and 65.0% placed at the
  first answer token. The target is 75% placed, with recall read beside it.

## 6. Order of work

| Step | Builds | Ends with |
|---|---|---|
| 0 | The guards (§7) | A clean contamination check; `seal_prefix` passing |
| 1 | `experience-reach`, run over `best_other` | The baseline |
| 2 | Suspend and resume part way through a turn (§3.1); local timelines (§3.2); tool reads as placements; the record writer; the round driver; retirement (§3.3) | Each tested alone; a 20-section run end to end on a scratch substrate |
| 3 | **Pilot:** the ~1,800 sections of the ~700 ingested document files, best question each, on BlackWorld | Cost per round; KV per unfinished run at the peak; records kept per run; `used` share |
| 4 | — | The gate, on the pilot's records |
| 5 | Live proposals (§4) | The light battery |
| 6 | Widen: code sections; then the document prompts (§6.1) | The light battery again |

The pilot needs no recalibration: it runs the questions already stored.

### 6.1 The document prompts, later

Once runs pay, the docs profile gains prompts that give runs better questions to start from. Each
asks only about what the document itself names:

| Prompt | Today | Planned |
|---|---|---|
| `concepts` | 600/tok, ≤14 | unchanged |
| `implements` | 1,600/tok, ≤8 | 600/tok, ≤16 |
| `mechanisms` (new) | — | 800/tok, ≤12: which check, function, kernel, type or setting named in the document enforces each rule, boundary or limit it states |
| `flows` (new) | — | 1,200/tok, ≤10: how the parts it names hand off, and which share a convention with no call between them |
| `architecture` | per file, ≤16 | per file, ≤12 |

The caps total 64. A changed profile owes a new calibration to its own units alone
(`calibrate::spec::marker`), and their runs follow by the experience marker.

## 7. Guards

1. **No battery specifics in an ingested document.** The battery's answer key and results are
   ignored (`motherd.yaml` `ignore`). Three live design documents name battery question ids, and
   one names a question's answer files:
   - `provenance_selection_v2.md`
   - `provenance_system_collection.md`
   - `reasoning_driven_retrieval.md`

   Those passages move to their runs' notes under `docs/results/`. A check in
   `zend/examples/dependency_battery` lists every ingested path holding a battery question id,
   its wording or its expected answers, and fails the run on any hit.
2. **The prompt edit seals nothing.** `cargo test -p zend --features cuda --test seal_prefix`
   passes before any `projection.yaml` deploy.
3. **The battery teaches nothing.** Its conversations are tombstoned after every run (`sweep`) and
   never write records. Calibration runs use their own identity and are never a live reader's
   history.

## 8. Circularity

Calibration drafts and runs only from the knowledge base. The battery's questions, answer key and
results are outside it, and §7's check keeps them out of every document inside it.

A run's reasoning may well find a battery answer file. That is the codebase learned, not the
answer leaked, provided no document it reads carries the battery's own words.
