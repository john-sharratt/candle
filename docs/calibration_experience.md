# Calibration as experience: runs in rounds, proposals at every reprojection

**Status: the run is built (§2–§3.1): the lead, round caps, placements, the records, the wave
driver, the distill; and the live proposals (§4), by table and by signature. `experience-reach`
and the guards (§6) are next, then the scratch run (§5). The
genre prompts and profiles (§5.1–§5.3) are built, to deploy with the run's build (§5).**

Experience is gathered another way now, from a few hundred conversations rather than a
run a section, and used another way: `docs/conversation_experience.md`. The proposals of
§4, by table and by signature, are gone; a walk through stored conversations takes their
place inside selection. The runs of §2 and §3 stand, their phase closed.

Builds on:
- `docs/calibration_ranking.md`: stored probes, the ranking and its pace, cuts by descriptor table;
- `docs/provenance_selection_v2.md`: the three phases, and §3.1's reasoning windows;
- `docs/placed_section_layout.md` §3.2 and §3.5: the range's order, locks and evictions, residency,
  step admission;
- `docs/thinking_span_projection.md` §8.4: every turn's reasoning sealed as real KV;
- the calibration review of 2026-12-04 (`docs/results/calibration_review_2026-12-04/`).

It replaces the think-steering direction of `docs/reasoning_driven_retrieval.md`, which is parked.

This document is in the knowledge base and is calibrated like any other. It names no battery
question, no answer file and no answer, and neither may any design document (§6).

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

**What top-1 means, and only at the opening.** The opening's sections enter with the
strongest at the top, the seat beside the question and nearest the decoded tokens
(`placed_section_layout.md` §3.2). The run's section is its **lead**:
- **Placed.** At the question's first reading the lead is added to the three phases' choice
  (`choose_first_reading_files`), ahead of everything chosen. A full range makes room from its
  far end, as any entry does.
- **At the top.** After the first reading's rates seed the hit momentum
  (`Substrate::files_read_first`), the lead takes the highest momentum there, above every
  rated section's. The opening's sections enter in order of momentum, which puts it beside the
  question, the others in front of it.
- **Held through the start of the thinking.** From the opening through the first N = 128 decoded
  tokens of the thinking block, the lead stays locked in the range. The first
  steps would otherwise send it out by rates taken before the model has begun reasoning about it.
  The early reasoning window (`reasoning_widen::EARLY_REASONING`, 64 tokens) falls inside the
  hold: what it brings in enters after the lead, which stays where it is. While held:
  - its momentum folds as any section's, so it is released at the momentum the decode gave it;
  - no step counts toward its eviction.
- **Ordinary from then on.** It is neither pinned nor mandatory:
  - `FilesPin::Only` keeps its sections for good;
  - a mandatory section cannot be pushed out of a full range.

  The lead is held by neither. Once released, the decode orders it by its momentum, which moves a
  quarter of the way toward its rate each step:
  - read hard, it locks where it stands;
  - read less, it unlocks and sinks;
  - under a quarter of an even share for 64 consecutive steps, it leaves the range
    (`FilesSet::evict`), as any placed section does.

**Only the question's turn is read first.** A turn is read twice, and its knowledge base chosen,
only when a new user message opens it (`first_reading::rereads`). A tool result's turn has no
question pending and is read once, so every round after the first is an ordinary turn under
ordinary reprojection:
- the momentum, the locks and the evictions carry on from the round before;
- reasoning windows widen the knowledge base;
- step admission brings resident sections in.

The zend tool loop already works this way: only its first iteration clears the set
(`stream_turn`, `start_iteration == 0`). The lead gets no help after the opening. Once it has
left, it stays out until a next question, which a run never has, the same as any evicted
section.

Everything else runs as it does live:
- the first reading's three phases;
- the reprojections and the reasoning windows;
- thinking;
- tool calls.

A run proceeds as a series of **rounds**, and **each round is a turn**. The assistant's turn
thinks, then either:
- **calls a tool**, which ends the turn, and the tool's result is the next round's user turn; or
- **starts its response**, which ends the run. The response is never decoded past its first
  token, and is discarded.

- **Thinking is kept for the whole run.** Every turn seals its reasoning as real KV already
  (`seal_turn`, `with_thinking_split(…, false)`, `thinking_span_projection.md` §8.4), so a
  run's earlier rounds hold their reasoning as any conversation's turns do. What a run adds is
  that its own turns, reasoning included, are always placed in its projection, so each round
  reasons with all of its earlier reasoning in context.
- **A round cap per prompt.** A run that has not started its response by its cap stops, keeping
  what it recorded. Each prompt of a `calibrate:` block declares `rounds:`, 6 when it declares
  none:
  - **10** for the prompts whose answers lie hops away: the documents' `architecture` and
    `implements`, and the code's and kernels' `uses`, `calls`, `launches`, `sequence` and
    `contract` (§5.1);
  - **6** for the rest, whose answers are in or beside the section: `definitions`, `identify`,
    `concepts`, `settings` and the like.

  So a calibration record carries, per question, the name of the prompt that wrote it, written at
  the seal. A run's round count is a run rule, not a drafting one: it is in the experience marker,
  not the calibration marker, so changing a cap owes new runs and no redrafting.
- **Saved every round.** Each round's turns seal as any conversation's do. A run between rounds
  is a conversation awaiting its next user turn: nothing new is needed to hold it, resume it, or
  carry it across a restart, and a run that dies keeps every round it finished. Unlike a
  question set's calibration, a run's timeline is not marked transient: its KV is written cold so
  a restart between rounds resumes it.
  - **A round ends at its boundary.** A round that calls a tool stops once its call turn is
    sealed and committed, before the tool runs, as a worker's turn does when it moves to another
    member. The call turn's resume entry stays, and the run's next round begins by running that
    tool (§3). Every round is one submission, so a wave's rounds end together.
  - **Resumed as a run.** The run's mode — its lead and its round cap — is kept on its
    conversation (`experience_mode`) with its question's resume entry. The resume every chat
    request takes (`session::unfinished_turns`) reads it back, so a run cut off by a stop or a
    leaving member goes on capped, ending where its answer begins, and counting the rounds it
    already ran.
- **A tool read of a knowledge-base file is a placement.** A `file_read` of a file the knowledge
  base holds is answered by placing the read sections in the next round's projection, not by
  appending their text. It costs no prefill and adds no KV.
  - The tool's result turn says what was placed, in one line, so the model knows where to read
    it: "`<path>` lines *a*–*b* are in the knowledge base above."
  - The read sections enter at the top of the range, beside the question, as the lead does, but
    without its hold: from the next step they are ordered by momentum like any other.
  - A read of anything the knowledge base does not hold, a search or a command, answers with its
    text as it does live.

  The test run (§5) measures placement against a text read, since sealed K/V is read less
  reliably than fresh text.
- **Identity.** The calibration service's own. A run's conversation id names no person
  (`experience-{marker hash}-{attempt}`), so it reads as nobody, as calibration does:
  - it is in no one's conversation list, keeps no journal and is given no title;
  - its conversations are never a live reader's history;
  - the battery's identity is never used.
- **Which questions.** Only sets that are not `invented`, and only each section's best two
  questions by the ranking's forced order (`calibration_ranking.md` §3.3). Two things follow:
  - A section's runs wait for its rank. Calibration seals, the ranking pass ranks behind it, and
    each batch it ranks wakes the runs (`experience::run_wake`).
  - The `invented` grounding (`calibrate::grounding`) is computed at the seal and kept with the
    calibration (`calibration_grounding`). A calibration with no grounding kept does not run.
  - A journal's sections never run: a run reads as nobody, and nobody reads the journals.
- **One member runs a run.** A run is begun under a lease on its marker
  (`ingest_lease::share_run`), as a calibration is. Once begun, the member that wrote it goes on
  with it, each round under its conversation's claim. Between rounds a run holds no claim, and a
  run moving between members loses its knowledge base's order. Another member takes over a run
  only once it has stood still an hour: its member is gone without handing it on.
- **A failed turn deletes the run**, which is then owed again under a new attempt. A run a stop
  or a leaving member cut off is not a failure; it is resumed.

### 2.1 The record

A run writes a record at the projections that choose by the three phases: each round's opening
(the question's first reading in round 1), each reasoning window (64 decoded tokens, then every
256), and the window that ends in a tool call. The reprojections between them, every 64 tokens
or newline (`REPROJECT_EVERY_N_TOKENS`, about every 35 tokens of thinking), write none. A record
at each of them would be:
- up to 38,000 runs (two questions a section);
- about four rounds a run;
- about twenty reprojections a round.

That is some 3 million records at ~15 KB of signature each (a 64-token window at the content
gallery's ~0.23 KB a token): ~45 GB, more than the content gallery itself. At the three-phase
points it is about a dozen a run.

A record holds:
- **kind**: `thinking` for the round's opening and its reasoning windows; `tool_call` for the
  last reasoning window of a turn that ends in a tool call. Every turn's reasoning has a window
  at 64 decoded tokens, so a round that calls a tool records its call without a three-phase
  launch of its own at the call;
- **window**: the token span of the turn the window read — the question's last 64 tokens for
  the first reading, the 64 decoded tokens before a reasoning window. The record's signature is
  the turn's own for that span (`WideQSig`, every token signed as any turn's is), so no
  signature is stored twice;
- **reading**: where the reasoning stood, the sections the slot read hardest when the window was
  taken: a held lead first, then the placed sections by hit momentum, at most four. At a
  question's first reading nothing has been read, so a run's reading is its lead alone, and a
  live question's first reading has none;
- **hits**: the top N = 16 sections the three phases ranked there, each with its phase-3 score;
- **used**, per hit: whether the reasoning went on to use it, marked by the scheduler while the
  record is pending, until the turn's decode ends. A hit is used when any of these happens:
  - a decode step reads the placed section at or over the step's entry bar (`files::scope`);
  - a tool's read of a knowledge-base file places it.

  Being placed is not being used: the opening places what the first reading ranked, so a hit
  counted used for standing in the range would make every first reading's record all used.

  A record is finished at the turn's decode end and rides the turn's last projection event
  (`ProjectionEvent::experience`), which the turn's events persist with it.

`used` is the label. Without it a record says only what was similar; with it, what was needed.
A tool read is the strongest label, because it is a hop the memory missed.

Records are the run's own metadata: the projection's signature is the run timeline's signature
for that window, and its kind, hits and `used` marks ride as a projection event beside it. They
survive the distill (§3.1) with the signatures. A finished run's timeline carries the experience
marker `experience|{scheme}|{round cap}|{question's turn}|{calibration marker}` (`experience_run`);
a recalibration or a changed cap owes new runs.

A record is kept only if one of its hits was used. A projection that found nothing it used
teaches nothing, and the bound matters: the gallery holds the records' signatures (§4).

**The size.** About a dozen records a run, ~38,000 runs: ~460,000 records, ~7 GB of signatures
before the `used` filter. That is the size of the content gallery's 5.8 GB, so §4 scans the
records only where the three phases already run, and every other reprojection reads them
through a table on the host. The deploy's runs measure the real count (§5, step 2). Two more
bounds are ready if it is too large:
- one question a section rather than two;
- a cap of the strongest records a run, by their `used` hits.

## 3. Rounds across runs

All owed runs advance **one round at a time, together**, in **waves**
(`session::calibration_runs`):

1. **Round 1.** Every owed question's first turn: its first reading, its thinking, its tool call
   or its response.
2. **Round *r*.** Every unfinished run's *r*-th turn, its user turn the previous round's tool
   result. Its projections draw on the records of rounds 1 to *r*−1 exactly as live
   reprojections do (§4).

A wave is one round of every run begun here that is unfinished, and the first round of new runs,
`calibrate.run_width` at once (the scheduler's decode width), as many new runs as four widths.
The wave ends when every one of its rounds has, and the next begins. Sections are ranked over
time, so a later wave holds runs at different rounds: the wave, not the round number, is the
unit the snapshot below is taken at. With nothing owed, the runs sleep until a rank wakes them.

**The runs are a phase behind the ingest** (`calibrate::experience::phase`). No wave runs while
the member's memory is unsettled (`zend::settled`): its first ingest pass not finished, files
left to read or calibrate, calibrations owed. A run begun waits with them and takes its next
round when the phase opens; a wave already going ends as usual. A run carries the whole
knowledge base in its view, so runs decoding beside the calibration sweep take the member's
forwards from it. On BlackWorld (2026-12-17) ~41 runs held ~134k-token views, a decode forward
attended ~5.5M tokens at 400–700 ms, and a file's calibration draft took 13–20 minutes against
1–3 without them. Their sections
must be calibrated and ranked before they run in any case, so nothing a run reads is lost by
waiting.

**The phase is closed** (`experience::phase::PHASE_OPEN`): no run goes, and every other phase
goes without them. Settled behind a full calibration on BlackWorld (2026-12-19) the runs owed
~37,000 — two a grounded section — at ~140 an hour with twenty in flight: about eleven days
with the card full, while a person's turn beside them waited 13 s for its first token and
decoded at 5–10 tokens a second, every decode forward attending ~2.4M tokens of the runs'
views. It opens again once a run costs a fraction of that.

**Their progress has a bar of its own** (`experience::progress`), reported in the status as
`experience: {done, owed}` — the runs finished since the process began, and those the last wave
listed as owed less those finished since — and shown in the ingest's place once its bar is
gone. It is not counted in the ingest's backlog: a drained ingest is one whose backlog is empty,
so runs counted there would hold their own phase shut.

**A run decodes at `normal`**, the band of all calibration work — its drafts, its questions'
thinking and its seals too (`calibrate::band`). A run is a dialogue-layer conversation, and left
to its layer it would decode at the dialogue's `urgent`, the band of a person waiting: on
WhiteWorld (2026-12-15) ~18 runs decoded `urgent` with ~390k-token projections, and every
calibration draft behind them, then at `low`, crawled a layer a window until its wait gave it up.
The band is recorded on the run's conversation before the round that makes its slot.

- **Uniform work.** A round is the same shape across thousands of runs, which fills waves as
  production traffic seldom does.
- **The graph grows as it is built.** Round *r* reaches what other sections' runs found in
  earlier rounds, so a hop discovered from one section is offered to every run whose reasoning
  reaches a similar state.
- **No dependence on order.** A wave reads a **snapshot** of the records the waves before it
  stored, never what its own rounds write. A run's records do not depend on which run went
  first, and two passes over the same knowledge base are comparable. The snapshot is the
  proposals' (§4): their record table is rebuilt between waves, not as records land.
- **Not lockstep.** Runs finish at different rounds. A round is every *unfinished* run's next
  turn, and it never waits for a run that has finished.
- **Damping.** Later rounds lean on earlier records, so a section many records point to would
  draw ever more. Proposals are damped by how many records point to a section (§4), as the
  ranking sinks a page every file's questions hit (`calibration_ranking.md` §3.3).

### 3.1 Distilling a finished run

The substrate grows by the unfinished runs' own turns: the question, thinking and tool calls,
since knowledge-base reads are placements. That is roughly 1–2k tokens a round, ~20k at most a
run of 10 rounds.

**Thinking is never stripped from a run's tokens.** Every token the run decoded, its reasoning
included, stays readable, so a run can be debugged after it ends.

When a run finishes, it is **distilled** `ProvenanceOnly`, not tombstoned. Its KV is dropped,
and its signatures, projection events (the records) and tokens are kept.

`ProvenanceOnly` keeps the tokens for every timeline it distills, the question sets' calibrations
included, so any calibration can be read back as text. Only the KV chunks are dropped, and they
are the bulk of the cost: the tokens cost 4 bytes each, ~80 KB at most a run.

Each run is distilled **as it finishes**, not when the pass ends: no later round reads another
run's KV, only its records. Its KV chunks are reclaimed by ordinary maintenance, as a question
set's are today.

**Never `compact`.** A full compaction of a live substrate lost every stream on 2026-11-28, and
its cause is still open. The distill and maintenance are the path.

A run's turns replicate as any conversation's do. The deploy's runs measure the bytes (§5,
step 2); a member-local scope for runs is built only if they matter.

## 4. Live use: proposals by kind

Content ranks as today at every projection. Phase 1 locks content alone, and no experience
record is ever in the content ranking. This is §8 of `calibration_ranking.md`: calibration
questions scanned beside content outranked the content that answers.

Experience proposes in two ways, by what each costs (`files::experience_table`):

1. **By signature, where the three phases run.** At each reasoning window the window is scanned
   against the stored reasoning windows, each a case of the production scan: its turn's own
   signature cut to the record's span, listed in the scan's descriptor table (§5.3 of that
   document; no new kernel). The scan runs after the window's three phases on the
   reasoning-widen thread, its launch on the wave thread (`RemoteArena`), so it adds to the same
   off-thread work and nothing to the decode between.
   - Like is matched with like: reasoning against stored reasoning. The records of a tool call
     (`tool_call`) are reasoning too, the last window before the call, and are matched as such.
     A question's own window (`SpanPart::User`) has no live counterpart on the widen thread —
     the first reading's scan is on the prefill's critical path — and reaches the table through
     the run's lead instead.
   - A matched record votes **for its used hits, not for its own section**. The 32 best-matched
     records each give their score, split evenly over the hits their reasoning used; a section's
     sum is damped by the square root of how many records point to it.
2. **By table, at every reprojection.** The records give a table on the host: from each section
   of a record's reading to the hits that record's reasoning went on to use, counted. At each
   reprojection the slot's reading (its hardest-read sections, each by its share of their hit
   momentum) looks it up: a target scores the sum over the reading of share × count, over the
   square root of the records pointing to it. A host lookup with no launch, so it runs at every
   reprojection.

**The snapshot.** The table and its cases are folded from the turns' persisted events, each turn
once, and published whole. The runs fold at the start of every wave, so a wave reads what the
waves before it stored (§3); live conversations' records are folded at the same points, and at
least every ten minutes while no run is owed. Persistent maps make a snapshot a pointer copy.

**Who teaches.** A run's records, and a live conversation's when it works for a person. A
service's conversation works for nobody — the battery's among them — and never teaches.

Both are then handled alike:
- **Capped and scoped.** At most 16 sections are proposed. Each is filtered by the reader's scope
  exactly as selection filters, so experience never reaches a section its reader may not see.
- **Attention decides.** The proposals join the files set through `files_widen` at a momentum
  below the chosen sections'. Residency (2× the range) and step admission's shadow scans decide
  what is placed.
- **Telemetry.** A log line per proposal (`experience proposed sections`): way (signature or
  table), the reading or cases, proposed, joined, time. Per answer, the placed sections that
  entered by experience ride the decode-end event (`by_experience`), and `/placements` reports
  their count beside the point's files, so the battery attributes placements.

The reasoning windows keep their 64-then-256 cadence. The signature scan rides them, and the
table covers the reprojections between.

**Learned live.** A live tools-on conversation writes records the same way, under its own
reader's scope. The battery's identity never does.

## 5. Order of work and measuring

**The genre prompts and profiles are built** (§5.1–§5.3, `zend/src/prompts/projection.yaml`,
409b07214) and not yet deployed: they go out with the run's build, so every unit is
recalibrated once, under the new profiles, with its questions carrying their prompt names.

| Step | Builds | Ends with |
|---|---|---|
| 0 | The guards (§6) | A clean contamination check; `seal_prefix` passing |
| 1 | **All the code, then one test run.** The run: the lead section (§2: placed ahead of the choice, highest momentum, locked at the top through the first 128 thinking tokens, then ordinary), tested to open beside the question, to hold through the window, and to leave on the ordinary bar afterwards; the run's own turns always placed; tool reads as placements, with the one-line result; `rounds:` per prompt; the prompt name and the `invented` grounding in each calibration record; runs started from each section's rank; the records at the three-phase points, as projection events; the round driver with its per-round snapshot; `DistillMode::ProvenanceOnly` keeping tokens. Live proposals (§4): the signature scan on the reasoning-widen thread, the host table, telemetry. `experience-reach`. | Each part tested alone; a 20-section run end to end on a scratch substrate |
| 2 | **Deploy** the build with the genre prompts. Every unit whose profile or prompts changed is recalibrated, and each recalibrated section's best questions run as its experience. | Cost per round; bytes per unfinished run; records kept per run; `used` share; rounds used, by prompt |
| 3 | **The test run:** the light battery | Placement and recall against 12-14 |

Because the deploy recalibrates under the new profiles, every run's question carries its
prompt name, and the caps apply by prompt from the first run.

**The caps are checked by measurement.** Each prompt's rounds-used spread, read from the
deploy's runs:
- a prompt where more than a fifth of runs stop at the cap is capped too low and is raised;
- one where almost no run passes round 4 comes down.

**The measure is the light battery** (C1, one run): against 12-14's 36.7% recall and 65.0% placed
at the first answer token, a target of 75% placed, with recall read beside it. Its telemetry says
how many placements entered by experience. The genre prompts reach the live path only through
experience: live selection scans no calibration question (`calibration_ranking.md` §8), so the
new genres change placement only by the runs their questions drive. The experience share
therefore attributes the genres and the runs together.

**A diagnostic, not a gate:** `experience-reach`, a `provenance_gates` subcommand. It replays the
selection probe's dumps against the stored records and reports:
- the share of the opening's missed answer files proposed;
- fan-out at the 50th and 95th percentile;
- precision, by category.

### 5.1 The question genres

Calibration asks about a name almost only by stating it: every code, kernel and config prompt
requires a question to name, exactly as written, what it asks about. Three genres of question
are therefore nearly absent from calibration (`docs/results/calibration_genres_2026-12-14/`):
- the reverse lookup, a thing described and its name asked for;
- a path through several files asked by its steps;
- a convention kept in step by code with no call between it.

A fourth genre is present but thin: a calling file seldom names what it calls.

These prompts add the genres. They are **genres only**: a prompt describes a shape of question,
its examples use invented names, never this repository's, and no prompt is worded from a test
question (§6).

| Genre | Shape | Profiles and budget | Rounds |
|---|---|---|---|
| `identify` (new) | Describe a function, type, constant or setting the section defines by what it does or the role it plays, **never naming it**, and ask what it is called or which one does it. Some ask for two or three names along one path. | code and kernels: 1 per 1,000 tokens, ≤8; config ≤6; docs 1 per 1,200, ≤6; tests ≤4 (a behaviour → its test); every other profile its own (§5.3) | 6 |
| `sequence` (new) | When an event the file handles happens: which step here runs, what it hands on, what runs or wakes next. The steps are described by their roles; the names are asked for. | code: 1 per 1,500 tokens, ≤4 | 10 |
| `contract` (new, replaces `assumptions`) | A convention the file shares with code it never calls (another language, another crate, an unrelated writer): named where the file names it and the rest asked for, or described and each side's name asked for. | code and kernels: 1 per 2,000 tokens, ≤5 | 10 |
| `calls` (widened) | Unchanged in shape: what the file uses from elsewhere, and which files call or use it. | code: 1 per 600 tokens, ≤12 (from 1 per 1,000, ≤8) | 10 |

The genres with the widest gap get the most: `identify` (a described thing, its name asked)
and `calls` (a caller naming what it uses) most of all, then `sequence` and `contract`.

The code profile's budgets for these, and for everything else it asks, are set together in
§5.2, within the 64 a calibration holds. The documents' `implements` widens to 1 per 1,200
tokens, ≤10, and their `concepts` and `architecture` narrow to ≤12 to pay for `identify` and
`contrast`.

A changed profile owes a new calibration to its own units alone (`calibrate::spec::marker`).
Changing the code profile recalibrates every code section, so it deploys with the run's build
and the recalibration and the runs are one pass (§5, step 2).

The genres are deployed on this evidence and the audit's reasoning (§5.2). Their use is read
afterwards: by the light battery, and by the rounds each prompt's runs need (§2).

### 5.2 The genre audit

Every genre of question a developer asks about a codebase, worked out from what a question can
be about and how it refers to it, not from any test set. Each genre is set against the prompts
that ask it today, with §5.1's added. A question can be about:
- a **thing** (a function, type, constant, setting, term);
- a **relation** between things;
- a **process** over time;
- a **property** (a value, a cost, a guarantee);
- a **reason**;
- a **task** the reader wants to do.

It refers to its subject either **by name** or **by description**. Calibration has asked almost
only by name; every genre below is asked both ways where the subject has a name.

| # | Genre | Example shape (invented names) | Asked today by | Status |
|---|---|---|---|---|
| 1 | Identity | "what does `pack_rows` return?" | `definitions`, `settings`, `concepts` | covered |
| 2 | Reverse identity | "which function turns a header into a row count?" | `identify` (§5.1) | added |
| 3 | Location | "where is `pack_rows` defined?" | `definitions` | covered |
| 4 | Callers and users | "what calls `pack_rows`?" | `uses`, `calls` (widened) | covered |
| 5 | Dependencies | "what does `pack_rows` rely on?" | `uses` | covered |
| 6 | Process across files | "when a batch is flushed, which step writes it and what wakes next?" | `sequence` (§5.1) | added |
| 7 | Shared conventions | "which other code must agree with this file's record layout?" | `contract` (§5.1) | added |
| 8 | Lifecycle and state | "what states can a slot be in, and what moves it from held to free?" | `behaviour` | added (was a gap) |
| 9 | Failure paths | "what happens when the queue is full or a read times out?" | `behaviour`; `messages` from an exact message text | added (was a gap) |
| 10 | Concurrency and ownership | "which thread runs the flush, and what guards the shared table?" | `behaviour` | added (was a gap) |
| 11 | Decision rules | "how does it choose which entry to evict?" | `behaviour` | added (was a gap) |
| 12 | Limits and values | "how many rows can a batch hold, and what bounds it?" | `behaviour` | added (was a gap) |
| 13 | Extension | "where would a new record kind be added, and what else must change?" | `tasks` | added (was a gap) |
| 14 | Symptom to cause | "if a flush leaves rows missing, where in here could that start?" | `tasks` | added (was a gap) |
| 15 | Contrast | "what is the difference between `pack_rows` and `pack_rows_into`?" | `tasks`; docs' `contrast` | added (was a gap) |
| 16 | Enumeration | "which kinds of record does this handle, all of them?" | `tasks` | added (was a gap) |
| 17 | Entry point | "which route or command ends up here?" | `sequence`, from the outside trigger | covered |
| 18 | Tested by, asked from the code | "which tests cover `pack_rows`?" | `tasks`; the `tests` profile from the test's side | added (was a gap) |
| 19 | Cost | "what dominates the time or memory of a flush?" | `tasks`; kernels' `tasks` | added (was a gap) |
| 20 | Rationale | "why is it built this way?" | `purpose`, docs' `architecture` | covered |
| 21 | Data shape and units | "what units and shape does the offset field carry?" | `definitions` (fields) | covered |
| 22 | Access and scope | "who may call this, and what is checked first?" | none | folded into 9 and 10 |

**Not asked, on purpose:**
- **History** ("when did this change, and why"): a section's text holds no history.
- **Opinion** ("is this well written"): no section answers it.
- **Hypotheticals past the file** ("if this were rewritten, which file would…"): the docs profile
  already forbids them, because drafts invent the answer.
- **Counts over the whole repository** ("how many files use X"): no section answers them.

**The added prompts.** A prompt's count is one question per `per_tokens` of the section,
rounded up, then held to `min..max` (`calibrate::count`). So **every prompt costs at least one
question per section**, `min: 0` or not; "write none if it shows none" saves only what the draft
leaves out. The cost of a genre is therefore the number of prompts that ask it. The gaps are
gathered into two prompts, one per section and one per file:

| Prompt | Genres | Per | Profiles and budget | Rounds |
|---|---|---|---|---|
| `behaviour` | 8, 9, 10, 11, 12, with 22's checks and guards | section | code: 1 per 2,500 tokens, ≤4 | 10 |
| `tasks` | 13, 14, 15, 16, 18, 19 | file | code ≤4; kernels ≤4 (launch shape and tiling, a new variant, wrong or slow results); manifest ≤3; config ≤3 and data ≤3 (a value missing or wrong, a new entry) | 10 |

Elsewhere the genres sit in prompts each profile already asks: tests' `purpose` asks what a
failure means, schema's `purpose` how a definition differs from its neighbours, reference's
`relations` which entries share a property, and documents gain `contrast`.

**The code profile within the 64:**

| Kind | Prompts, at most | Total |
|---|---|---:|
| Per section | definitions 12 (1 per 800 tokens), identify 8 (1,000), uses 6 (1,500), calls 12 (600), sequence 4 (1,500), behaviour 4 (2,500), messages 4 (3,000), contract 5 (2,000) | 55 |
| Per file | tasks 4 (4,000), purpose 4 (4,000) | 8 |
| Spare | | 1 |

`definitions` (from 1 per 600 tokens, ≤14) and `uses` (from 1 per 800, ≤10) narrow, and
`purpose` (from 1 per 3,000, 2 to 6) shares its file with `tasks`. A typical section of ~1,150
tokens is asked 11 questions where it was asked 8, and a larger one more, the new genres
growing with it.

**The cost, modelled on BlackWorld's calibrations (2026-12-14).** Each section's count under the
old and the new rules, with its tokens estimated from its line span. At 14 tokens a line the old
rules give 212,000 questions against the 224,000 actually held. Guides and journals keep the
guidance prompt and are not counted.

| Profile (old → new) | Sections | Old | New | Change |
|---|---:|---:|---:|---:|
| code | 13,893 | 174,890 | 254,619 | +46% |
| tests | 1,513 | 11,132 | 13,695 | +23% |
| docs | 978 | 8,233 | 11,521 | +40% |
| docs → conversation | 954 | 4,770 | 4,770 | 0% |
| kernels | 938 | 7,664 | 10,148 | +32% |
| docs → reference | 312 | 1,567 | 1,571 | 0% |
| config → schema | 171 | 1,480 | 1,875 | +27% |
| default → web | 128 | 1,034 | 979 | −5% |
| config, manifest, data, scripts | 233 | 1,481 | 1,769 | +19% |
| **All** | **19,120** | **212,251** | **300,947** | **+42%** |

About two fifths more questions buy the three genres calibration lacked, more of the callers it
asked too thinly, the gaps the audit found, and profiles that fit 1,500 files asked another
kind's questions. A question costs its
draft line, its thinking decode, its ranking (~1 ms, `calibration_ranking.md` §4) and its
signature on disk (~23 KB). Live selection scans no calibration question, so more questions add
nothing to the live path; what reaches it is the records their runs keep (§2.1, §4).


### 5.3 Genres by file type

A profile is chosen by path, the first whose rule matches. The knowledge base on BlackWorld
(2026-12-14) shows several kinds of file asked another kind's questions:
- **imported AI conversations** (954 files) are asked a design document's architecture questions;
- **domain knowledge-base entries** (311) are asked what their implications are for modules that
  rely on them;
- **tool and API definitions** (161) are asked their fields, but never which definition does a
  described thing;
- **web pages and stylesheets** (73) fall to the generic profile, whose three prompts assume
  code;
- **world and map data** is asked a setting's value, never how its entries relate.

Each kind gets a profile of its own, and the generic profile is widened for what is left.

**The profiles, in match order.** Patterns are illustrative; the schema holds the exact regexes.
Files are counted from BlackWorld's calibrations, the guides and journals the drawing groups
take left out.

| Profile | Takes | Files today | Genres asked |
|---|---|---:|---|
| `manifest` | package and build manifests: today's list, plus `Dockerfile`, `Justfile`, `*.nix`, `BUILD`/`*.bazel`, `meson.build` | 83 | dependencies, dependents; per file **tasks** (which dependency provides a described capability, what breaks the build, adding a dependency or feature) and purpose |
| `tests` | test files, as today | 580 | verifies, covers; **identify** (a described behaviour → the test that checks it); purpose, which also asks what a failure there means |
| `kernels` | `.cu`, `.cuh`, `.metal`, `.wgsl`, plus shaders: `.glsl`, `.hlsl`, `.vert`, `.frag`, `.comp` | 481 | kernels, launches; **identify**, **contract** (layouts shared with host code); per file **tasks** (launch shape and tiling, a new variant, wrong or slow results) and purpose |
| `scripts` | shell and batch scripts, as today | 12 | commands, outputs; per file **identify** (the command or step that does a described job, the order of its steps, what makes it fail) and purpose |
| `code` | source: today's list, plus `.vue`, `.svelte`, `.scala`, `.dart`, `.ex`, `.exs`, `.erl`, `.hs`, `.ml`, `.fs`, `.r`, `.jl`, `.nim`, `.clj`, `.groovy`, `.pl`, `.pm` | 7,813 | §5.2's allocation |
| `conversation` (new) | imported conversations and transcripts: `journals/imports/`, `transcripts/` | 954 | **decisions** (what was settled, over what, the cause found), **attempts** (what was tried and why it failed), **identify** (a described problem, fix or idea → its name); per file **sequence** (how the work went) and **problem** (what was being solved, what came of it) |
| `reference` (new) | domain knowledge entries: `kb/`, `knowledge/`, `cards/`, `wiki/`, `glossary` | 311 | **facts** (an entry's attributes), **identify** (a description → the entry), **relations** (entries sharing a property, referring to each other, differing); per file **purpose** (what the collection is for) |
| `schema` (new) | definitions and schemas: `definitions/`, `*.proto`, `*.graphql`, `*.schema.json`, `openapi*`, `*.avsc` | 162 | **fields** (parameters, types, constraints, defaults), **identify** (which definition does a described thing), **readers** (what implements, serves or calls it), **failure** (what input is refused, and how); per file **purpose**, which also asks how it differs from its neighbours |
| `web` (new) | markup, styles and page templates: `.html`, `.htm`, `.css`, `.scss`, `.sass`, `.less`, `.hbs`, `.j2`, `.ejs`, `.liquid`, `.njk` | 73 | **elements** (elements, ids, classes, selectors, variables: what they hold, show or style), **identify** (a described part or style → its selector or id), **contract** (ids, classes and data attributes shared with scripts, and what serves or binds it); per file **purpose** |
| `data` (new) | data files: `.csv`, `.tsv`, `.jsonl`, `.ndjson` anywhere; `.yaml`, `.json` and `.toml` under `maps/`, `data/`, `levels/`, `worlds/`, `assets/`, `content/`, `fixtures/` | 25 | **entries** (what an entry holds), **identify** (which entry has described values), **relations** (entries and files it refers to, what loads it); per file **tasks** (adding an entry, what breaks when one is wrong) and **purpose** |
| `config` | configuration, as today, after `schema` and `data` take theirs | 63 | settings, readers; **identify** (which setting controls a described behaviour); per file **tasks** (a value missing or wrong, adding a setting) and purpose |
| `docs` | prose, after `conversation` and `reference` take theirs | 516 | concepts, implements, architecture; **identify** (a described rule or term → its name), **contrast** (two rules or terms) |
| default | everything else | — | below |

The journals and guides the drawing groups take keep the guidance prompt (`calibrate.guidance`)
whatever their type; they are not in these counts.

**The generic profile.** Every genre in it is asked of any file, without assuming the file is
code, and each is written fewer or none where the file shows none:

| Prompt | Asks | Per | Budget |
|---|---|---|---|
| `definitions` | what a name, term, key or element the file holds is or does | section | 1 per 600 tokens, ≤10 |
| `identify` | a thing in the file described by its role, its name asked for | section | ≤8 |
| `structure` | what parts the file has, how they are arranged, what each holds | section | ≤6 |
| `relations` | what reads, loads, serves or refers to this file, and what it refers to | section | ≤8 |
| `failure` | what breaks or changes when part of it is missing or wrong | section | ≤4 |
| `contrast` | the difference between two similar things it holds | file | ≤3 |
| `extend` | how another entry, part or case of the kind it holds is added | file | ≤3 |
| `purpose` | what it is for, and when someone reads or changes it | file | ≤4 |

That makes 46, from today's three prompts and 36. Every new profile's caps stay within 64.

Moving a file to a new profile changes its calibration marker, so these files are recalibrated
in the same pass as §5.1's code profile (§5, step 2).

## 6. Guards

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

## 7. Circularity

Calibration drafts and runs only from the knowledge base. The battery's questions, answer key and
results are outside it, and §6's check keeps them out of every document inside it.

A run's reasoning may well find a battery answer file. That is the codebase learned, not the
answer leaked, provided no document it reads carries the battery's own words.
