# The journal

A character's conversation keeps its last 32 completed exchanges and the
perception window keeps 64 turns. Whatever falls off either is gone from the
character's own line of thought, and what stays is read back at face value —
including a claim the character made once, never checked, and has been
re-reading ever since (a "fabricator 5 lost" that persisted fourteen minutes
across thirteen of the thirty-two exchanges). The journal gives a character
something longer than the tail and more careful than the tail: a short, dated,
checked record of what it saw, heard, did and left open, written off the main
line and read back in the system prompt.

This document is authoritative over the code in `journal-core/src/` and
`npcd/src/engine/journal/`. The journal's logic is the `journal-core` crate,
which zend's coding sessions keep their journals with too
(`docs/zend_journal.md`); npcd supplies what is the character's.

| File | Concern |
|---|---|
| `journal-core/src/entry.rs` | `Entry`, `Claim`, `Kind`, `Item`; the prose an entry renders to |
| `journal-core/src/verify.rs` | the server's half: citation check, kind, perishability, typed-claim check, open-item rules |
| `journal-core/src/tools.rs` | the `journal_write` call and the grammar it is held to; reading an answer back |
| `journal-core/src/repeats.rs` | what the journal already says, dropped before a keep |
| `journal-core/src/ask.rs` | the question a stretch is put as |
| `journal-core/src/workflow.rs` | `run`: the write, the check, the keep, against a `Desk` |
| `journal-core/src/journal.rs` | `Journal`: entries, open items, coverage, ids |
| `journal-core/src/section.rs` | the journal as the sections of a system prompt, and the metadata record a restart rebuilds from |
| `journal-core/src/record.rs` | what each draft did, and the API's view |
| `journal-core/src/style.rs` | `Style`: the wording an entry renders in |
| `npcd/.../style.rs` | the world calendar and the character's voice |
| `npcd/.../origin.rs` | a window turn as a stretch holds it, and what a claim citing it rests on |
| `npcd/.../state.rs` | per-character `JournalState`: the window cadence and the stranded turns, around a `Journal` |
| `npcd/.../desk.rs` | `EngineDesk`: the question put to the live conversation and the real keep |
| `npcd/.../section.rs` | `META_OF`: which conversation holds a character's journal |
| `npcd/.../closing.rs` | `closing_entry`: the entry that closes a mission's chapter |
| `npcd/.../text.rs` | the turns behind each entry, kept in the substrate for the character's `journal_read` and `journal_grep` |
| `npcd/.../shelf.rs` | the journal those tools reach: the character's own |
| `npcd/.../world.rs` | `Snapshot`: what the sim can say about a claim |

The question of whether a stretch needs an entry at all is not here: it is the
guardian's `journal` module (`guardian/modules/journal.rs`,
`docs/npcd_guardian.md`), one of the background questions it puts to a character.

## 1. Shape

A journal is a sequence of **entries**. An entry covers a span of the character's
window — `from_turn ..= to_turn`, and the world instants they fall at — and holds:

| Field | What it holds |
|---|---|
| `claims` | one flat list; each claim is text, citations and a server-derived `kind` |
| `intend` | what the character means to do next, at most `MAX_INTEND` (3) lines |
| `opened` | items left unresolved, each with an id the server assigns |
| `resolved` | ids of earlier open items this entry settled |

A claim has four kinds, and the **kind is not written by the model**:

| `Kind` | Meaning | Rendered under |
|---|---|---|
| `Observed` | a tool result or a world event the character itself received | `Saw:` |
| `Heard` | somebody else said so — a peer, the narrator, the operator | `Heard:` |
| `Did` | the character's own act, recorded: a fact about what it did, not about the world | `Did:` |
| `Inferred` | nothing in the world supports it; the character concluded it | `Concluded, not seen or heard:` |

The list is flat in storage and **grouped on render** (`Entry::render`), so the
character reads an entry sorted by how each thing came to be known.

### 1.1 What the model supplies, and nothing else

The model supplies claim text, citations, optional intentions and open items with
a `relates` link. It never supplies the `kind`, never grades its own certainty,
and has no `unsure` option: the journal is deterministic.

* **Citations** are an enum over the turn ids of the covered span, compiled per
  call into the tool's grammar. A turn that is not citable
  (`window::Origin::citable()` — ambient idle lines, `nudge`, `reachable`,
  `heartbeat`, `sleep`, `wake`, the character's own `reflect`) is not in the enum,
  and a citation to one that slipped through is refused (`NotCitable`).
* **`cite` is one enum and `also_cite` a second**, not a list. The grammar guides
  an object inside an array and one array level; an array inside an array element
  decodes unconstrained, so a list of citations would be the one place the
  model writes freely.
* **`relates`** on an open item is `new`, `restates N` or `resolves N`, an enum
  over the live open-item ids.

### 1.2 What the server derives

* **`kind`**: read off the cited turns' `Origin`, never off wording. An event
  tagged `speech`, `message`, `announcement` or `operator` is `Heard`; any other
  event, and an act that is a body answer (a `scan`, say), is `Observed`; any other
  act of the character's is `Did`. A claim with several citations takes the
  strongest support (`Observed` over `Heard` over `Did`); a claim citing nothing
  the world gave is `Inferred`. The model cannot promote a rumour to an
  observation by calling it one.
* **`perishable`**: true for every kind except `Did`. What the character did does
  not stop having been done; anything else about the world may stop being so
  without the character noticing. A perishable line renders with `(re-check)`.
* **Typed claims** `{subject, attribute, value}` are checked at commit against
  what the world reads now (§4), compared without regard to case, with `yes` and
  `no` read as `true` and `false`. A match is kept. A mismatch is replaced by what
  the world says and marked `corrected`. A claim the world cannot answer (`None`)
  is demoted to prose. Only a claim that is itself one such fact is asked to
  carry `typed`.
* **Dedup**: typed facts are unique per `(subject, attribute)`; the newest claim
  keeps the fact. An older claim is `superseded`: it stays as prose without its
  `typed`, unless it was only the fact — a correction's text — when it goes.
* **Open items**: `restates` and `resolves` must name an item that is open, and an
  item may not be both in one entry. At most `MAX_OPEN` (6) items are open; past
  that the oldest is dropped.
* **Limits**: at most `MAX_CLAIMS` (12) claims and `MAX_INTEND` (3) intentions.
  An entry with nothing in it is refused (`Empty`). The grammar holds `claims` to
  at least `tools::claim_floor` — one per two citable turns, from one to
  `CLAIM_FLOOR_MAX` (6) — because a writer decoded greedily closes the list
  after its first claim whatever the question asks.

Every verdict (kept, corrected, demoted, superseded, refused) is reported on the
`Outcome`. The same output against the same span, open items and world always
draws the same verdict; nothing promises bit-identical replay of the model.

## 2. Drafting

Drafting runs **on an ephemeral fork of the character's own live conversation**
(`Minds::ask_under`, through `UnsealedAsker::ask`), projected under
`AskScope::Conversation`: the character's system prompt with its journal, and its
own turns, and from other layers only the working-set members it was served
(`projection::Schema::focus`). What its turns retrieved from elsewhere is left out,
so the entry is written from what the character lived and not from material it
only had beside it, and the fork carries fewer tokens. The prefix it shares with
the live slot is borrowed, so the stretch is already in the KV cache and a
question costs only its own tokens. There is no drafting conversation: nothing is
opened, nothing is tombstoned, and no stance or tool selection is swapped. Neither
the question nor its answer is written back to the live conversation; the entry
reaches the character only through the journal section collection once it has
been kept (§6).

The guardian starts drafts. On each scan the `journal` module sees whether a
stretch is due (`JournalState::waiting`), and `Runtime::draft_journal` begins and
spawns the draft. Nothing is asked first: whether the stretch is worth an entry is
decided inside the draft, by the same answer that would write it (§3). The manual
route (§7) starts a draft the same way.

The draft's question is put under a stencilled one-call grammar. The turn opens
inside the grammar, so a reasoning block is unrepresentable and the answer is
exactly one call. The grammar depends on the stretch (its `cite` enum holds that
stretch's turns), so it is compiled the first time the write is asked and reused
for the rest of the draft.

A draft:

* is **single-flight per character** — `JournalState::pending` is set by `begin`
  and a second trigger while one is running is not given a span;
* cannot reach the world: neither `journal_write` nor `journal_skip` is in the act
  catalog, `act::parse` never accepts them on a live turn, and their calls exist
  only as an answer grammar;
* **holds the character's conversation lock for each decode**, as the guardian
  does, so a draft is put between the character's turns and never inside one. The
  character can wait on a draft for the length of one decode; the draft takes the
  journal state's lock only to read it and to record how it ended, never across a
  question to the model;
* is told the stretch in the write question as numbered text, because a claim cites
  a turn by number and the live history is not numbered. The live history is the
  provenance-selected history, so it is not exactly the span; the write question's
  numbering is what a citation is checked against.

The drafts' queries are not distinguished from the character's own in the pulse.

## 3. The workflow

`workflow::run(desk, state, span, world) -> (Outcome, Timing)`. Plain Rust; each
model decision is a closed question held to a grammar. It is written against the
`Desk` trait (`write`, `keep`), so the whole workflow runs in tests against a
script and `EngineDesk` is only plumbing. The workflow is `journal_core`'s and
zend runs the same one (`docs/zend_journal.md`).

**Step 0.** A span with no citable turns is a mechanical `Nothing`; the model is
not asked.

**Step 1 — write or skip, in one answer.** The question carries the numbered
stretch and describes `journal_write` part by part (the call is not shown anywhere
else). Once the journal holds an entry, it also offers `journal_skip` with a
required one-sentence `reason`, for a stretch that adds nothing to what the
journal — in the system prompt — already says. The answer is held to the
per-draft `tools::draft_specs` grammar: exactly one call, of either. At most
`MAX_ROUNDS` (4) answers, every round offering the same calls.

* An empty journal is not offered the skip: there is nothing to weigh the stretch
  against, and a `journal_skip` written anyway is refused by name.
* A skip is final for its stretch: `covered_to` moves to the end of the span, so
  the next draft is about what has happened since. Its reason is kept, as
  `Outcome::Nothing { why }` and the draft record's `detail`.
* Deciding in the write's own answer means the character decides with the
  stretch numbered in front of it, and a stretch worth writing costs one answer,
  not a question and then an answer.
* `journal_write` is the entry, verified per §1. **Write is terminal**: a write
  that passes is kept and the draft ends; the model is never asked whether it is
  finished.
* A write that is refused, or a decode that does not read, is asked again with the
  previous answer and the refusal reason appended, because each question is put
  afresh and the character otherwise would not know what to change. A refused
  write may still be answered with a skip.

**Outcome.** `Wrote{entry, notes, rounds}`, `Nothing{why}`, or `Abandoned(Abandon)`
where `Abandon` is `Asking` (the model could not be asked), `Refused` (refused
until the rounds ran out) or `Keeping` (it passed and could not be kept).
Abandoning leaves `covered_to` unchanged, so the next trigger drafts the same
turns again. `abandon()` is idempotent, so a dropped future that never reached the
end of `run` is settled by the runtime's own `settle` and cannot leave `pending`
set.

**Timing.** `run` also returns `Timing{write_ms}`: the time on every answer,
refused ones included. The draft record carries it beside `took_ms`.

## 4. What the world can say

Typed claims are verified against a `World`, answering
`read(subject, attribute) -> Option<String>`. The runtime supplies a `Snapshot`
(`world.rs`) taken from the sim **before** the draft starts, so the draft reads a
still picture however long it takes and the world's lock is never held across a
decode. A subject or attribute it does not hold reads as `None`.

What the snapshot holds is the tower and its stock only:

| Subject | Attribute |
|---|---|
| `tower` | `posture`, `depth`, `shields`, `energy_per_minute`; `besieging` only while there is a siege; `minutes_of_energy` only when the energy runs out |
| `stockpile` | one attribute per resource, zeros included |

It does not read `Sim::reading` (the station readings) or the ledger. A claim
about anything else stays prose. Widening the snapshot is the way to put more of
the world under the check.

## 5. State

Per character, on the `Inbox` beside the window and the day
(`JournalState`, `state.rs`):

| Field | Meaning |
|---|---|
| `entries` | every entry held, in journal order: today's steps and the day, week, month and year entries they have folded into (§5.2); the ones the prompt carries |
| `next_entry`, `next_item` | id counters; `written()` is `next_entry - 1`, every entry ever kept, including those folded or forgotten |
| `open` | live unresolved items, at most `MAX_OPEN` (6) |
| `covered_to` | the last window turn id settled by a kept entry or a skip; an abandoned draft leaves it |
| `looked_to` | the last turn id a draft in flight was handed; set by `begin` |
| `pending` | single-flight flag |

The substrate is authoritative: the record in the metadata of the character's
conversation, its trunk (§6; `docs/fork_and_merge.md` §11.3), is what the in-memory state is rebuilt from (`Minds::restore_journal`,
`JournalState::restore`) when a character's loop first runs with an engine.
**`restore` resets `covered_to` to 0**: the entries remember which window turns
they covered, but the window's turn ids restart at 1 on every run of the daemon,
so an old run's ids would otherwise point past the end of the new window and
nothing would be drafted until the ids caught up.

### 5.1 Cadence

A stretch is waiting (`JournalState::waiting`, read by the guardian's scan) when
either holds:

* `EVERY_TURNS` (16) turns have landed since `looked_to`, the newest turn the
  last draft was handed;
* the window is within `EVICTION_MARGIN` (4) turns of full and its oldest turn is
  one no draft has been handed yet, so a turn is not lost before it was looked at.

Neither holds while a draft is pending. The first draft of a run waits
`EVERY_TURNS + npc_id % EVERY_TURNS` turns, so the cast does not draft in the
same tick.

A draft's span is every turn after `covered_to`, not after `looked_to`. A skip
moves `covered_to` past the stretch; an abandoned draft leaves it behind, is
not retried until new turns land, and the next span is then the longer stretch
that includes the one not written.

**Day rollover.** `Scheduler::roll_day` strands the unwritten turns
(`JournalState::strand`) **before** it clears the window, so a day's last stretch
is still waiting afterwards and the guardian drafts it like any other.

**Chapters: a closing entry with each mission.** A mission closed — reported,
rejected or called off — turns the body's chapter (`Missions::chapter`, kept with
the missions). The character's conversation is its trunk, which rolls with
neither the day nor the chapter (`npcd/src/engine/mind/trunk.rs`), and the
window is not cleared, so the closing stretch is still journaled. Before the
next turn's persona is built, `Runtime::close_chapter` keeps a **closing entry**
written by the engine from the mission's record (`journal::closing`): what was
asked, the document, how it was reported and the year it was worked in, as `Did:`
lines. It is kept beside any draft in flight (`Scheduler::journal_close_chapter`,
`Journal::keep_closing`), and the same lines with nothing cut are filed behind it
for `journal_read` and `journal_grep` (`Runtime::keep_behind`), since it covers no
turns. A mission that the character's world keeps has no such entry: the character notes
its end itself (`docs/world_workspace.md` §3). The journal is then what marks the work as done in a
conversation that goes on. A conversation that ran for
hours had Makers telling each other there was nothing left to report, and every
turn re-read it; the chapter ends with the work.

### 5.2 Folding on the world's calendar

The journal stays short by folding, not forgetting (`journal_core::period`,
`fold`, `folding`; the design is `docs/zend_journal.md` §4.2). After each draft,
`Minds::fold_journal` folds every period of the character's world calendar that
is over, taking the newest turn the draft covered as now: a world day's steps
into a **day** entry, a week's days (Monday to Sunday) into a **week**, a
month's weeks into a **month**, a year's months into a **year**. The character
writes each fold itself — one `journal_fold` call, a one-line `summary` and a
detailed `digest` — and the entries folded leave the journal and their sections
the conversation. A skip runs on only over a step, so after a fold a skipped
stretch is only covered. The turns behind each entry are kept in the substrate
for the character's `journal_read` and `journal_grep` (`journal/text.rs`, filed
by `EngineDesk::keep`), and the text of the entries a fold took goes once the
journal no longer holds them.

**Nothing is kept twice** (`journal::repeats`). Between the check and the keep, a
claim or intention that nearly repeats one held in the journal or earlier in the
same entry (≥ 70% of their distinct words shared), or a new open item that repeats
one still open, is dropped; an entry with nothing left is not kept and covers its
stretch as a skip would. The same "Did: I have written the draft" had been
kept entry after entry and read back four times a turn.

## 6. Persistence and injection

The journal is a **section collection of the character's own conversation**,
built the way the mission is. `projection.yaml` declares `journal_intro` (the
framing: this is your own record of an earlier time), a `journal` collection
(`always_visible`, `sections: []`) and `journal_none` (`depends_on_absent` on the
collection), so a character with no entries reads "journal is empty". At install
(`identity::install`) the collection gets a Named selector and no member of its
own; `carry_journal` pins exactly the journal sections that have sealed. A turn
does not wait for a section to seal: a new entry joins the prompt from the first
turn after it has, and until then the turns it was written from are still in the
window. While nothing has sealed, `journal_none` shows.

* **One section per entry** (`journal/<id>`) the journal holds, and one for the
  open items (`journal/close`), which closes the journal. They are
  a **chain**: each is sealed after the ones before it — attending to them, its
  recurrence running on from the state they leave — so read in order it is
  computed as it is read (`docs/deltanet_state_persistence.md` §11a.3b-i). A new
  entry reseals itself and the closing section; a fold reseals what follows the
  place it took; a turn pins only the chain's sealed beginning.
  `Minds::prepare` reconciles them before each turn through the same `Carried`
  reconcile the mission uses (`candle-conversation/src/conversation/carried.rs`): what the prompt wants and is not
  yet held is submitted and sealed; a section the prompt no longer wants is
  removed (`remove_section_named`). The entries a fold took are therefore removed
  from the conversation, and the prompt names them so a reconcile that did not
  see them go sweeps them too.
* **Sections are the conversation's.** They are sealed and persisted with it and
  released when it is tombstoned (`tombstone_timeline`), so a journal is gone
  exactly when its conversation is. The trunk does not roll with the day, so
  the sections stay where they sealed; when a change of frame opens the trunk's
  next generation (`Minds::open_conversation`), `prepare` reconciles the journal
  into it on its first turn.
* **Sealed KV cannot be re-rendered at gather time**, so time is absolute, never
  "twenty minutes ago". The journal is one running list dated where the date
  moves (`Entry::when`): `14 Jun 2187, 14:00` above the first entry and above one
  starting a new day, `15:00` above one starting a new hour. Each entry is
  `Entry N` and its claims in the order the turns they cite happened, each
  labelled with how it was known. The open-items section always closes the
  journal — "nothing" when nothing is open — with a line saying the journal ends
  there. The date is the world's own
  calendar, year offset included (`clock::WorldTime`), so a world set 217 years
  ahead stamps 2187, not 1970. Anything marked `(re-check)` may have
  changed, and a line under "Concluded, not seen or heard" was worked out, not
  witnessed.
* **Keeping an entry** (`Minds::keep_journal`, the `Desk`'s keep) reconciles the
  live conversation without waiting for a seal and then writes the record. A
  failure ends the draft `Abandon::Keeping` and the entry is not kept.

### 6.1 The record a restart rebuilds from

A submitted section's text cannot be read back from the substrate, so the same
entries are kept as JSON in the conversation's metadata: `journal.of`
(the character's id) and `journal.kept` (entries, open items, `next_item`,
`covered_to`). A draft that ends with nothing to keep writes it too, through the
`Desk`'s keep, so the coverage a skip moved is in the record; npcd restores
`covered_to` as 0 regardless, its window's ids starting afresh each run.
`Minds::record_journal` rewrites it when it changed. The record lives in the
conversation's metadata, so tombstoning the conversation drops it.

On first run with an engine, `Minds::restore_journal` finds the conversations
with `journal.of = <npc id>` (tombstoned ones are excluded), takes the newest
record and rebuilds `JournalState`. A rejoin reuses the same conversation and
resubmits the same names and text, which restores the sealed streams without
prefilling them again.

### 6.2 Private

A character's journal sections are in its own conversation and no other's; there
is no cross-character scope to get wrong.

### 6.3 `--forget-journal`

`npcd --forget-journal` empties the record (`journal.kept`) of every conversation
holding a character's journal at load (`Minds::forget_journal`) and logs the
count. The conversation is not tombstoned, so sections already sealed in it stay
until it is, but nothing selects them once the journal is empty. Without the flag a
journal is never discarded.

## 7. Observability

`Census` (the scheduler's per-tick view, read by the pulse and the console)
carries `journal_written` (`written()`), `journal_open` (open items) and
`journal_drafting` (`pending`). A kept entry logs
`npc <id>: journal entry <n> kept in <t> after <r> round(s)…`; an abandoned draft
logs why.

Two routes, both `user` with the ownership check (the GET also takes `?all=true`
for an admin), expose a character's journal; a third shows its system prompt:

- `GET /v1/npc/:nid/journal` returns `written`, `in_prompt` (the
  entry ids the next prompt carries), `covered_to`, `looked_to`, `drafting`,
  `open` (the open items), `entries` (each entry's stored
  form plus its `span` and the `text` it reads as in the prompt) and `drafts`.
  503 `not_awake` for a character not in the scheduler. An admin may add
  `?all=true` to read a journal they do not own, as `/v1/pulse?all=true` does;
  for anyone else the flag changes nothing and the ownership check applies.
  404 `npc_not_found` for an id that is not a living character.
- `POST /v1/npc/:nid/journal/draft` drafts now, over every turn after
  `covered_to`. 202 with `{from_turn, to_turn, turns}`; the outcome appears in
  `drafts`. 409 `nothing_to_draft` while a draft is running or when nothing is new.
- `DELETE /v1/npc/:nid/journal/:eid` forgets one entry (owner only). The entry
  leaves the journal state, its section is removed from the character's
  conversation, and the metadata record a restart rebuilds from is rewritten
  without it. Entry ids are not reused and open items are kept. Answers the
  journal as it now reads; 404 `no_such_entry` when the entry is not one of those
  held (only the newest few are).

`GET /v1/npc/:nid/system-prompt` (same ownership rule and `?all=true`) returns the
system prompt the character's latest turn was made under, as `pieces` (name, kind
`glue`/`section`/`member`, text) and the `text` they make end to end. It is laid out
from that turn's own projection, so it shows which members were selected, the
`mission/carrying` one included. 404 `no_system_prompt` until the character has had
a turn since the daemon started.

`GET /v1/npc/:nid/prompt-tokens` (same ownership rule and `?all=true`) returns the
tokens the character would be given if it decoded at the moment of the call. The
projection is recomputed then, not read back from the last turn, so it is what the
next turn starts from. `pieces` are in injection order — each a `section` (named
`collection/section`, with its `section_id`), a sealed `turn` (with `timeline`,
`index`, `role`), live template `glue`, or the pending `user_message` — carrying its
decoded `text`, `token_count`, and the `score` and `qualified` flag of
the belief that selected it. Token ids are not serialized; the text is the decode of
exactly those tokens. `token_count` and `text` at the top level are the pieces joined. Two sections of the same name under different `section_id`s
show as two pieces. 404 `no_conversation` for a character with no live conversation.

`drafts` holds the last 16 (`KEPT_DRAFTS`) as `DraftRecord`s: the turns covered,
`took_ms` and the `write_ms` of it, `result` (`wrote`, `nothing`,
`abandoned` or `not_started`), a `detail` saying why when there is no entry (the
character's own reason for a skip), the `entry` id, `rounds`, and `checks` — each
claim's verdict (`kept`, `corrected`, `demoted`, `superseded`) and `kind`. The
log is in memory only and starts empty on each run.

## 8. Failure and privacy

* A mind without a `journal` collection in its projection journals nothing, and is
  not an error: a draft against such a mind is abandoned with a warning.
* Without a `guardian.yaml` carrying `kind: journal`, or with `enabled: false`,
  nothing starts a draft, so nothing is journaled except by the manual route.
* A draft is asked on the character's own conversation, which reads the journal of
  that character and of no one else.
* A trunk that continues a conversation held per day and chapter retires it as
  it opens; a crash after that and before the trunk's first record write loses
  the journal the old conversation held. A new generation of a trunk loses
  nothing: every generation is kept, its record with it.
* No failure of the journal stops the character acting: every failure above ends
  in an `Abandon` that is logged, and the character's loop does not wait on a
  draft.

## 9. Tests, and what only a live run can say

Covered by unit and scripted-`Desk` tests: window ids and origins; cadence, the
eviction trigger and the stagger; the `Carried` reconcile plan (submit, remove,
resubmit after a failed seal, sweep); the journal record round trip; the guardian
journal module starting a draft without a question; the citation enum and refusal; kind derivation; perishability; typed-claim
correction, demotion and dedup; the open-item cap and `resolves`; the skip offered
only beside an entry, read with its reason, refused by name when not offered, and
still open after a refused write; `covered_to` on a keep, a skip and an abandonment; restore
resetting `covered_to`; `written()` surviving eviction from memory; single-flight
through `begin`; stranding at day roll-over; the census; the `Snapshot` reads;
`journal_write` and `journal_skip` absent from the world catalog and refused as
unknown by `act::parse`; the drafting grammar compiling under both call shapes;
the write question's wording; a refused attempt coming back with its reason; the
journal pinning exactly its sealed sections; a focused projection keeping the
locked working-set members only and taking no group from another layer.

npcd has no engine-level test harness, so `Minds::prepare`, `keep_journal`,
`restore_journal` and `Runtime::draft_journal` need a live run. Only a live run
can say:

* the KV cost of submitting and removing journal sections between turns;
* what a draft costs on its focused fork, in seconds and in context tokens;
* how long a decode holds the character's lock, and whether the character
  noticeably waits on a draft;
* whether the character skips too often or too rarely;
* the order equal-score groups are emitted in;
* the real stencil compile cost of the per-draft grammar.
