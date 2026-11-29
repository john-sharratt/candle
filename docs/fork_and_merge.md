# Fork and merge: one mind, a branch per request

**Status:** 2026-11-29 — written, checked against the code (§10), reviewed
(§11). §9 step 1 (the engine) is built and its test passes; step 2 (npcd, Zen)
is built — §11.7 says how.

A character is one conversation — its **trunk** — and every request it is sent
is worked on a **fork** of that trunk: forked from the trunk's last sealed turn,
given every act the character has, worked to its end, and **merged** back by
reference into the trunk's history. No second conversation speaks for the
mind, no summary stands in for what was asked, and nothing rewrites what the
mind meant into words of its own.

This replaces the split between a character's mind and its phone
conversations (`docs/npc_conversations.md` §5–§10) for every character that
runs here.

## 1. Why

A model makes things up when it lacks information, or when it is pushed.
Today's split does both.

- **Each half is missing what the other has.** The mind knows the world and
  can act; it hears of a request only as the phone's journal entry ("I
  confirmed I would do so immediately"). The phone speaks to the person and
  cannot act; it hears of what the mind did only as an intent line ("that I am
  turning on the lights in the lounge"), which it writes into words of its own.
  On WhiteWorld, 2026-11-29 00:15 UTC, that chain told John "I have turned on
  the lights in the lounge" with no light ever touched: the mind messaged
  instead of acting, and the phone, given an intent and no outcome, supplied
  the outcome.
- **The mind is pushed to fill empty turns.** Woken with nothing new to read
  ("Nothing calls for you this moment…"), refused by guard after guard, its
  history full of failed narration, it narrated onto the household's channel
  and searched the web on its own account.

The guards built against these (`talk::told_first`, `talk::guard::holds_purpose`,
`talk::unasked_post`, `beyond::asked`) police the gaps; they do not close them,
and each refusal is one more push. One context that holds the request, the
acts and their answers closes the gap at its root.

## 2. The shape: a tree of turns

| Git | Here |
|---|---|
| `main` | the character's **trunk**: its conversation, its turns, its journal |
| a branch from a commit | a **fork** of the trunk at its last sealed turn, one per request |
| the branch's commits | the fork's turns: the message, the reasoning and act calls, the acts' answers, the reply |
| a merge | the fork's whole turn range placed into the trunk's history **by reference** — the same K/V chunks, never recomputed |
| history scrolling off | the trunk's verbatim window moving on: old ranges leave the tail and stay in the substrate, found by provenance recall |

The context is unbounded and attention is provenance-selected (the paper, §9),
so a trunk that keeps every request it ever worked, whole, is the design's
premise rather than its cost.

## 3. A fork's life

1. **A request arrives** — a person's message on the phone or on Discord (a
   DM, a character's channel, a mission's group, a `#home` line that names,
   mentions or answers the character), a terminal raising something, a
   mission's report, a task's news.
2. **It is forked from the trunk's last sealed turn** (§4) at once. It shares
   the trunk's K/V prefix, so only the request is prefilled: the reply starts
   in seconds, whatever the trunk is doing.
3. **The fork has every act the character has** — terminals, the web, the
   reckoning, the order table, its agenda, its mission's acts — and does the
   work itself, in the one context that holds the request: "turn the lounge
   lights on" is `terminal_connect`, `wiz_on`, the answer read, and a reply
   written by the context that has just read it.
4. **It ends when the request's turn ends, whatever it ended in**: done,
   refused, a question asked back, a mission posted. Its turns are sealed.
5. **It is merged** (§5): its range placed behind the trunk's head, a notice
   written on top, the trunk's memory caught up.
6. **The trunk goes on with its own loop** — its mission, its agenda — with
   the request in its history. If that changes what it is doing, it changes.

**A fork reaches what its character reaches, from where it stands.** Each of
its turns applies the character's bearing (`engine::bearings`) to the fork's
own timeline before it sends (`Minds::fork_turn`), as the trunk's turn does for
the trunk: a scoped shared group offers nothing to a timeline no bearing has
opened it to, so a fork that skipped it read none of the world, the guides or
the household's memories (`docs/memories.md` §5). Its log line says what it
recalled from beneath (`a fork recalled from beneath at <bearing>`).

**A second message on a thread whose fork is still working** is delivered into
that fork as its next line: the same conversation, one fork, one merge. A
fork of the trunk would not know the first.

**A line that asks nothing of the character** — a `#home` line that names,
mentions and answers nobody — is appended to the trunk as a plain line, so it
knows it was said, and starts no fork.

**Resumable.** A fork is a timeline and a record — whom it is for, the thread,
when it began, and its base turn in its lineage — both persisted with the
substrate. A restart merges what every fork it finds sealed into the trunk
before the trunk's next turn (`Minds::settle_forks`): its work is history, right
behind the head. Its request is not taken up on it again — the answers to its
last acts were in memory and are gone — but a request still unanswered on its
thread is forked afresh, and the new fork reads the old one's work in its
recent window. A fork that sealed nothing is tombstoned and its lines fork
again.

### 3.1 A fork talks with `reply`, beside every other act

A fork's turns are the trunk's kind — reasoning, then calls — and speaking is
one of the calls: **`reply`**, offered in every turn of the fork beside every
other act the character has, as it is offered to the mind today
(`engine::acts::conversation_acts::REPLY`, bound to the conversations where
somebody else spoke last, answered where the question was asked).

- **It carries the words, not a meaning.** Today's `reply` takes an `intent` —
  "what you mean to get across… the wording follows" — which a second decode
  writes into words: the step that turned "I am turning on the lights" into "I
  have turned on the lights". In a fork, `reply` takes `text`, posted exactly as
  written on the request's thread, by the context that has just read the acts'
  answers. The voicing decode goes.
- **It has an answer, like any act** — "posted to #home as message 1576…" —
  so the fork's record, and the merge's notice (§5.2), say what was sent and
  where.
- **How to speak is the tool's to say.** `reply`'s description carries the
  character's `voice:` and the shaping for where it goes — what the phone's
  response templates (`engine::talk::templates`) do today: a DM short and
  warm, `#home` for the household.
- **When to speak.** Once, when there is an answer; a first line ("Turning
  them on now") only when the work will take a while. A fork's request ends
  once it has replied and has nothing more to do.

**The conversation comes with the request.** The trunk's history is mostly
calls and their answers; it holds what the character did, not the thread it
is now answering. The request's opening turn is written by the engine from the
world's own thread: where it is (a DM, `#home`, a mission's group), its recent
lines oldest first with who said each, and the new message last. Earlier
requests from the same person are in the trunk as merged ranges — their
replies word for word — and recall finds them. Nothing is summarised for the
fork.

## 4. The fork point is the last sealed turn

Never the running turn.

- A running turn's K/V is half written and its recurrent state is already ahead
  of it. A fork of it shares K/V that may never be sealed — the turn may abort,
  the decode fail, the process die — and memory ahead of its history, which
  `Sequence::fork_onto` refuses outright.
- A sealed turn's chunks are content-addressed and never change: any number of
  forks share them, and a failure on either side leaves the other whole. The
  trunk's running turn failing touches no fork; a fork failing is tombstoned,
  and the trunk has nothing to undo.
- **The recurrent buffer is the one already kept**: the recurrent state sealed
  with the trunk's last sealed turn. The fork copies it into its own state as
  it is made; it never needs the trunk's buffer again (§5.3).
- "Last good" is the newest turn sealed and committed on the trunk's timeline;
  a turn that failed and was discarded is never one.

## 5. The merge

### 5.1 Where it goes: behind the head, by its start

**The trunk's own tail stays on top.** A merged range is never placed after
the trunk's newest turn: the trunk's next turn appends to the sequence it last
wrote. A timeline is append-only, so placing a range behind the head is a
rebase of the trunk's tail (§11.2), done with no turn in flight.

**A range is placed right after its base turn S**, before the trunk turns
sealed since; ranges from one base are ordered by when their requests arrived.

- **It is the only order that matches the fork's own K/V.** The fork was
  computed with "the trunk up to S" as its whole past. Right after S,
  everything before it is what it saw. Placed by its end, after the trunk's
  turns since S, it would read as having known them — a reply written without
  them read as written in their light: a false history.
- **The trunk's turns since S lose nothing.** Behind the fork, they read as not
  having known of it — true, and honest — never as contradicted by it.
- **The slot is fixed when the fork begins** (its base, its arrival), so merges
  finishing in any order, failing, retried or replayed after a restart land in
  the same place: the history is one, whatever the races.
- **As built**, a range lands right after its base, before whatever has
  landed there since — the trunk's own turns and earlier-merged ranges from the
  same base alike — so two ranges from one base read in the reverse of the
  order they were merged in. Either order is true: neither fork knew the
  other. Ordering siblings by arrival needs the trunk to know which of its
  turns came from which fork, which nothing records yet.

The world's own order of events stays the world's: acts are applied through
the world's authority one at a time, and each fork reads its own act's answer.

### 5.2 What it does

1. **One recorded operation.** A merge record — the fork, its range, its base,
   its slot — is written first; the turns are placed by reference
   (`Substrate::adopt_turn`: the same content-addressed chunks, layout and
   block range kept, the seams between turns live, provenance signatures and
   the QSA page re-keyed); the record is marked done. A restart finishes or
   redoes a merge it finds unfinished; a merge applied twice lands once.
2. **A notice on top.** One line at the trunk's head, written by the engine
   from the fork's record — never by a model: "John's request, 00:15–00:16,
   merged behind: you connected to the lights; `wiz_on` lounge answered on; you
   told him: '…'." It tells the trunk's next turn that something was placed
   behind it, and recall finds the whole range from it.
3. **The memory caught up** (§5.3).
4. **The fork's timeline is tombstoned**; its chunks live on through the
   trunk's references.

### 5.3 The recurrent memory

The model's recurrent state is a function of the ordered stream, and a
recurrence absorbs an append but cannot fill a hole. A range placed behind the
head is a hole.

**The memory takes the fork in at the head.** The K/V is placed by start; the
recurrent state runs the fork's range through the existing tail catch-up
(`Sequence::catch_memory_up_to`, recurrent layers only, no K/V written) on top
of the trunk's current state — when the trunk actually learned of it, which is
what the notice on top says. Nothing is missing from the memory; its order is
the merge's, the K/V's the start's. It needs no checkpoint beyond the one kept,
no change to eviction, and replays only the fork's own turns.

**If the trunk reads merged work wrongly** (§9's test), the exact form is the
upgrade: the base turn's buffer pinned while any fork based on it is unmerged
(counted, released at the merge), and the merge replaying the fork's range and
the trunk's turns since S from it. Eviction then never drops a recurrent
buffer at, or after, a live fork's base.

## 6. Concurrency

- **Many forks at once.** Each is forked from the trunk's last sealed turn when
  it begins, and merges when it ends, into its fixed slot.
- **Two forks touching one thing** — John turns the lights on, Yen off: the
  world's authority applies the acts one at a time, each fork reads its own
  answer, both ranges merge, and every later fork and the trunk see both.
- **A terminal connection is a fork's own.** A mind holds one connection
  today; two forks must not share it.
- **What changes in the world while a fork works** reaches it only if it
  concerns what it is doing — a terminal it is connected to raising something —
  as a line; everything else reaches the trunk, and later forks, through their
  own requests.

## 7. Bounds, not guards

A fork is given a ceiling on acts and wall time, and is ended at it with what
it reached — a budget on resources, never a filter on what it may say. Every
guard that exists to make up for information the split lost goes (§8).

## 8. What goes and what stays

**Goes:** the phone persona and its conversations (`engine::talk`), the
decision fork and the voicing decode, `reply`'s `intent` (§3.1), hand-offs and
purposes, the talk journal
as the mind's wake, `Scheduler::asked` and the request bookkeeping, idle
nudges (`nudge_for`, "Nothing calls for you…") and the trunk's empty turns,
and the guards: `told_first`, `holds_purpose`, `unasked_post`, `beyond::asked`.

**Stays:** the character's journal — the durable account other members and
later sessions read, its entries merged with their fork's turns; the world's
authority and its order; missions, the order table and the Drones' tasks
(`docs/drone_hall.md`), each a trunk loop whose news and answers arrive as
requests; the Discord mirror (`docs/npcd_discord.md`), which posts what a
fork says on the thread it came from.

## 9. Order of work

1. **Engine, first and alone**: the fork-point lineage (§11.1), the rebase
   merge (§11.2) and its record, and the test of §11.6. If positions do not
   hold, the design changes at its root, so nothing is built on it before this
   passes.
2. **npcd, Zen**: a trunk that keeps every turn and does not roll (§11.3),
   what a fork owns keyed by fork (§11.4); a person's message forks and
   merges; the phone turn goes.
   Live on WhiteWorld: the lights, the weather, the time, the same question
   twice, two people at once.
3. **World events and reports** fork too; the trunk keeps only its own loop.
4. **The split removed**, with its guards.
5. **The Drones** on the same model.

## 10. Checked against the code

What the code does today, against each thing the design relies on.

| The design relies on | The code | Holds? |
|---|---|---|
| Forking at a sealed turn, never a running one | `Sequence::fork_onto` refuses a fork that takes the parent's live state with a turn in flight: "the parent's per-sequence state is ahead of its sealed K/V". A fork onto another timeline takes only what is sealed, so it is taken with the trunk mid-turn | **yes** |
| The fork's recurrent buffer is the last sealed turn's | a timeline keeps its own sealed recurrent snapshot, which `fork_resuming` and `create_sequence` restore from; a same-timeline fork takes the parent's live state device-to-device, only at a boundary | **yes** |
| A fork that carries the trunk's history and seals turns of its own | `Sequence::fork` / `fork_at` mint a fresh timeline that **inherits nothing** (`InheritsHistory::No`): the child "projects the system prompt and nothing else". History comes only through lineage (`forked_from`, `Substrate::inherited_chain`), which inherits the parent's **whole** timeline — no fork point — under a 64K-token cap (`INHERITED_CHAIN_TOKEN_CAP`): a parent over it is dropped whole. The phone's decision fork (`UnsealedAsker`) seals nothing and cannot resume | **no** — a new kind of fork is needed (§11.1) |
| Merging a fork's turns by reference, no K/V recomputed | `Substrate::adopt_turn` re-records a turn onto another timeline by reference to the same content-addressed chunks, its layout and block range kept, the seams live, the provenance signatures and QSA page re-keyed. Proven in the code ingest (`Sequence::splice_scope_turns`), whose scope forks overlap in position — each encoded after one base — and are spliced one after another | **yes**, and the ingest shows overlapping encoded positions read well. But it is shaped for the ingest: it marks the adopted turn `evict_when_cold`, and needs the source hot (a splice source) |
| Placing a merged range **behind** the trunk's head | `adopt_turn` records at the target's **next index** (`record_turn`): a timeline is append-only, and its turn order is its index order | **no** — behind the head means re-recording the trunk's tail after the range (§11.2) |
| The memory caught up after a merge | `Sequence::catch_memory_up_to` replays adopted turns through the recurrent layers only, no K/V written — written for exactly this — but only for turns at the **tail** ("a recurrence cannot fill a hole in the middle") | **yes**, for the at-the-head form of §5.3 |
| Old turns leave the window and stay in the substrate for recall | npcd's minds kept 160 turns verbatim (`keeping_turns`); past that, `retention` wrote a turn tombstone and compaction **shed the turn's chunks, tokens and signature** (`persistence::maintenance::shed`) | **no** when checked — built in step 2: retention is gone (§11.7) |
| One trunk per character, continuous | a mind's conversation was per day and chapter (`npc-…-day-20785-chapter-0`), superseded when the frame changed and retired when the day or chapter rolled (`retire_superseded`) | **no** when checked — built in step 2: one trunk per character, a generation per frame (§11.7) |
| A terminal connection per fork | one per body: `Terminals.connected: body → terminal` | **no** when checked — built in step 2: keyed by the connection's holder, the body or one of its forks (§11.7) |
| Acts answer whoever called them | `Runtime::perform(npc, act, source)` returns its `Recorded` to the caller | **yes** — a fork calls and reads its own answer |
| The world applies acts one at a time | the world's authority writes (`world_write`) | **yes** |

## 11. Review

The design holds at its centre — one context per request, forked at a sealed
turn, merged by reference — and the engine already has most of what that
needs. Six things in the draft were wrong or unbuilt; each is settled here.

### 11.1 A fork that carries the trunk up to its base

A fork needs the trunk's history **up to S** and no further, projected as the
trunk's own turns are — the recent window and provenance-selected recall over
everything before it — and its own sealed turns after it. Neither lineage as
it is (the whole parent, capped at 64K) nor the unsealed asker gives that.

**The lineage records its fork point**: `forked_from` names the trunk *and* S,
and a child's inherited history is the trunk's turns up to S. The token cap is
the priming chain's rule for a stack of documents; for a trunk the bound is the
fork point and the selection, not a cap — a trunk is far bigger than 64K and
must not be dropped whole. Its recurrent memory is the trunk's sealed snapshot
(§4), installed as `seed_recurrent_from_lineage` does for a lineage today.

### 11.2 Behind the head is a rebase of the trunk's tail

A timeline is append-only, so "the range behind the head" is: **record the
fork's range at the trunk's next indices, then re-record the trunk's turns
sealed since S after it, by reference, and retire their earlier entries.** The
trunk's own turns end up on top, the fork right after S, the indices in
history order, and nothing is recomputed — every re-record points at the same
chunks.

- **Usually there is nothing to rebase.** A character spends most of its time
  at rest: the trunk seals nothing while a request is worked, S is still the
  head, and the merge is a plain append.
- **A rebase needs the trunk at a boundary** — no turn in flight — because it
  moves the tail. The draft's "a merge needs no turn boundary to wait for" was
  wrong; a merge waits for the trunk's running turn to seal, which is short.
- **The merge record (§5.2) covers the rebase**: the range, the trunk turns
  moved, and their new indices, so a restart finishes or redoes it.
- **The adopt is the trunk's own**: not marked `evict_when_cold` — the ingest's
  choice — and taken while the fork is still a splice source.
- **As built** (`Sequence::fork_continuing`, `Sequence::merge_fork`,
  `conversation/sequence_merge.rs`):
  - The record (`MergeRecord`, the trunk's `merging` metadata) holds the fork,
    the trunk's turn count when the merge began, the first turn after the base
    and how many turns are placed. Placements land in a fixed order from that
    count, so the trunk's turn count says how far a merge got, and
    `finish_pending_merge` takes it up from there.
  - Order: the fork's turns; the memory's catch-up over them (§11.5); the
    trunk's tail after them; every other fork based on a moved turn
    re-pointed at its copy; the tail's originals retired; the live memory
    written as the snapshot of the new head; the record cleared; the fork
    tombstoned.
  - A turn to place is taken from its hot or warm copy (`adopt_own_turn`); a
    cold one — every turn after a restart — is lifted first
    (`SchedulerRequest::ElevateTurns`). One that cannot be lifted fails the
    merge with the record standing.
  - A fork that sealed nothing is tombstoned and places nothing.
  - The fork is durable (not transient) so it resumes after a restart; it is a
    splice source, so its hot copies stay until it is merged.

### 11.3 The trunk keeps everything, and does not roll

Unbounded context is the design's premise, and two things in npcd work against
it:

- **Retention**: past 160 turns a mind's turns are tombstoned and their K/V
  shed by compaction. A trunk keeps every turn: its window moves on — the
  verbatim tail is what the window holds — and what falls out of it stays in the
  substrate, tiered warm and cold, found by provenance recall. Retention for
  trunks is off. The disk this costs grows with what a character does, and is
  the cost of its memory; the 132 GB log that filled a disk (`shed.rs`) is the
  warning that compaction's own accounting must count a trunk's turns as live.
- **Days and chapters**: a mind's conversation is minted per day and chapter
  and the old one retired. A trunk is one timeline for the character's life. A
  frame change — a new personality, a new schema — is the one thing that
  starts a new trunk, forked from the old one by lineage so its history carries
  over.

### 11.4 What a fork owns

Keyed by **fork**, not by character: its terminal connection, its turn in
flight, its record. What is the character's stays the character's: its body in
the world, its missions, its journal, its trunk. The scheduler's per-character
inbox, `asked` and `last_act` serve the split and go with it (§8).

### 11.5 The memory: start with it taken in at the head

§5.3 stands, and §10 confirms it is the cheap one: `catch_memory_up_to`
already replays turns merged at the tail, and the at-the-head form is exactly
that over the fork's range. With a rebase (§11.2) the K/V moves the trunk's
tail after the range while the memory takes the range in last; that order
mismatch is the one §9's test must show does no harm. If it does harm, the
exact form needs the base's buffer pinned per live fork, and eviction told
never to drop a recurrent buffer at or after a live fork's base.

The merge seals no turn, so the snapshot the trunk sealed last has not taken
the fork in and may name a turn the rebase retired: a restart would install it
under K/V that holds the fork. The merge therefore writes the live memory as
the snapshot of the trunk's new head (`SchedulerRequest::SnapshotRecurrent`).
A merge taken up after a restart runs the catch-up again unless that snapshot
already stands at the merge's head.

A fork's memory is the trunk's one snapshot, so a fork made while the trunk
sealed another turn finds a snapshot past the base it recorded. With nothing
of its own sealed, its base moves to that turn when the snapshot is installed
(`fork_point_matches`), and K/V and memory agree again; a fork with turns of
its own is never seeded through its trunk.

### 11.6 The first test, made exact

Engine, on the hybrid model WhiteWorld runs:

1. A trunk with a few sealed turns; fork at its head S (the fork-point lineage
   of §11.1); seal two turns on the fork.
2. Meanwhile seal S+1 on the trunk.
3. Merge: the fork's range recorded, S+1 re-recorded after it (§11.2), the
   memory taken in at the head (§11.5).
4. Ask the trunk about what the fork did and about its own S+1 — both answered
   from what was said, not from the system prompt (the codeword shape of
   `tests_fork.rs`).
5. A trunk whose recent turns are all calls, forked for a DM: the fork answers
   with a `reply` whose `text` answers the message (§3.1).
6. The failures: the trunk's turn aborting while a fork works; a crash between
   the merge record and its completion, then a restart; a fork failing and
   tombstoned with the trunk untouched.

Nothing in §9's later steps is built until this passes.

### 11.7 Step 2, as built

- **Forked without the trunk's lock.** A trunk is borrowed for the whole of its
  turn, so a fork is made from a `ForkSource` — the trunk's shape as of its
  last seal (schema, tree, frame, slot channel), taken after every trunk turn
  and merge and held beside the trunk (`Resident::forker`). A fork onto a fresh
  timeline takes nothing live, so nothing more is needed; `Sequence::fork_onto`
  builds every fork through the same source.
- **The trunk** (`mind::trunk`, `mind::conversation`) is `npc-<id>-trunk-<n>`.
  The newest generation is rejoined under the frame it was written in; under a
  new frame, generation `n+1` continues `n` from its last sealed turn
  (`ForkSource::continuation`: the fork-point lineage, never merged, not a
  splice source), and every generation is kept, since each carries the history
  the next continues. A character's first trunk continues its newest day
  conversation; the other day conversations are retired. Retention is gone
  (`engine::retention`, `turn_retention`): a trunk keeps every turn.
- **Who forks.** A mind that takes no orders — Zen — works every line on its
  private threads on a fork (`Runtime::forks_requests`). A character that takes
  orders keeps its conversations, and their critical-step sign-off, until §9
  step 5. A mind's own `message`/`reply` intents still go to its conversations
  to be worded until step 4.
- **A fork** (`engine::fork`) begins once a thread's burst has gathered, one
  fork a thread; a line arriving while it works is its next line. It opens with
  the thread (`opening`), turns as the trunk does under the whole catalog with
  `reply {text}` in place of `reply {to, intent}` (`Within::fork`,
  `fork::acts`) and the private reply's response template in its selection —
  the shaping §3.1 gives `reply`'s description — its acts made as
  `ActSource::Fork`, and ends when a turn calls
  nothing or only `reply`, or at 16 turns or 15 minutes (`ending`). A turn
  that makes an earlier turn's calls again is not made: it is told so
  (`opening::repeated`), and a second repeat ends the request — except one
  not yet answered, which is given one last turn told that nothing more will
  be made, to answer with what it has (`opening::answer_now`). Its record
  (`record::Request`, metadata `npc_request`) marks it as a request's fork.
- **Its own terminal connection**: held under `<body>~fork-<timeline>`
  (`sim::terminals::fork_holder`), offered to its turns by
  `Runtime::within_for`, let go when it ends, and swept at the character's
  wake for forks a restart ended.
- **The merge** runs under the trunk's lock, so it waits out a trunk turn in
  flight; the notice (`notice`) goes to the trunk as an `EventKind::Notice`,
  which is read with whatever next wakes it and wakes nothing itself. A fork
  that fails part way is merged with what it sealed; one whose merge fails
  waits for the next restart's `settle_forks`. A merge asked for a fork already
  merged places nothing.
