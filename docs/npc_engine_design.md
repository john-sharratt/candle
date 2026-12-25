# The NPC Engine — `npcd`

## A daemon for persistent NPCs, built on the substrate zend already proves

This document specifies the **engine**: the daemon, its API, its substrate schema, its
tool system, and the refactor that lets it share zend's machinery. It is the
implementation counterpart to [`npc_mind_design.md`](npc_mind_design.md), which specifies
the **mind** — the gather, the immutable core, the six conversation-layers, the tick loop.
Where that document says *what an NPC is*, this one says *what we build*.

The governing constraint is that almost nothing here is new machinery. The substrate
already addresses many conversations against shared groups by a numeric id; the projection
schema already declares layers with windows, budgets and selection rules; the templating
engine already loads authored sections from folders and scopes them per identity; the tool
system already binds strongly-typed Rust requests to model-visible JSON Schema. The NPC
engine is mostly a **new schema, a new API surface, and two genuinely new subsystems** — the
tick loop, and the world binding that gives a body somewhere to stand — over machinery that
exists and is in production in zend.

---

## Part 0 — What already exists

Four findings from the current tree shape everything below. They are stated here because
each one removes a design decision that would otherwise be open.

**The substrate is already multi-tenant, keyed by a number.** `Substrate` holds
`timelines: HashMap<TimelineId, TimelineEntry>` and, crucially, the inverse index
`timelines_by_group: HashMap<GroupId, Vec<TimelineId>>` — *many timelines registered
against one group*. `TimelineId` is a `NonZeroU64`. Per-timeline state already includes
compression overrides, token totals, distill modes, tombstones, archival, and transient
marking. `active_timelines_for_group` is the live filter. **The "unique number that filters
a shared substrate" is not something to build — it is the substrate's native addressing
model.**

**Both isolation modes already exist.** A projection whose target sits on a normal dialogue
layer runs a *multi-timeline* belief scan — selection enumerates every active timeline in
the group. A projection whose target sits on an `append_only_layers` layer is scored
**self-local**: every belief group is masked to the target's own timeline. That distinction
was built so an ingest scope-summary stays grounded in its own file instead of drifting
across the corpus. It is exactly the distinction between an NPC's *private* layers and the
*shared* ones, and it is already implemented and load-bearing.

**Identity scoping over shared sections already works.** `IdentityBuilders`
(`zend/src/session/builders.rs`) resolves a per-conversation identity and retains only that
identity's members of the `identity_anchor` and `identity` collections, with members
namespaced `<name>::<stem>`. Identities load from an `identities/<name>/*.yaml` tree —
`anchor.yaml` the always-on compressed self, every other file a detail facet.

It also carries a scar worth inheriting. The resolver has **three** states, not two:

```rust
enum IdentityScope { Named(String), Empty, Unscoped }
```

and the comment above it is blunt: collapsing these onto `Option` "is what leaked every
anchor" — an unresolved identity, when identities *are* installed, must scope to **empty**,
never fall through to the unscoped builder. At section level that leaked personas into each
other. **At turn level, over a shared NPC substrate, the same bug is NPC A remembering NPC
B's life.** Every scope resolution in this engine is three-state from the start.

**The interaction primitive already exists.** `Sequence::fork_resuming(timeline)` registers
a timeline against the parent's `(layer, group)` and forks onto it, inheriting the parent's
turns by reference. A fork shares the parent's sealed KV prefix and diverges only at its
suffix. This is precisely "a new interaction is a new conversation on an existing
substrate", and it is the mechanism behind the mind document's result that *the popular NPC
is the cheapest*.

Two smaller ones: `TimeSource` is a trait whose own docs cite "narrative-time applications"
and "fictional clocks"; and `SelectionRule::Single`'s docs already reference "a single goal
pressure, a single active threat". The schema was written with this use in mind.

---

## Part I — Shape of the daemon

`npcd` is a second daemon beside `zend`, sharing a common core.

```
   ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌──────────────────┐
   │   GUI    │  │   API    │  │ TEST HARNESS │  │  direct crate    │
   │ (static  │─▶│  /v1/*   │  │ tests/       │  │  embedding       │
   │  assets) │  │  + /ws   │  │  harness.rs  │  │  (no HTTP)       │
   └──────────┘  └────┬─────┘  └──────┬───────┘  └────────┬─────────┘
    second-class      │ first-class   │                    │
                      ▼               ▼                    ▼
              ┌────────────────────────────────────────────────┐
              │  npcd  (the daemon crate)                     │
              │  NpcRegistry · Tick scheduler                 │
              │  Interaction reaper · ToolReg                 │
              │  Environment simulator · MiscWork             │
              └───────────────────────┬────────────────────────┘
                                      ▼
              ┌────────────────────────────────────────────────┐
              │  candle-conversation                          │
              │  substrate · projection ·                     │
              │  templates · runtime · tools                  │
              └────────────────────────────────────────────────┘

              ┌────────────────────────────────────────────────┐
              │  npc-map   (peer, no conversation deps)       │
              │  places · bodies · what each can make out     │
              └────────────────────────────────────────────────┘
```

The harness is a peer, not tooling on the side. Drawing it there enforces that **it may only use
what a real consumer can use** — a test needing a back door is evidence of a missing capability,
and the fix belongs in the core rather than in a test-only seam (Part XIV).

**One executable, two launch modes.** `battlecities.exe` is the game client and loads no engine;
`battlecities.exe --server --headless` is this daemon and loads no renderer. **Version 1 runs AI
in headless server mode only** — the two are never co-resident, so the engine owns the card
whenever it is up, and the `gpu_poison` exit-for-supervisor-restart path stays correct because
there is no game process to take down. Cognition during play is a later version.

**API is first-class, web is second-class.** zend already has the right posture and it is
kept verbatim: one axum `Router` of `/v1/*` routes plus websockets, with the web UI as
`.fallback(embedded_asset)` — structurally the last resort after every API route misses.
The GUI is a client of the API and has no privileged path into the engine.

**Four entry points, one core.** The engine's capability surface is a Rust trait object
(`NpcEngine`) that the HTTP layer wraps. Embedding the crate directly gives the same
operations without a socket; the GUI gives them with a face; the test harness (Part XIV)
uses the same surface with no test-only seam. No operation exists at only one of the four.

---

## Part II — Identity and numbering

### Three scopes, not one

The mind document has three levels of sharing, and a single number cannot address all
three. The engine names them explicitly:

| Scope | Cardinality | Mutability | Mechanism |
|---|---|---|---|
| **World** | 1 | fixed | CoW prefix, shared by every NPC |
| **Personality** | 1 per type (~300 NPCs) | doctrine only | CoW prefix, shared per type |
| **NPC** | 1 per NPC | free | per-NPC timelines over shared groups |

```rust
pub struct WorldId(String);          // the slug that is `worlds/<id>.yaml`
pub struct PersonalityId(String);    // the slug that is `personalities/<id>.yaml`
pub struct NpcId(NonZeroU64);        // the "unique number"
pub struct InteractionId(NonZeroU64);
```

The first two are slugs, not numbers, because the documents they address are **files** in the
mind and a file's identity is its name. A number beside the name would be a second identity
for the same thing, needing a table to reconcile them and free to disagree; validity is
`registry::id::check`, the same rule that decides what may become a file name, so a reference
always resolves to a document or is refused at the boundary that introduced it.

`NpcId` is the number the requirement names. It addresses the third scope only; world and
personality sharing is handled by prefix construction, not by the filter. An NPC's full scope
is the **chain** `(WorldId, PersonalityId, NpcId)` — resolved once at spawn into a projection
`Builder` cached per chain, exactly as `IdentityBuilders` caches per `(name, ToolMode)`
today.

### Timelines are derived, not assigned

An NPC is not one conversation. It has a timeline in **each** substrate layer, plus one per
live interaction. Timelines are derived deterministically so that a restart reconstructs
the same addressing without a mapping table:

```rust
fn timeline_of(npc: NpcId, layer: NpcLayer) -> TimelineId    // domain-separated hash
fn timeline_of_interaction(npc: NpcId, ix: InteractionId) -> TimelineId
```

This mirrors zend's existing `timeline_for(conv_id)`, which hashes the client-supplied
conversation string into a `TimelineId`. Domain separation by layer is mandatory — without
it two layers of the same NPC collide.

### The scope resolver is three-state

Every place a scope is resolved uses the `Named / Empty / Unscoped` discipline inherited
from `IdentityScope`. An NPC id that fails to resolve, when NPCs *are* installed, scopes to
**empty** — the NPC surfaces nothing — never to unscoped. A test asserts this directly:
*a projection for an unknown `NpcId` must contain zero turns from any registered NPC.*

---

## Part III — The substrate schema

The conversation-layers of the mind document become layers in the projection YAML
(`npcd/projection.yaml`, the bundled mind's schema). Each is an ordinary layer — window,
budget, selection rule, summariser policy — and the differences between them are
entirely declarative. The schema declares ten:

| Layer | Selection (group) | Scope | Decode band | Window | `score_threshold` | Notes |
|---|---|---|---|---|---|---|
| `perception` | `conversation` — recent 12, historical top 8 | self-local | normal | 16,000 | 0.00 | **change only**; the present is a section, Part V |
| `action` | `conversation` — recent 16, top 6 | self-local | normal | 16,000 | 0.00 | the act stream; ground truth |
| `interaction` | `conversation` — recent 16, top 8 | self-local | normal | 16,000 | 0.00 | one timeline per interaction |
| `talk` | `conversation` — recent 16, top 8 | self-local | **high** | 16,000 | 0.00 | one timeline per pair of parties, parked between turns (`docs/npc_conversations.md` §4) |
| `memory` | `conversation` — recent 4, top 12 | self-local | low | 8,000 | 0.25 | consolidation target; unbounded |
| `world` | `top_k` 6 | **shared** | low | 8,000 | 0.30 | shared authored facts; **never the event record** |
| `environment` | `conversation` — recent 24 | self-local | low | 6,000 | 0.00 | scene continuity, Part VIII |
| `agency` | `top_k` 4 | self-local | normal | 4,000 | 0.35 | missions, strategies, sub-goals |
| `relationships` | `top_k` 6 | self-local | normal | 4,000 | 0.30 | per-entity calibration |
| `beliefs` | `top_k` 5 | self-local | normal | 4,000 | 0.40 | highest threshold, Part VI |

Every layer but `world` is `gather_scope: conversation` — one private tree per
character, so its belief scan is masked to its own timeline. `world` is `gather_scope:
shared`, deliberately the exception: it is the one place cross-timeline enumeration is
correct, because shared world facts *should* be retrievable across NPCs. That exception
is also the one line of this schema that could undo a world's social design in a single
change — see Part V-bis. `perception`, `action`, `interaction` and `talk` ask for `on_corrupt_turn: drop_turn`.

Layer geometry — `window`, `budget.priority`, `budget.min_percent`, `score_threshold`,
`decode_priority` — is the calibration surface the mind document's Part XII says can only
be set by watching real runs. It is YAML precisely so it can be moved without a rebuild.
A layer's `window` is the turn budget distributed when that layer is the projection
target; `budget.priority` slices it.

### The system prompt is the immutable core, viewed

Part II of the mind document maps directly onto the existing collection machinery, which
already implements the selection disciplines. The shared system prompt in
`npcd/projection.yaml` declares:

| Discipline | Mechanism | Collection |
|---|---|---|
| Structurally always-present | `always_visible` in the schema; the engine rescopes each member to its own character with `SelectionRule::Named` (`engine/identity.rs`) | `identity_anchor`, `identity` |
| Spiking (mood) | `top_k` 1 by provenance, low β and a min/evict gap as the hysteresis; re-evaluated at every barrier | `mood` |
| Locked top-k (template) | `top_k` 1 by provenance match against the incoming exchange, chosen once at turn start and frozen for the decode | `response` |

`SelectionRule::Named` is explicitly score-independent — it selects exactly the member the
caller names (set per turn through `TurnOptions::selection`), ignoring provenance relevance
and the score threshold. The engine uses it wherever a fact about the character, not a
score, decides what is shown: the character's own anchor and identity, its setting and
building, and the mission, journal, channels, voice, acting and unassigned collections a
schema may declare (`engine/identity.rs`). `SelectionRule::Offered` — the runtime names the
candidates and provenance ranks them (`provenance_adaptive_projection.md` §2.3) — is in the
engine; no npcd schema declares it, and the acts a body can take are offered by the room,
Part VII.

### The situation, and the standing task

Two things are neither memory nor stream, and both are **environment-placed** in the sense
of Part V — present exactly once, never scored, rewritten only when they change:

- **The percept.** What is true where the body is standing, this instant.
- **The current mission and task.** The NPC's own state, effectively its TODO list.

Neither is a system-prompt section, because the system prompt is built once per conversation
and is the KV prefix. Both are superseding turns in their own bands (Part V), which puts
them in the most recent position — where the present belongs — without disturbing the prefix
above them.

**The command table gives its work out; nobody comes for it** (`docs/zen_everywhere.md` §3).
While the table is open, the world's authority hands every free body that takes orders its next
mission where it stands, each moment (`Runtime::assign_work` → `work::take_up`): what is lodged
for it by name, then the oldest waiting it may take, then — in a world that draws — a routine.
The one longest at rest is handed work first, and the character is told with the brief
(`MISSION_GIVEN`). In a world that draws routines, work is given only to a body with a table to
report at: a room offering `report_done` is its own room or lies on a route from it across the
map's doors, portals and lifts (`Runtime::reaches_table`). A body with no table in reach (the
waste) is given nothing and reads the ordinary standing task for its company instead.

**A drone with no mission is at rest.** In a world that draws nothing — every world, unless its
missions file says `draw: routines`; the vault's Makers as much as the moon's Drones — a body
that takes orders, carries nothing and has nothing on the table it may take is held by the
engine as a suspended character is (`Runtime::follow_rest`, `Scheduler::rest`): never due,
refused a turn, no standing task, and its conversation let go (`Minds::let_go`), so it holds no
slot, K/V, recurrent store or index on the card. What reaches it waits in its inbox, bounded
per source when it wakes (`held::bound`). Only a mission wakes it. A suspended character is not
a hand: work for it waits until it is resumed, and the table's limit counts the hands that are
not suspended.

**A mission's steps are signed off by what the engine sees, not by what the character says.**
Where a body stands, which machines stand there in what state, and who it spoke to are facts
the world holds, so the steps that name them are ticked by the engine itself
(`Mission::arrived_in`, `read_off`, `met`, `spoke_with`):

| Step begins | Signed off when |
|---|---|
| `go to` / `go back to` / `travel to` / `walk to` / `head to` / `make your way to` *a room* | the body stands in that room |
| `scan` *a machine* | the body stands in the machine's room — the situation lists every machine within reach with its state — or a `scan` lists it |
| `find` / `go and find` / `go to` / `travel to` / `visit` / `seek out` / `look in on` / `meet` *a person* | that person is in the body's room |
| `ask` / `tell` / `message` / `talk to` / `talk with` / `speak to` / `speak with` / `give` / `draw` / `hear` *a person* | an `ask`, `tell`, `message`, `gesture` or `give` addressed to them lands |

Anything else ("form your own view of it") is left to the guardian's step tracker, which never
asks about a step the engine can see. A mission lodged with no steps is given them from its brief
at lodging: a journey to each reachable room and a finding of each person it names, in the order
it names them. When the
engine signs a step off it tells the character so in the same tick, with the one thing to do
next. Every tick it also carries the **mission compass** whenever that has changed: the next step
and the way to whatever it names — a room, the room a machine stands in, the room a person is in
right now — or, when only the report is left, the way back to the table. A way anywhere is one
`move_to`, by the name the grammar offers the room under (`body::destination_name`): every room on
every floor there is a way to is offered, a name two floors share carrying its level ("the green
room, on the chronicle level"), and a journey that changes floor is ridden by the world — the body
walks to its landing, waits there for the car with whoever else is waiting, is set down on the far
landing and walks on (`npc_map::world::World::tick`, `board_for_the_way` in `npc-map/src/world/lifts.rs`). Told to make the ride itself (walk to the
lift, `lift_use` naming the level, walk on), a cast stood on the landing all evening and never once
called the car. A landing is never a collision: bodies passing through one queue there. The table offers only what the
body can do at it: `report_done` / `report_stuck` to one carrying a mission,
`orders_report_done` to one holding a standing order, and nothing of a mission's to one
carrying none.
The mission compass says the exact act for a step that sets the year — `time_travel` naming it
at a time machine, or the way to one (`mission::time_compass`); told only "set your time to 2837
at a time machine", Makers wandered between levels for an hour and told each other the lift was
broken. The loop guard counts `message` as speech, and never strikes the lift (`lift_use`,
`lift_call`), which is movement.
`report_stuck` is turned away twice while the next step's room, machine or person is within
reach — or, for a step that reads or writes a document, a desk is (`file_read` offered there) —
with the way there, and taken the third time — a turn-away counting only after the
world refused something the character then tried, or once three untried ones have gone by
in a row (`UNTRIED_TURN_AWAYS`). On work every step of which is done, a
`report_stuck` is filed done in the carrier's words (with what the engine saw beside them) — at
once for a mission with no operation behind it; for an operation's step, after it has been turned
away twice with the verdicts it can give, and then only through the gate a `report_done` passes.
`report_done` is turned away — with the way
— whenever the next step is one the engine can see and it is still within reach. A character standing at the table with only the report left is told to report it every
tick it stands there (`REPORT_AT_THE_TABLE`). `report_done` is refused while a reading of a
machine the world holds is still unmade. What the engine saw —
readings, meetings, words — is kept on the mission as `observed`, beside the character's own
`answer`, so an operator can check one against the other, and it is handed to the character in
the line that tells it to report, so the report is about this mission. `GET /v1/npc/:nid/mission`
returns the mission in hand, the last one `finished`, and how many are `lodged` and waiting.

Random routines are drawn from what the body can reach: the table it reports at (its
own level's first), and machines on its own level before any it would have to ride to.

### The idle turn is authored, not generated

An NPC with a high pace floor never truly blocks, so most of its turns arrive with nothing
new in them. Those turns are not heartbeats — they carry the thing that keeps a long run on
course, and what they carry is **written by whoever authored the task**, not composed in
code.

A continuance generated by the engine is one generic string for every task in the world.
Every NPC gets identical prodding, acts on it identically, and it reads as emergence — the
*affordances, never recommendations* failure, except firing on every idle turn for every NPC
and appearing in no log as anything but a heartbeat. A chronicle task and a portrait task
should read forward differently, and the only honest source of that difference is the task
document.

So what an idle turn carries is the task's, and it is **assembled from the TODO structure the
way a place description is assembled from a map** — authored English in the data, a pure
function turning it into prose, the same bytes every time. A character carrying a mission
reads `Mission::standing_text` each quiet turn: "What has been asked of you:", the mission's
text, the steps that see it through, and where it ends (`engine/mission/lifecycle.rs`).

*Replaced design:* the first design made the continuance a field of the task and refused a
task without one at load. A mission carries no separate continuance field, and a character
with no mission reads `NO_MISSION` (`engine/runtime/instructions.rs`) — one engine-written
string, worded as a disposition that names no place, no object and no verb of motion
because every restated destination became a route the whole cast followed identically
(nineteen acts in nineteen were `move_to`). A character that takes no orders reads
`YOUR_OWN_TIME`, and one at the table with only the report left reads
`REPORT_AT_THE_TABLE`.

One property this buys, beyond keeping the task in view: the idle turn is **externally
authored**, so an NPC drifting inward is pulled back by something it did not write. A
continuance derived from the NPC's own state would be self-echo wearing an anchor's clothes
— the Part X-bis runaway loop with extra steps.

---

## Part IV — Interactions

### An interaction is a session on the character's own life

```
POST /v1/npc/{npc_id}/interaction
  { "mode": "physical" | "instant_message" }          (physical when omitted)
  → the session: id, mode, interlocutor, idle_timeout_secs, …
```

An interaction is a **session** (`npcd/src/engine/interaction.rs`): somebody outside the
world is present to a character, in a mode, for as long as neither walks away. Opening
one forks nothing and starts no second loop — the character goes on ticking on its own
schedule in the one world it stands in, and what is said goes through the same door
everything else does (`engine::pulse::inject`), so the character perceives it on its next
turn and answers with the acts it always had. The session holds who is present, in what
mode, and since when; the conversation itself lives where everything else that happened
lives. The interlocutor is the signed-in caller (`kind: "operator"`), not a request field.
A character has at most one session per person and mode; opening a second continues the
first. A physical session needs a character with a body (`409 not_in_a_world` otherwise).

*Replaced design:* the first design forked a timeline per interaction on the `interaction`
layer (`fork_resuming(timeline_of_interaction(npc, ix))`), so that an operator got a
private copy of the mind to talk at. That copy would have remembered nothing afterwards and
the rest of the world could not have seen that the talk took place, so the session model
replaced it. A character's long-lived conversations with one party each are the `talk`
layer (`docs/npc_conversations.md`).

### Two NPCs in one room are not an interaction

An interaction is a **private, scoped channel** — an operator addressing the mind from
outside the fiction, a player addressing the character inside it. Co-located NPCs need none
of it: one speaks, the act lands in the place, and everyone standing there perceives it.
The room is the channel.

This matters at scale rather than in principle. Sixteen NPCs sharing a building would be 240
pairwise sessions under an interaction-per-pair reading, all to model something the act
stream already carries. It is the mind document's own result one level down: a
conversation is a *reading* of the stream, not a thread in anybody's head.

An interaction's interlocutor is therefore the person at the console (`kind: "operator"`).
A genuinely private NPC-to-NPC channel — a message — is a `message` thread, and a
character's conversation with one other party is a `talk` timeline
(`docs/npc_conversations.md`); neither is how two characters standing together talk.

### Speech is delivered by place and directed by address

These are different things and collapsing them loses a real social signal. An utterance
lands in the place; everybody there receives it. Who it was aimed at is a property of the
utterance, not a filter on who receives it. So one event has three true readings:

```
addressed to you   Maker-01 told you, "get out of here."
overheard          Maker-01 told Maker-02, "get out of here."
to the room        Maker-01 said, "the redoubt burned twice."
```

Being told something and watching somebody else be told it are different facts, and an NPC
that could not distinguish them is one for whom a room of people is a room of noise. The
world records the whole utterance; each reader narrows it on the way out — which is the
parallax property of the mind document's Part VII, obtained for free.

It also orders salience without anyone having to choose numbers: **addressed to you >
spoken to the room > overheard.** That ordering is the preempt classification.

Overhearing also does not *schedule* a turn. A character is woken by what asks something of
it; speech aimed past it asks nothing, so it is queued and read with whatever next wakes the
character, and leaves its schedule (and any pause it is in) exactly as it was. Were it
otherwise, every listener in a room would answer every line and a talk between two would
become one between all of them (`Event::wakes`).

### Mode is a projection input, not a branch

There are **two** modes, and they are not two code paths. Mode decides which tools the
character is offered while the person is there (`engine::tools::specs_within`) and how long
the session lives:

| Mode | The person is | Offered | Idle timeout |
|---|---|---|---|
| `physical` (default) | in the room: the session enters a body beside the character, so it appears in `Within::company` | `tell`, `ask`, `give`, `gesture` and the rest that need somebody present; no picture to send | 300 s |
| `instant_message` | wherever they are, no body needed | text to somebody who may be nowhere near; `send_image` | 86,400 s |

This is the mind document's *scoping by observability, not relevance* made concrete: the
mode is the reach each party has. A character standing in front of you does not text you a
photo, so `send_image` is absent from the catalog in `physical` mode, not present-and-
refused.

*Replaced design:* the first design had four modes, adding `video_call` and `voice_call`.
They were the same two pieces of machinery — is the other party in the room, can a picture
go down the channel — sliced again to no purpose, and no surface used them.

A different mode is a different conversation: standing in the room with somebody and
messaging them are two sessions. Mode is fixed for the life of a session.

### Ending on idle

A session ends when nothing has been said on it for its mode's idle timeout, or when it is
ended by hand. There is no reaper task: the time left (`idle_remaining`) is computed from
the last thing said, on the **wall clock** — going quiet is a fact about a person at a
console, and the world's clock can be paused or run at another rate — and an expired
session is dropped the next time the map is touched (`Interactions::sweep`), so a daemon
that was asleep wakes owing nobody a sweep. An ended session takes its visitor's body out of
the room.

The timeout is the mode's, fixed in code: a physical encounter lapses faster than an
instant-message thread, because standing silently in front of someone means something
different from not replying to a message. What was said lives in the character's stream
like everything else that happened; ending a session archives and deletes nothing.

*Replaced design:* the first design set `idle_timeout_secs` per interaction at creation,
reaped on a coarse tick, and archived the forked timeline
(`TimelineEntry::archived`) so consolidation could fold it.

---

## Part V — Perception

### Three ways of knowing, and they are different mechanisms

An earlier version of this document had one perception concept: events pushed to
`/perceive`, landing as turns in the `perception` layer. That conflates three things which
behave differently, live in different places, and cost differently.

| | Question | Shape | Home |
|---|---|---|---|
| **Memory** | what is this place? | static, shared, never changes | the immutable core — the CoW prefix, Part II |
| **Percept** | what is true here, now? | a pure function of world state, no cursor | a **superseding** turn in the window, below |
| **Change** | what happened while I was not looking? | ordered, per-reader cursor, place-scoped | the `perception` layer, as turns |

Only the third is events. Getting this wrong is expensive in both directions: a percept
written as turns accumulates twelve stale readings of one room, and a change stream written
as a section loses the ordering that makes it a stream.

**The percept is not a memory to retrieve, so it is not scored.** An NPC that fails to
notice the room it is standing in because something scored higher is broken, not selective.
It is structurally resident the way the immutable core is — and this is a third residency
class the architecture did not previously name:

| Class | Scored | Refreshed | Placed by |
|---|---|---|---|
| Immutable core (the lens) | never | never | the CoW prefix |
| **Environment-placed** | **never** | **when it changes** | `engine::environment` (`npcd/src/engine/environment.rs`) |
| Gathered substrate | under budget | accumulates | provenance |

`SelectionRule::Named` is the closest existing primitive — it is explicitly
score-independent — but it names a *collection member*. Environment placement puts a
**block** at a fixed position with no scoring at all: an event of a kind that
`EventKind::replaces` gives a band (`situation`, `unread`, `nudge`), delivered by
`engine::environment`. That mechanism is what "deterministic provenance" means, and it is
what the environment owns.

### Supersession is how a point in time lives in an append-only window

A system prompt is built once per conversation and is the KV prefix; rebuilding it each turn
to update a percept would invalidate the whole suffix and cost far more than it saved. So
the percept is not a system-prompt section. It is a **turn that replaces the previous one of
its kind** — `EventKind::Situation`, sharing one band, so exactly one is ever resident and it
is always the current one.

That is environment placement in practice: written by the environment rather than selected
by provenance, present exactly once, never competing for budget, and always in the most
recent position where attention weights it highest — which is correct for the present and
wrong for anything else.

Supersession was previously described here as a wart, "the one place the engine departs from
pure append-only", introduced to stop stale maps accumulating. That had it backwards. The
mechanism is right and the map was the wrong thing to put in it: a picture that cannot
survive tokenization. **A situation is the honest use of the band the map was occupying.**

The NPC's current mission and task sit in the same middle row by the same mechanism, in
their own band (`nudge`: a task, a mind-control thought and their restatements replace
one another).

### Push and pull, and why both

The world simulation is authoritative and the engine is its consumer, but the direction of
travel differs by what is being carried.

**Change is pushed.** After each world tick the environment computes every NPC's delta and
pushes it, in **one sweep over one lock** (`engine::environment`) — perception is prefill and
action is decode, so the cheap half is delivered off the decode path entirely, the mind
document's central asymmetry. Pulling at gather time would serialise it: each NPC would
compute its own delta inside its own gather, one at a time, on the decode path.

**State is pulled.** The percept is a pure function of world state, so the environment reads
it rather than being told it. This is what keeps two sources of truth from existing for
where a body is standing.

One property falls out and is worth the design depending on: **an unchanged situation
produces byte-identical tokens.** A percept is deterministic, so an NPC in a quiet room
where nothing happened re-renders exactly what is already resident and there is nothing to
prefill. An NPC nothing happened to costs nothing, without needing to block.

Nothing is dropped at emission. The mind document is explicit that a filter removing
contradicting evidence before it lands makes a delusion permanent; salience biases the
gather and the fade, never the write.

### Injection happens at tick boundaries

Each character is one loop sleeping on its own inbox (`engine::tick`). An arrival that asks
something of the character wakes it at once; quieter information waits for its next wake. A
tick has three phases around the decode: perception lands in the window before the decode
reads it, the decode runs with no lock held, and the acts land after. What a character reads
at the start of a tick is the answers to what it did, one `<tool_response>` block per call in
the order it made them, then the world's events as one passage of third-person prose written
by the character's narrator thread (`engine::mind::perception`, `engine::narrator`); a refusal
is returned like any other answer. Answers come first because they answer the turn before.

- **A mutation from one tool call is visible to the next tick's injection**, because the
  world is one shared state behind one lock.
- The percept is computable at any instant — it is a pure function with no cursor.

**Not built:** injection *within* a decode, between the tool invocations of one turn, in the
position and shape of a tool result. A tick's decode reads one window, and what the world did
while it ran is read by the next.

### The batch endpoint remains, for worlds the engine does not host

```
POST /v1/npc/{npc_id}/perceive     { "events": [ … ] }
```

For an NPC bound to a hosted world (Part V-bis) this is **refused**, not merged: two sources
of truth for where a body is standing is the same bug as two world simulators. For an NPC
whose world lives entirely in an external game, it is the only path, and it stays a batch
endpoint with no single-event variant — a per-event endpoint would silently destroy the
prefill batching that makes perception cheap.

**Not built.** The route is registered (`/v1/npc/:nid/perceive`, `character_state::perceive`)
and, after the ownership check, answers `503 no_engine`; nothing delivers an external batch
to a character yet. Every hosted character is perceived through `engine::environment`.

**ASCII maps are gone.** They were a `kind: "map"` event carrying a zoom band, a fenced
block and a legend, superseding the previous map for that band. Two things were wrong with
them. Tokenization destroys column alignment — the content of a 2D map is the alignment, and
it is not represented in the token stream — and East Asian Ambiguous width makes box-drawing
characters render at two cells in some terminals, so the picture is not even stable for a
human. A place is a graph and a graph is described in prose (Part V-bis).

Their *band* is not gone. `kind: "situation"` occupies it, for the reason above: what a map
was reaching for — one current reading of where you are, replacing the last — is exactly
right, and only the pictures were wrong.

---

## Part V-bis — The world binding

`npc-map` is a standalone crate holding places, the bodies in them, and what each body can
make out from where it stands. It has no dependency on the conversation stack and no
knowledge of models, so it tests in under a second with no GPU — which is what makes it a
citizen of the harness's pure tier (Part XIV).

| Module | Answers |
|---|---|
| `schema` · `load` · `validate` | what a map file says, and what must be true before anything walks it |
| `describe` | the building an NPC remembers — the immutable core's world content |
| `perceive` | what is true here, now — the environment-placed percept |
| `witness` | what one body could make out — the `perception` layer's turns |
| `stream` | the whole record, for readers that are not bodies |
| `world` | who is where, what is claimed, what just happened |
| `route` | how to get there, and how far it is |

### The world layer holds facts, never the record

The `world` layer in Part III is cross-timeline and unmasked — the one place enumeration
across NPCs is correct. That makes it look like the natural home for `stream`, and wiring
it there would be a single line that undoes the entire social design: every NPC could read
every other NPC's work off a shared layer without moving.

> **The `world` layer holds authored shared facts. It never holds the event record.**
> `stream` feeds the dispatch board, persistence and telemetry. `witness` feeds NPCs.

### Scope is decided in one place

What one body can make out is a single function — its own room, plus what it can see into —
and it is a type rather than a filter buried in a loop so that it can be asserted about
directly. The property is stated over every pair of places in the building: an event reaches
a body only if it happened where that body is standing, or somewhere the map says that place
can see. A further sense would widen that one function and nothing else.

This is the mind document's *scoping by observability, not relevance* with an implementation
rather than a prose rule. It composes with the interaction mode envelope (Part IV) rather
than duplicating it: reach decides whether an act arrives at all, mode decides which channel
of it an operator gets.

### Movement is measured in stops

There is no physics and no metres. A journey is measured in the places somebody would
actually pause, and a stop is a tick, which is a turn.

Concretely, in the multi-level building the vault ships (`npc-map/maps/creators-vault.yaml`
names eight levels; `npc-map/tests/movement.rs` walks it): anywhere on your own level is
**one** stop, the lift ride however many levels is **one**, and the far band of the casting
level to the command room is **three** — against nine doorways. That is a compression of the
building, not a flattening of it, and the three stops are the three a person would name:
*you go to the lift, you ride it, you walk to the room.* Cutting a journey there rather than
at every doorway is what makes each pause worth a turn. Nobody reconsiders halfway down a
corridor; everybody reconsiders at a lift.

**One primitive moves a body.** `place` emits the events and settles the journey; the leg
advance is a caller of it, and so is a game that owns its own movement. Battle Cities walks
a tile grid at its own pace and reports where the body ended up; a hosted world advances a
leg per tick. **How long a journey takes is the binding's business, not the map's.**

**The outcome is an event, not a return value**, because by the time a journey has succeeded
or failed the body has had turns in between. Every journey that begins is answered exactly
once — arrived, or lost with a reason — since one dropped in silence leaves a body waiting
for ever. And a journey answered by its own destination *succeeded*, however it got there.

Instant travel, where a world offers it, goes to exactly one authored destination. A
shortcut that went anywhere would dissolve the building; one that goes to the room everybody
must reach most often leaves every other distance intact, because every trip out is still
walked.

### Claims are compare-and-swap, not optimistic versioning

Part VII's arbiter has world-mutating acts carry the world-version they reasoned over, to be
reconciled or discarded at commit if stale. For **claim-shaped** mutations — taking a
station, holding a character, reserving a task — that is the wrong instrument. The world
performs the check and the claim in one step and answers with a typed refusal that names
the holder.

That is strictly better than a stale-version discard, because it is actionable: *this is
held by Maker-07* is something an NPC can act on, and *your premise is stale* is not.

---

## Part VI — State mutation, and the authoring/action distinction

The requirement that relationships and beliefs be modifiable by API collides, on its face,
with the mind document's insistence that beliefs are write-protected. The collision is
apparent, not real, and resolving it explicitly is important enough to state as an
invariant:

> **The write-protection is against the model, not against the operator.**
> There are two planes. The **action plane** is what the NPC can do — and on it, the arrow
> from action to belief is structurally absent. The **authoring plane** is what an author,
> designer, or world simulator can do — and on it, beliefs are writable, because someone
> has to be able to say what this character believes when the world is built.

An API belief write is an authoring act: `PUT`/`DELETE /v1/npc/:nid/beliefs/:bid` states or
removes an operator's belief on the character's record (`statement`, `confidence`,
`threshold`; `Role::User`, with ownership checked per record), and the GUI uses it because
building a cast of characters requires it. Relationships (`PUT .../relationships/:eid`) and
agency (`PUT .../agency/:sid`) are written the same way. What remains impossible is for the
NPC's own decode to emit a belief mutation: no act in the catalog writes to the belief layer
(an act's `Plane` is `Speech`, `World`, `Internal` — the character's own non-belief layers —
or `Meta`).

**Not built:** the evidence-threshold rewrite of a belief on the slow clock, and the
provenance marker that would distinguish it from an authoring write; nothing in npcd weighs
evidence against a belief yet, so a belief reads as having no disconfirmation until it does.
The same holds for the extension-tool registry (Part VII), which would reject a tool that
declares the belief layer as a write target.

```
   AUTHORING PLANE (operator / GUI / API / world sim)
        │  may write: every layer, including beliefs
        ▼
   ┌─────────────────────────────────────────────┐
   │  SUBSTRATE                                  │
   └─────────────────────────────────────────────┘
        ▲  may write: every layer EXCEPT beliefs
        │  may read:  every layer
   ACTION PLANE (the NPC's own decode → tool calls)
        │
        └── beliefs change here only via the
            evidence-threshold process on the slow clock
```

Relationships have no such restriction on either plane — a relationship is a calibration
trajectory that is *supposed* to move easily. The asymmetry between the two layers is the
point of having both.

---

## Part VII — Tools

### The generic catalog

Every NPC gets a base vocabulary: the acts the mind document's fan-out produces, with
speech among them rather than beside them — dialogue is a tool call, which is what welds the
conversational surface to ground truth. They are `Tool` constants in
`npcd/src/engine/tools/act_tools.rs` and `npcd/src/engine/acts/`, each carrying a `Plane`
(what it changes), an availability, its parameters, worked examples and the modes it runs in
(`engine/tools/types.rs`):

| Category | Acts |
|---|---|
| Speech | `tell`, `ask`, `whisper`, `shout` |
| Movement | `move_to`, `follow`, `focus`, `recall`, `lift_call`, `lift_use` |
| Gesture | `gesture` |
| Attention and thought | `reflect`, `scan`, `read` |
| Things | `give`, `equip`, `use`, `gather`, `claim`, `release`, `post_notice` |
| Messaging | `reach_out`, `message`, `reply`, `invite`, `open_group`, `send_image` (**instant-message mode only**) |
| Machines, fighting and work | `operate`, `engage`, `command_tower`, `produce`, `promise`, `remind`, `record_verdict`, `sign_off`, `invoke` |
| Agenda | `mission_add`, `mission_edit`, `mission_cancel`, `mission_done` |
| Meta | `sleep` |

Speech is append-only and conflict-free (`Plane::Speech`); world-mutating acts commit
through an arbiter carrying the world-version they reasoned over (`Plane::World`), per the
mind document's two commit paths — except claim-shaped acts, which are compare-and-swap with
a typed refusal (Part V-bis). `Plane::Internal` writes only the character's own non-belief
layers, and `Plane::Meta` changes only the loop's own scheduling.

*Replaced design:* the first catalog was a fixed list (`speak`, `face`, `flee`, `observe`,
`listen`, `inspect`, `greet`, `offer`, `refuse`, `threaten`, `note_concern`, `set_intent`,
`broadcast_strategy`, `wait`, `end_interaction`). The built catalog grew from the worlds'
needs instead; speech is `tell`/`ask`/`whisper`/`shout`, and an interaction ends by idle or
by hand through the API, not by an act of the character's.

### Availability is a product of location

The catalog above is offered whole to a bare NPC in an unmodelled world, and there that is right. In a
world with places, it is not: **what an NPC can do is computed from where its body is.**
Tools hang on the things standing in a room — a terminal, a board, a table — so walking away
takes them with you, a corridor offers none, and a tool the NPC is not standing next to is
never offered and cannot be reasoned about wrongly. A few affordances belong to the area
rather than a thing in it; instant travel is one.

Two consequences:

- `GET /v1/tools` remains the registry. **What an NPC may call this turn is a different
  question** and is answered per-NPC, from its location.
- Calibration is unaffected. A tool is calibrated once, at registration; location filters
  *availability*, not the examples that taught selection.

The same rule governs who may be addressed. The percept already names who is in the room, so
the addressee vocabulary is in context by construction, and addressing somebody who is not
there is refused rather than silently delivered. Talking *about* an absent person is
undirected speech with their name in the words.

Each part carries its own provenance text — what it is and what its tools do — which is
injected alongside the tools it offers. That text is authored beside the part, once, so
every room holding one describes it identically.

**Tools carry intent, not output.** `tell` takes an `intent` and a `manner`, not a sentence,
and `send_image` takes an `intent`, not an image prompt — each takes what the character
*means* to convey, and the narrator renders it into prose or into a scene prompt. This is the
mind document's "narrate acts, never fabricate" applied one level deeper: the mind decides
substance, the surface decides wording, and neither can produce what the other did not
license. The wire format is `candle-conversation::narrator`'s `NarratorInput` enum
(`docs/archived/npc_api_gui_design.md` §18 is the original argument).

`send_image` is absent from the catalog in `physical` mode rather than present-and-refused — a
character standing in front of you does not text you a photo, and the model should never be
invited to try. It takes the interlocutor's **unique name** as its target, validated against the
interaction.

### Extension with strongly-typed parameters

> **Not built.** npcd's acts are static `Tool` constants compiled into the daemon
> (`engine/tools/`, `engine/acts/`); there is no `NpcTool` trait, no `ToolRegistry::register`,
> and no dynamic registry. The design below is the plan of record for a framework consumer that
> must add a tool carrying state.

zend's tool system has exactly the right ergonomics and the wrong lifetime. `Tool` is a
trait with associated `Request: DeserializeOwned + JsonSchema + Validate`, `Response:
Serialize`, and `Error: ToolError`; `RegisteredTool::new::<T>()` is a `const` capturing
three function pointers and erasing the concrete types. The dispatch pipeline —
`from_value` → `validate()` → `run` → `to_value` — is exactly what an extension tool wants.

But `RegisteredTool` is a `Copy` struct of `fn` pointers in a static table. A framework
extension needs to capture state (a game handle, a channel, a database). So the engine adds
a **dynamic registry alongside the static one**, preserving the type discipline:

```rust
pub trait NpcTool: 'static {
    const NAME: &'static str;
    const DESCRIPTION: &'static str;
    type Request: DeserializeOwned + JsonSchema + Validate;
    type Response: Serialize;
    type Error: ToolError;
}

impl ToolRegistry {
    /// Register an extension tool. The JSON Schema the model sees is derived
    /// from `T::Request` via schemars — never hand-written, so the prompt and
    /// the parser cannot disagree.
    pub fn register<T: NpcTool>(
        &mut self,
        handler: impl Fn(&NpcToolCtx, T::Request) -> Result<T::Response, T::Error>
            + Send + Sync + 'static,
    ) -> Result<(), RegisterError>;
}
```

The closure is boxed into an `Arc<dyn Fn(&NpcToolCtx, &Value) -> Value + Send + Sync>` by a
generic shim running the parse/validate/run/serialize sequence — the same shim as
`tool_run::<T>`, differing only in that it closes over the handler instead of calling
`T::run`. The caller writes strongly-typed Rust; the erasure happens once, inside.

### The calibration constraint

One consequence must be stated because it is easy to miss and expensive to discover late.
zend's tool *selection* quality comes from calibration: each tool definition carries
`examples` — ChatML trajectories with `<|projection|>` markers — prefilled at startup into a
reserved calibration layer to seed the wide-Q reference substrate. A tool with no examples
is uncalibrated and selects worse.

In npcd an act is calibrated by the worked `examples` authored on its `Tool` constant, which
teach the choice between neighbouring acts. `POST /v1/tools/calibrate?tenant=npcd` answers
`409 calibrated_by_examples` (`docs/shared_model_host.md` §3.5), and the catalog reports each
act's `calibrated` flag and `examples` count.

**Not built:** for the dynamic registry above, `register` would accept optional examples, a
tool registered before the calibration phase would be calibrated with the rest, one registered
after the engine is live would be usable but uncalibrated until the next pass, and
registration would return whether the tool was calibrated.

---

## Part VIII — The environment simulator

> **Status.** Built: the `environment` layer (a sliding window of scene continuity,
> `recent: 24`, `window` 6,000 in `npcd/projection.yaml`) and the deterministic hosted world
> (Part V-bis) that `engine::environment` reads to deliver every character's percept and
> changes. **Not built:** the language-model environment simulator described below — its own
> conversation and system prompt, its per-NPC toggle with the GUI and API defaults, and its
> refusal for a bound NPC.

An NPC acts on a world. During authoring, and during any run where no external world
simulation is attached, there needs to be something that answers *what happened next*. The
environment simulator is that something.

It is **its own conversation with its own system prompt** — not a role the NPC plays, and
not a second mind with a substrate. It is a bounded, sliding-window conversation:

- Its own layer (`environment`) with `Sequence { recent: N }` — a sliding window, no
  historical top-k, because the environment's job is continuity of the immediate scene, not
  recall of everything that ever happened. Long-run world memory belongs to the `world`
  layer, which the simulator writes into.
- Its own system prompt, authored per world, describing the setting's physics, tone, and the
  rules for what may and may not change.
- Fed by the NPC's committed acts and by injected events; emits perception events back into
  the NPC's `perceive` path.

```
     NPC act stream ──▶ ENVIRONMENT SIM ──▶ perception events ──▶ NPC inbox
                        (own sysprompt,
                         sliding window)
                              ▲
                              └── injected world events (API / GUI)
```

It is **toggleable per NPC** and **defaults to on when an NPC is created through the GUI** —
because a character created in the GUI has no world attached and would otherwise perceive
nothing — and defaults to **off** when an NPC is created through the API, on the assumption
that an API caller has its own world simulation and does not want a second one inventing
events underneath it. This asymmetry is deliberate and is the one place the GUI and API
defaults intentionally differ.

### It is off, not defaulted off, for a bound world

There is a third case, and it is a refusal rather than a default. An NPC bound to a hosted
world (Part V-bis) has a **deterministic** simulator already: the world knows where every
body is, what is claimed, and what just happened, and it computes those answers rather than
inventing them. A language model narrating what happened next on top of that is a second
arbiter over one state, and the two will disagree — silently, in prose, at the exact points
that matter.

So for a bound NPC the simulator is unavailable and enabling it is refused. **A deterministic
world wins outright**, which is the answer to the last of Part XVI's open questions for every
case where one exists.

The simulator runs at the same tick as its NPC and never blocks it: it consumes the act
stream after commit, so a slow environment step delays the *next* perception batch rather
than the current decode.

---

## Part IX — Templating

**Built.** A collection the schema's `system_prompt` declares with `sections: []` is
folder-backed: npcd fills it at startup from the mind's folders — `<mind>/personalities/`,
`<mind>/responses/` and `<mind>/moods/` (`npcd/projection.yaml`, `npcd/src/collections.rs`).
Each response or mood file is one section — `id`, `category`, `description`, `template`,
`examples` — whose `template` is installed as the section's content and whose `examples` train
its selection. Responses and moods are ingested untagged, so every world shares both the text
and its KV. zend's own loader is `zend/src/response_section.rs`, which validates a file and
substitutes `{CHAR_NAME}`/`{USER_NAME}`.

**Not built.** The three changes below are the plan of record; the sourcing is the mind's
folders only, and the library `GET /v1/world/:id/collections` serves is the same for every
world.

1. **Sources are explicit.** A collection may be sourced from a path, from an embedded
   default set, or from templates passed directly over the API — so a caller embedding the
   crate can supply a whole template set without touching the filesystem.

   ```rust
   pub enum TemplateSource {
       Path(PathBuf),
       Embedded(&'static Dir<'static>),
       Inline(Vec<ResponseSection>),
   }
   ```

2. **The substitution vocabulary grows** beyond `{CHAR_NAME}`/`{USER_NAME}` to the NPC's
   resolved scope chain — personality, world, and the interlocutor of the current interaction.
   Substitution stays a flat string replace over a closed, validated key set; it does not
   become an expression language.

3. **Templates are per-world overridable.** A world may ship its own `responses/` and
   `moods/` that shadow the defaults, because tone is world-specific and a merchant
   negotiation reads differently in two settings.

---

## Part X — The crate refactor

> **Status: Not built. Plan of record.** None of the modules below has moved: the
> `templates`, `runtime` and `tools` modules do not exist in `candle-conversation`
> (`candle-conversation/src/`), and the listed files are still in `zend`
> (`zend/src/response_section.rs`, `chatml.rs`, `conv_files.rs`, `loading.rs`,
> `turn_sink.rs`, `projection_event.rs`, `refresh_ctx.rs`, `tools/catalog.rs`;
> `IdentityBuilders` in `zend/src/session/builders.rs`). `ScopeBuilders` does not
> exist; `npcd` builds its projections through its own `engine/schema.rs` and its
> bearings scope (`docs/npcd_worlds_and_layers.md` §4) rather than a generalised
> scope resolver. What was built instead of the shared-crate move is the `host`
> crate (below) and `npc-map`.

The requirement is that everything reusable in zend moves into `candle-conversation` and is
shared. This is the concrete inventory.

### Moves to `candle-conversation`

| From | To | What it is |
|---|---|---|
| `zend/src/response_section.rs` | `::templates` | the templating engine — sections, examples, substitution, install |
| `zend/src/tool_def/mod.rs` | `::tools::def` | YAML tool definitions, `json_line`, calibration markers |
| `zend/src/tools/catalog.rs` | `::tools::catalog` | catalog install into a collection |
| `zend/src/chatml.rs` | `::runtime::chatml` | ChatML rendering |
| `zend/src/loading.rs` | `::runtime::loading` | load-state machine |
| `zend/src/turn_sink.rs` | `::runtime::turn_sink` | turn sink |
| `zend/src/projection_event.rs` | `::runtime::events` | projection events |
| `zend/src/refresh_ctx.rs` | `::runtime::refresh` | refresh context |
| `zend/src/conv_files.rs` | `::runtime::files` | attachment store |
| `InferenceState` core (`session/mod.rs`) | `::runtime::inference` | model + sequence + streaming |
| `IdentityBuilders` (`session/builders.rs`) | `::projection::scope` | **generalised to `ScopeBuilders`** |

Model acquisition, the log bus and the process's own setup went to the `host` crate instead,
which both daemons run in (`docs/shared_model_host.md`); the VRAM-adaptive quant choice was
deleted, since every daemon runs one prescribed model.

`IdentityBuilders` is the most valuable of these. Generalised from a single identity name to
a scope chain, and from two collections to an arbitrary declared set, it becomes the engine's
scope resolver — carrying its three-state discipline and its per-key builder cache with it.

### Not a move: `npc-map`

`npc-map` is a new peer crate rather than anything relocated. It depends on nothing in the
conversation stack — no model, no substrate, no projection — which is what lets it be
exercised exhaustively without a GPU. `npcd` depends on it; `candle-conversation` does not.
The direction of that arrow is the point: a world does not know it is being perceived by a
language model.

### Stays in zend

`code_read/`, `repo_scan/`, `raw_read/`, `ingest*.rs`, and the
coding-assistant halves of `session/` and `api/`. These are workspace-and-code specific and
have no NPC counterpart.

### The test that keeps it honest

The refactor is only real if zend still works. `zend` is converted to a consumer of the moved
modules in the same change, and its existing behaviour is the regression test. A module that
cannot be moved without a zend-specific shim is a module that was not actually generic — the
shim is the signal to stop and reconsider, not to proceed.

`tree_gen` and the `characters/` fixtures are slated for removal once the NPC engine can
generate a life timeline natively; until then they stay, since `bramble_tree.yaml` is the only
worked example of a character's history materialised as substrate turns.

---

## Part XI — API surface

Versioned under `/v1`, mirroring zend's conventions. `{id}` is the character's wire id — the
base-36 string every response carries as `npc_id`, never a decimal number — and every route that
names one resolves it through the same ownership check (`engine::owned`/`owned_by`), so an
unparseable id and somebody else's id are the same 404.

```
  NPC lifecycle
    POST   /v1/npc                          create (personality, world, name, seed state)
    GET    /v1/npc                          list
    GET    /v1/npc/{id}                     full state
    PATCH  /v1/npc/{id}                     update core fields
    DELETE /v1/npc/{id}                     tombstone

  Perception
    POST   /v1/npc/{id}/perceive            batched events — Not built: after the ownership
                                            check it answers 503 no_engine (Part V)

  Worlds  (authored documents; the binding of Part V-bis is the runtime's)
    GET    /v1/world                        list                              (unauthenticated)
    GET    /v1/world/{id}                   one world's document              (unauthenticated)
    GET    /v1/world/{id}/collections       the response and mood libraries   (unauthenticated)
    PUT    /v1/world/{id}                   write the document                (admin)
    DELETE /v1/world/{id}                   remove it                         (admin)
    PUT    /v1/world/{id}/time              the narrative clock               (admin)
    GET/POST /v1/world/{id}/channel         the world's channel: read, post
    POST   /v1/world/{id}/posting           write on a surface in a room

  State (authoring plane)
    GET    /v1/npc/{id}/relationships       list
    PUT    /v1/npc/{id}/relationships/{e}   set/adjust
    GET    /v1/npc/{id}/beliefs             list
    PUT    /v1/npc/{id}/beliefs/{b}         authoring write
    DELETE /v1/npc/{id}/beliefs/{b}         remove one
    GET    /v1/npc/{id}/agency              missions, strategies, sub-goals
    PUT    /v1/npc/{id}/agency/{s}          set one
    GET    /v1/npc/{id}/memory              Not built: answers an empty page with
                                            engine_connected false

  Interactions  (Part IV)
    POST   /v1/npc/{id}/interaction         open (mode: physical | instant_message)
    GET    /v1/npc/{id}/interaction         its live sessions
    GET    /v1/interaction/{ix}             one session
    POST   /v1/interaction/{ix}/inject      a line from the person into the character's world
    GET    /v1/interaction/{ix}/stream      SSE: open, then act and tick frames
    DELETE /v1/interaction/{ix}             end explicitly

  Operator writes  (owner only — 404 for a character that is not yours)
    POST   /v1/npc/{id}/direct              a line spoken into its world: text, speaker, salience, to
    POST   /v1/npc/{id}/pulse               a `/` command: { "line": "/say …" }
    GET    /v1/npc/{id}/window              the verbatim tail it is carrying into its next decode
    POST   /v1/npc/{id}/mission             lodge a mission (start: carry it at once)
    GET    /v1/npc/{id}/mission             the open mission, or the last one finished
                                            (the console's Mission tab polls it: the ask, the
                                            steps with their ticks, the answer and the report)
    POST   /v1/npc/{id}/mission/cancel      call it off

  Environment  (Part VIII)
    Not built: no `/v1/npc/{id}/environment` routes exist.

  Tools  (the host's, `docs/shared_model_host.md` §3.5)
    GET    /v1/tools                        every catalog, npcd's under tenant npcd
    POST   /v1/tools/calibrate?tenant=npcd  409 calibrated_by_examples

  Introspection  (mirrors zend's /v1/substrate/*)
    GET    /v1/npc/{id}/substrate           layer occupancy for this NPC
    GET    /v1/npc/{id}/substrate/layer/{n} conversations in one layer, newest first
    GET    /v1/npc/{id}/projection          Not built: 404 no_projection
    GET    /v1/npc/{id}/monitor             Not built: a null band, engine_connected false
    GET    /v1/status, /v1/telemetry        daemon-wide (the host's)
```

### The interaction stream

`GET /v1/interaction/{ix}/stream` is an SSE endpoint carrying one stream of the character's
acts, polled off the scheduler's own ring (every 500 ms) rather than pushed from the decode
loop, so it cannot disagree with the Pulse view. Frames:

```
  event: open     ← once: interaction_id, mode, resume_from
  event: act      ← per act: act_id, tick, tool, intent, world_ms
  event: tick     ← at the close of each tick: tick, acts
  event: state    ← { "state": "ended" } when the session goes quiet; the stream then ends
```

`?since=<tick>` resumes an attachment where a console left off (a fresh attachment starts at
the newest tick). Holding the stream open counts as being in the room: it keeps the session
from going idle (`Interactions::attended`).

*Replaced design:* the first design carried a second event kind, `narration`, at tick close —
the woven summary of the elapsed window — so a client could render acts live and the narration
when it arrived. The daemon renders an act as its own line rather than producing a separate
account afterwards, so a `narration` frame would be prose nothing wrote.

### Introspection is a first-class product surface

zend already exposes `/v1/substrate`, `/v1/substrate/zend/layer/:name`,
`/v1/substrate/zend/timeline/:tl` and a `project` endpoint, and the GUI renders them. For NPCs
this matters more, not less: the mind document says every open question is a calibration
question answerable only by watching real runs, and `/v1/npc/{id}/projection` — *what did
this NPC actually gather on that tick* — is the instrument that makes that possible. Built
today: the layer views (`/v1/npc/{id}/substrate`, `/v1/substrate/npcd/…`) and the Pulse feed
(`/v1/pulse`); **not built:** the per-tick projection record, which answers
`404 no_projection`.

---

## Part XII — GUI

The GUI manages many NPCs and is a pure API client: the console in `web/content/npcd/`,
served at `bot.tokera.com` and compiled into the daemon (`docs/shared_model_host.md` §3.4).
Its screens follow the substrate rather than inventing an organisation:

- **Roster** (`pages/roster.js`) — every NPC, personality, world and monitor health at a
  glance.
- **NPC detail** (`pages/npc.js`) — the layers as browsable streams, with the authoring plane
  exposed: edit relationships, author beliefs, adjust modulation parameters; tabs for
  projection and monitor beside them.
- **Interaction console** — open an interaction in a chosen mode (`physical` or
  `instant_message`), inject, and watch the act stream (`lib/sessions.js`).
- **Beside them:** `pages/pulse.js` (the cast's loop as an instrument), `substrate.js`,
  `system.js`, `tools.js`, `worlds.js`, `personalities.js`, `mind.js`, `operations.js`,
  `life.js`, `images.js`, `logs.js`, `owners.js`, `create.js`, `profile.js`, `probe.js`,
  `landing.js`.

**Not built:** the environment panel (toggle the simulator, edit its system prompt, inject
world events), since there is no simulator (Part VIII); and the data behind the projection
inspector (what was gathered, dropped and won the budget on a tick) and the monitor (the
narration/substrate overlap metric with its expressive band), whose routes answer absent
values until the engine records them (Part XI).

---

## Part XIII — What is genuinely new

Almost everything above is assembly. Three things are not, and they are where the risk
concentrates.

**The tick loop.** zend has no counterpart: it is driven from outside by HTTP, whereas an NPC
drives itself. The loop — drain, gather, decode one step, fan out — is new code, and with it
the salience-gated tick, preemption on high-salience events, the heartbeat whose interval is
the NPC's idle metabolism, and the scheduler that batches across all NPCs with pending
events. The existing scheduler (`candle-conversation::scheduler`, with admission
control) is the right substrate for it, but the loop above it is new.

Two amendments to the mind document's version of it, both from Part V:

- **The world clock is a separate clock.** Many NPCs share one world, so no NPC can drive
  it; a world driver advances it on a regular interval, and journeys advance there rather
  than on any mind's tick. A body deep in a tool sequence keeps moving — you do not stop
  walking because you are thinking.
  World time is milliseconds since 1970-01-01 in the world's own calendar. The
  world's `time:` block carries an anchor, a scale, a pause flag and a
  `year_offset` (whole years added to the reading, so a world can sit in the
  year its setting requires — the offset is a constant, so the clock stays
  monotonic). Everything that needs the time asks `Runtime::world_ms(npc_id)`
  (a lock-free read of `world_clocks::WorldClocks`, built from each world's
  `clock::Clock`) and formats it through `clock::WorldTime`; journal stamps,
  wake and day-roll prose, and the stamps on perceived events all come from
  there, never from a step counter.
- **"Blocked costs nothing" becomes "a body nothing happened to costs nothing."** A high-pace
  NPC never blocks, so the saving cannot come from the inbox being empty. It comes from the
  percept being deterministic: an unchanged situation re-renders to identical tokens, so
  there is nothing to prefill and the gate is on *what kind of turn this is*, not on whether
  to take one at all. That distinction is per-NPC — a Maker has a high pace floor, a guard at
  his post does not — and it is what pays for the floor.

**The evidence-threshold belief process.** Slow-clock accumulation of disconfirming events
against a per-frame threshold — the only writer on the action plane's forbidden layer.
**Not built** (Part VI): beliefs are written by the authoring plane alone.

**The metacognition monitor.** N-gram / mutual-information overlap between the narration
stream and the substrate streams, computed outside the gather. Cheap, but new, and the only
instrument for the failure mode the architecture cannot prevent structurally. **Not built:**
`GET /v1/npc/{id}/monitor` answers a null band.

The tick loop, the world clock, the hosted worlds and the percept delivery are built and run;
so are substrate, projection, templating from the mind's folders, streaming, persistence and
model loading. The pieces marked Not built in Parts V, VI, VII, VIII, IX and XI are the
exceptions.

---

## Part XIV — The test harness

> **Status: Not built. Plan of record.** There is no `tests/harness.rs`, no shared
> `OnceLock` engine and no `deep-tests` feature. `candle-conversation/tests/` is 25
> separate test binaries, as this part describes it, and `npcd/tests/` holds its
> own binaries (`drafts.rs`, `effector.rs`, `makers.rs`, `pulse_routes.rs`,
> `tools.rs`, `vault.rs`, `worlds.rs`). The tier, budget and sizing figures below
> (suite times, test counts, token caps) are design targets, not measurements.

A system whose behaviour is "what the salience function selected" cannot be verified by reading
it. It needs a suite broad enough to cover every API and every interaction path, fast enough to
run constantly, and honest enough to execute real decodes rather than asserting against a fake.

The target shapes everything: **the whole suite in about a minute.**

### One binary, not fourteen

`candle-conversation/tests/` currently holds 25 separate `*.rs` files. Cargo compiles each into
its **own binary and runs it as its own process**, so a shared model would be loaded twenty-five
times. Any design that shares one load must therefore start here:

> The NPC suite is **one integration-test binary** — `tests/harness.rs` — with the suite's
> structure expressed as `mod` declarations inside it, not as sibling files in `tests/`.

This is a Cargo constraint rather than a preference, and it is the single most important
structural decision in the harness. Files under `tests/` are entry points; everything else is a
module beneath one of them.

### The shared engine, and the failure rule

```rust
static ENGINE: OnceLock<Result<Arc<TestEngine>, String>> = OnceLock::new();

/// Every GPU-backed test's first line. The first caller loads; the rest wait
/// on the same `OnceLock` and share it.
pub fn engine() -> &'static TestEngine {
    match ENGINE.get_or_init(TestEngine::load) {
        Ok(e) => e,
        Err(why) => panic!("engine load failed — every engine test fails: {why}"),
    }
}
```

`OnceLock` gives the required semantics exactly: cargo's harness runs tests as threads within
one process, the first to call `engine()` performs the load while the others block, and a load
failure is stored and re-panicked for every subsequent caller. **If loading fails, all engine
tests fail** — with the root cause in each message rather than a cascade of unrelated errors.

The load itself is deliberately the suite's dominant cost and is paid once.

### Three tiers

| Tier | Needs a GPU | Count | Budget |
|---|---|---|---|
| **Pure** | no | most | milliseconds, total |
| **Engine** | yes | many | the bulk of the minute |
| **Deep** | yes, opt-in | few | excluded by default |

**Pure tests need no engine at all** and must not touch it: scope resolution and the three-state
`Named/Empty/Unscoped` discipline, tag-filter semantics, the slash-command parser against its
shared corpus, JSON Schema derivation, id derivation and domain separation, observability
envelopes per mode, error mapping. These are the majority of the suite and they run on a machine
with no CUDA card — which matters, because CI probably has none.

**Deep tests** — a full consolidation fold, a real image generation, a long-context projection —
are gated behind `--features deep-tests` and excluded from the default run. They exist, they are
run before a release, and they are not allowed to cost the minute.

### Making decodes cheap without making them fake

The suite executes real prefills and decodes. Four levers keep that affordable:

- **A tiny model.** `Model::Qwen2_0_5B` is already in the registry, documented as "tiny, great
  for CI and testing (~0.4 GB)". It loads in a second or two and decodes fast enough that
  thousands of short generations fit the budget.
- **Token caps.** Engine tests assert on structure, so they decode a handful of tokens, not a
  reply. `max_tokens: 8` is a normal ceiling.
- **Greedy sampling.** Temperature zero everywhere, so a test that *does* compare output has a
  fighting chance of stability.
- **Constrained decode where shape is the assertion.** For tool-selection and command paths, the
  stencil machinery already forces well-formed output, so the test verifies routing rather than
  prose quality.

### Mocking the substrate by forking a real one

The naive approach — a fake substrate returning canned turns — is both slow to build and
guaranteed to drift from the real one. The engine already has a better primitive:

> Build **one** base substrate for the suite, prefilled and sealed. Every test calls
> `fork_resuming` onto a fresh timeline and inherits it by reference.

This is the production path (§IV), so a test's substrate cannot diverge from a real one. It is
also nearly free: a fork shares the parent's sealed KV prefix and diverges only at its suffix,
which is the same property that makes the popular NPC cheap. The suite's fixture cost is one
prefill of a few hundred tokens, amortised across every test that needs history.

Three supporting mechanisms, all already present:

- **Transient timelines.** The substrate's `transient_timelines` set marks a timeline that is
  never reloaded and carries no redo-log marker. Tests use them, so the suite does no persistence
  I/O and leaves no state between runs.
- **Fixture depth by construction.** A test needing a thousand-turn memory does not generate a
  thousand turns; it appends sealed turns with known token counts through the test-helpers
  surface, so gather and budget behaviour can be exercised at depth without paying for depth.
- **`test-helpers`.** `candle-conversation` already ships the feature (`for_test` id
  constructors and friends). The harness extends it rather than inventing a parallel path.

The rule that keeps this honest: **fixtures may fabricate *content*, never *mechanism*.** A test
may hand the substrate a turn that no model produced. It may not stub the gather, the projection,
the scope filter, or the tick — those are the things under test.

### Parallelism is the product's own workload

Cargo runs tests concurrently by default, and on a single GPU that would normally be a problem.
Here it is the opposite:

> Concurrent tests are concurrent conversations, which is exactly the workload the scheduler is
> built for. The suite exercises wave batching, admission control and fair scheduling **by
> construction**, every time it runs.

A suite of two hundred concurrent short generations is a small load test that happens to also
assert correctness. It is also the cheapest continuous check that the batching claim — that
concurrency is nearly free — still holds.

Two constraints follow. Each test must use a **small KV budget**, or concurrency exhausts VRAM
rather than exercising it. And tests must be **independent**: each on its own NPC and its own
forked timeline, with nothing shared but the engine and the read-only base substrate. A test
that mutates global engine state serialises the whole suite and will be the reason the minute
becomes five.

### Determinism: assert invariants, not prose

Batch composition varies between runs, so the same prompt may not produce byte-identical output.
Tests therefore assert on structure:

- an act was emitted, with the expected tool and a non-empty intent
- the projection selected from the expected layers, within budget
- a belief's disconfirmation rose, and its confidence did not
- an unknown `NpcId` gathered exactly zero turns
- a hidden NPC is absent without a tag filter and present with one

Where output text genuinely matters — the narrator rendering a `Say` — the assertion is a
property (non-empty, in-character name present, no leaked control tokens) rather than an exact
string.

### The image module is stubbed by default

Loading a diffusion model would blow the budget on its own. The harness registers a **stub image
backend** returning a fixed small PNG immediately, so every path around generation — queueing,
the misc-work drain, `send_image` argument validation, regeneration on description change,
portrait state transitions in the API — is fully covered without a diffusion model present. One
`deep-tests` case does a real generation to keep the stub honest.

### The budget

```
  engine load (Qwen2-0.5B)      ~2 s
  base substrate fixture        ~1 s      one prefill, shared
  ~40 pure test modules         <1 s      no GPU
  ~200 engine tests             ~30 s     concurrent, ≤8 tokens each
  teardown                      ~1 s
  ────────────────────────────────────
  total                         ~35 s     against a 60 s target
```

The headroom is deliberate. It is what pays for the suite doubling in size before anyone has to
think about this again.

### What must never be mocked

Three things are the reason the harness exists, and stubbing any of them would leave the suite
asserting that the mocks work:

1. **Scope isolation.** NPC A must never gather NPC B's turns, and an unresolved id must scope to
   empty. This is tested against the real projection, at depth, concurrently — because the leak
   it guards against is a real one that already happened once at section level.
2. **The two planes.** The action plane must have no path to the belief layer. The test attempts
   the write through a tool context and asserts `422`, against the real registry.
3. **The tick loop.** Salience gating, preemption and the quantum boundary are behaviour, not
   plumbing.

---

## Part XV — Phasing

> **Status.** Step 1 (the refactor) and step 3 (the shared harness) are **Not
> built** (Parts X and XIV). Step 4's `ScopeBuilders` is **Not built**; scope is
> resolved by `npcd`'s own schema and bearings. `npcd` boots, serves its `/v1`
> routes and has a tick scheduler (`npcd/src/engine/tick/`), so step 2 and the
> tick loop of step 8 exist. Steps 5–7 and 9–11 (interactions, perception and
> authoring, tools, the environment simulator, the slow clocks and the monitor,
> the GUI) were not individually re-verified against the code in this pass, and
> no status is claimed for them.

1. **Refactor.** Move the shared modules to `candle-conversation`, convert zend to a consumer,
   keep zend green. No NPC code yet. This is the change that de-risks everything after it.
2. **Skeleton.** `npcd` boots, loads a model, serves `/v1/status`, spawns one NPC from an
   personality, answers `/v1/npc/{id}/substrate`. No tick loop — turns submitted manually.
3. **The harness.** `tests/harness.rs` as the single binary, the shared-engine `OnceLock`, the
   base-substrate fixture, and the pure tier. Built here rather than later, because from step 4
   onward every phase's acceptance criterion is a test in it — and a harness retrofitted after
   twenty features is a harness nobody trusts (Part XIV).
4. **Scope.** `ScopeBuilders` generalised; the NPC schema authored; the isolation test
   (unknown `NpcId` gathers nothing; NPC A never gathers NPC B's turns) passing before any
   behaviour is built on top.
5. **Interactions.** Fork-per-interaction, the four modes, the two-stream SSE, the idle reaper.
6. **Perception + authoring.** The world binding and the three-way split (Part V), the
   environment-placed section, batched perceive for unbound NPCs, the state endpoints, the
   two-plane write discipline.
7. **Tools.** Generic catalog, dynamic registry, calibration pass.
8. **The tick loop.** Salience-gated ticks, preemption, heartbeat, multi-NPC batching.
9. **Environment simulator.**
10. **Slow clocks.** Evidence-threshold beliefs, daydream/sleep consolidation, the monitor.
11. **GUI.**

Steps 1–4 are the ones worth being slow about. A scope leak found at step 10 is a rewrite;
found at step 3 it is a test.

---

## Part XVI — Open questions

**RESOLVED — the personality is prefix only.** `PersonalityId` addresses a shared CoW prefix and
never filters turns; **`NpcId` is the only number in the turn filter.** Doctrine therefore lives
in the surfaced prompt rather than as substrate content, and `ScopeBuilders` resolves a single
key rather than a pair. This keeps the scope resolver as narrow as possible, which matters
because it is the one place a leak would put NPC A's life in NPC B's head. If personality-level
*turns* are ever genuinely needed, that is a schema change with its own isolation test, not a
widening of the filter.

**How much of a tick is one decode?** The mind document says "decode one cognitive step".
Whether a step is one tool call, one sentence, or one bounded multi-call fan-out determines
the tick's cost and the narration's granularity, and is not settled by the design.

Movement answers it for one case and the answer may generalise: a tick is one *intent*, and
the intent is carried out at the world's pace over as many ticks as it costs. The NPC decides
where to go; it does not decide each doorway.

**RESOLVED — a deterministic world beats a narrated one.** Part XVI previously left open what
happens when an external world simulation and the environment simulator are both attached.
Where the world is hosted and deterministic (Part V-bis) the simulator is refused, not
defaulted off: two arbiters over one state disagree silently, in prose, at the points that
matter most. The question survives only between two *narrating* sources, which is a
configuration nobody has asked for.

**Where do modulation parameters live?** Affect, threat and curiosity are weights on selection
rather than streams. The projection has per-layer budgets and score thresholds; whether
modulation is expressed as runtime overrides on those, or as a separate bias term in the
salience function, is an implementation choice with different calibration surfaces.

**Does the environment simulator share the NPC's model instance?** Sharing is cheaper and
keeps one KV economy; separating gives it its own tuning. The sliding-window design assumes
sharing, but this is untested.

**What is the world simulator's authority over perception?** When an external world sim and
the environment simulator are both attached, one of them must lose. The current answer is
that the environment simulator defaults off under API creation for exactly this reason, but
the conflict is deferred, not resolved.
