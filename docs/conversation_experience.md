# Learning selection from conversations

Status: **design, being iterated; nothing built** (2026-12-26). It changes how
`docs/calibration_experience.md` gathers experience: instead of a run for each
section's questions, a few hundred ordinary conversations chosen to walk the
connections selection misses, and after them every conversation held. That
document's records (§2.1) and live proposals (§4) are what this builds on.

This document is in the knowledge base. It names no battery question, answer or
answer file, and neither may any task or record made under it.

Figures marked **[E]** are estimates, to be replaced by the pilot's.

---

## 1. The idea

Selection finds a file well when the question's words resemble it, and badly when
the answer is some hops away. In the probe of `calibration_experience.md` §1 it
missed the answer file for 21% of direct questions, 29% of transitive ones and 42%
of architectural ones. The hops are what a conversation walks: it reads, names what
it lacks, and opens the next thing.

So the conversations teach the hops:

- **One mechanism.** A calibration conversation is an ordinary conversation. What it
  leaves is what any conversation leaves, kept the same way and read the same way.
- **A small calibration set** starts it off, chosen to cover what selection misses.
- **Everyday conversations keep it learning.**
- **A marker** on the calibration set lets a holdout test read that set and nothing
  else.

**Capture comes first.** A selection routine can be rewritten and scored again in
minutes over what was recorded. What was not recorded means running the
conversations again. So the order is: the record (§4), the conversations (§5, §6),
then the routines (§8).

## 2. What there is, and what changes

| | Today | Here |
|---|---|---|
| What runs | two questions a section, about 37,000 runs, closed for their cost (`experience::phase::PHASE_OPEN`) | 300–500 conversations **[E]** |
| A run ends | as its answer begins | when its task is answered |
| A record | what was ranked and which of it was used, kept only if something was | also what was offered and passed over, with places and scores; kept either way (§4) |
| What teaches | all records folded into one table, with no note of whose each was | each record keeps its conversation, and a reader draws on those it may open (§3) |
| Holdout | the battery's own conversations never teach | the test names the one marked set it may read (§3.2) |
| Links between conversations | none | a child is forked from the point its question arose (§6) |

## 3. Who draws on what

### 3.1 The rule

| Reader | Draws on |
|---|---|
| **A holdout test** | conversations carrying the marker it names, and no others |
| **Everything else** | every conversation its parent conversation has access to |

A child conversation has its parent's scope and no more.

- **Filtered before scoring.** A conversation out of scope is never a candidate. One
  filtered after scoring would still have pushed others out of the results.
- **In one place.** Past conversations, experience and journals ask the same function
  for the set of conversations a reader may draw on. A route with a rule of its own
  is a route that can miss it.
- **Learned connections carry their source.** A connection found in a conversation
  belongs to it. They are added up as they are read, over the conversations that
  reader may draw on.

**The last is a fault today as well as a rule here.** The experience table keeps a
count from one section to another with no record of who it came from. A proposed
section is filtered by its reader's scope, so nothing is shown that should not be,
but one person's private work does steer what another is offered. No stored
experience should be opened to live use until its source is kept.

Diaries are never drawn on.

### 3.2 The marker

Each calibration conversation, and each child of one, carries a **calibration run
id** in its metadata: which run made it, not only that one did. A test names one id.

- Two runs can stand side by side and be compared.
- A set is retired by naming a newer one. Nothing has to be deleted first.
- The marker is written when the conversation is made, before its first turn, and
  is never added to one afterwards.
- A test that names no id, or one with no conversations, is refused. It does not
  fall back to the ordinary rule.

**The check.** Every answer of a holdout test records each conversation, record and
journal entry that contributed to its selection. After the run they are read back,
and one without the marker fails the run.

## 4. The record

At every point where selection chooses — a question's first reading, each reasoning
window, each tool call:

| Kept | Why |
|---|---|
| The signature, and the exact token span behind it | the key it is found by; the tokens let it be made again |
| What stood in the range, in order, and what the slot was reading hardest | where the reasoning stood |
| **Everything offered**: section, score at each phase, place, by which route | what a new routine is compared with |
| **What became of each**: read, opened, relied on in the answer, **or passed over** | the labels, good and bad |
| What a tool found that selection had not offered | the misses, worth most |
| What the reasoning said it lacked, and whether it was found | where a child starts (§6) |
| Each section's content hash and the repository's commit | what goes stale, and when |
| The versions of the model, the prompts, the signature and the selection dials | two records compared like for like |

And of each conversation: its parent and the point it was forked at, its calibration
run id if it has one, its owner and scope, its task and where the task came from,
its rounds, tokens and time, and **how it ended**: answered, gave up, or left a gap.

Two notes:

- **Being passed over is weak evidence.** A section may go unread because another
  already answered. A record keeps its place and its hit rate, so a routine can
  weigh that, and does not call it wrong.
- **A record with nothing used is kept.** Today it is dropped. It is a selection that
  failed, which is what is being looked for.

**Size.** Records at three-phase points are about a dozen a run
(`calibration_experience.md` §2.1). At 500 conversations of several rounds they are
a small part of the 460,000 that document allowed for.

## 5. Which conversations

### 5.1 From the map

**The map** is the connections of the code and documents, worked out with no model:

| Edge | From |
|---|---|
| Uses, calls, implements | static analysis of the code |
| Launches: host code to its kernel | the binding's names |
| Describes: a document to the code it names | paths and names in its text |
| Changed together | commits that touch both, large ones left out |

It is also the call table planned for the experience phase.

1. **Ask selection for each edge.** From one end's text, does it offer the other? This
   is a scan with no decode. What it finds already needs no conversation.
2. **Take the misses, and choose walks** through the map that cover the most of them,
   the heaviest first: an edge weighs more when much depends on it.
3. **Write each walk as a task**, by a template for its kind: trace this from here to
   there, what must change if this does, which code must agree with this layout,
   where would this failure start. A task names where the walk starts and what is
   wanted, never the files between.

The walk is known, so a finished conversation can be checked against it: which edges
it found, which it missed, and which it found that the map does not hold.

### 5.2 From the model

The map cannot ask how parts fit together or why. Zen's model writes these from the
documents and the map: broad questions, about a subsystem or an idea and not a name.

About two in three tasks come from the map and one in three from the model, to
start. The pilot's figures move it.

### 5.3 Kept apart from the battery

- **The writer never sees the battery**, its answers or its results. Tasks are written
  by Zen's model and the templates, not by anyone who has read it.
- **A separate check drops** a task too close to a battery question, by its words and
  by its signature. It only drops. It never suggests one, and what it dropped is
  counted but not shown to the writer.
- **Files will overlap**, since both are about the same code. So a battery result is
  given in two parts: questions near the calibration set, by the answer files they
  share with its walks, and questions far from it. Gains on the near part alone are
  memory, not learning.
- **The set is fixed before the test.** Results do not choose what goes into it. A set
  changed after a result is a new run id.

## 6. The tree

- **The root** is a task.
- **A step** is a record: in this state of the reasoning, this was needed, and this met
  it.
- **A child** is a conversation forked where its parent named something it lacked and
  did not find it. It starts with its parent's context, and its question is the gap.
- **It stops** when a child adds no connection not already held, or at a depth or a
  count. A gap no child can fill is kept as a gap: it says a file or a document is
  missing.

Children run breadth first across all the trees, so a budget that runs out leaves
every tree partly grown and none untouched.

**Across trees it is a graph.** Trees reach the same sections by different ways. Seen
together:

- a connection found by several conversations counts for more than one found often in
  one;
- one whose section has changed since is stale, and is dropped or asked again;
- one that agrees with the map is confirmed; one that does not is kept, marked, and
  counts for less until another conversation finds it.

**The path is learned, not the conclusion.** What teaches is that this was needed here
and that met it. What the conversation concluded is not offered as fact.

## 7. Signatures and journals

| | Holds | For |
|---|---|---|
| **Signature** | how the reasoning looked when the need arose | finding it again |
| **Journal entry** | in words, what was needed, what met it and why they are connected, citing the turns | the model reading it, and a person checking it |

A calibration conversation keeps a journal as any does, under its marker. An entry is
offered with its connection, so what is brought in comes with its reason.

**When it is done** a conversation is either:

- **archived**, if it found a connection: out of the lists, still readable, still
  taught from; or
- **tombstoned**, if it added nothing. Its records of what was passed over are kept
  with the run first.

## 8. Then the routines

With the records held, a routine is scored without a decode:

1. Take each record's signature and the conversations its reader may draw on, less its
   own tree.
2. Run the routine, and compare what it offers with what was used and what a tool had
   to find.
3. Report found and missed by hop count and by kind of edge, with what it cost.

Leaving out a record's own tree is what keeps this honest: a conversation would
otherwise find its own answer.

**What this cannot see.** The records come from conversations led by today's selection,
so a routine that would have led the reasoning elsewhere is scored on a path it would
not have taken. Tools stay on, so a conversation can reach what it was not offered.
A routine that wins here is then tried live.

**Routines to try**, none chosen: by signature against past needs; by walking the graph
from what is being read; by journal text; and these together, weighed by how many
conversations agree.

## 9. Order

1. **The record** (§4), and each connection's source (§3.1).
2. **The rule and the marker** (§3), with the check that fails a test.
3. **The map** (§5.1), and selection asked for each edge.
4. **A pilot of 20 conversations**, with children. It must show that one routine can be
   scored from the records alone, that a holdout reads the marked set and nothing
   else, and what a conversation costs. What was not kept is found here.
5. **The set**, once knots and twigs (`docs/knots_and_twigs.md`) are settled and the
   sections are sealed again: how well a file is read decides what a conversation
   finds useful, and shapes its signatures.
6. **The routines** (§8), then the light battery on the marked set.

Steps 1 to 4 do not wait for knots and twigs.

**If reading changes after the set is made**, its tokens can be decoded again as they
stand to take new signatures. The path stays the one that was taken. It costs a
decode of every token, so it is a repair and not a plan.

**The cost [E].** The old runs went at about 140 an hour. If a conversation costs ten
of them, 500 take about a day and a half with the card full. The pilot measures it.

## 10. Open

- **When does a conversation in everyday use teach?** At once, or only once it has
  ended well? One that went wrong teaches a wrong path until then.
- **How long does a connection last?** Its section changing makes it stale. Whether age
  alone should is not known.
- **What counts as relied on in the answer?** Named in it is easy to see and too narrow.
  Read hard while the answer was written is broader and noisier.
- **Does a child keep its parent's whole context**, or only the reasoning up to the gap?
  The first is truer and costs more.
- **The budget:** trees, children to a tree, and depth.
- **What happens to the per-section runs** already built: removed, or kept for sections
  no walk reaches?
