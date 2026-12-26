# Learning selection from conversations

Status: **parked** (2026-12-27), built up to the choice of an arm. The record, the marker, the
rule, the windows kept whole, the map's tasks, the replay and the arms' harness are built. A set
of 57 conversations was gathered; no arm has won on it (§8.7). The walk is in selection for a
conversation held to a set (`experience.draws`), and for no other. It changes how
`docs/calibration_experience.md` gathers experience: instead of a run for each
section's questions, a few hundred ordinary conversations chosen to walk the
connections selection misses, and after them every conversation held. That
document's records (§2.1) and live proposals (§4) are what this builds on.

This document is in the knowledge base. It names no battery question, answer or
answer file, and neither may any task or record made under it.

Figures marked **[E]** are estimates, to be replaced by the first
batch's.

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
conversations again. So the record (§4) is right before any conversation runs. The
routine (§8) is then built while they run, not after (§9).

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
| **In the calibration set:** the window's keys and queries, as phases 2b and 3 read them | every arm of §8.5 can be tried without decoding again |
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
a small part of the 460,000 that document allowed for. The keys and queries are far larger
a record and are not sized yet. The first batch measures them.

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
start. The first batch's figures move it.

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

**A tree is one conversation.** Each gap it names is its next question, so a child has its
parent's whole context, its reasoning with it, and many trees run side by side. What
follows holds of its turns.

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

A calibration conversation keeps a journal as any does, under its marker. Its reads of the
knowledge base are answered by placing the sections, which costs no prefill
(`calibrate::experience::placement`), and it draws on no lessons itself, so what a walk
would have added can be told from what the phases found. An entry is
offered with its connection, so what is brought in comes with its reason.

**When it is done** a conversation is either:

- **archived**, if it found a connection: out of the lists, still readable, still
  taught from; or
- **tombstoned**, if it added nothing. Its records of what was passed over are kept
  with the run first.

## 8. Phase 1.5: the recursive routine

### 8.1 Where it goes

**Between phase 1 and phase 2** of selection (`provenance_selection_v2.md` §1). Phase 1
scans everything and keeps a pool of candidates, 30 to 300 files, strongest first. Phases
2 and 3 then read that pool closely. Phase 1.5 follows stored conversations to find
**strong candidates indirectly**, and gives them the places of the pool's **weakest**.

```
phase 1     scan all content             → a pool, strong to weak
phase 1.5   follow stored reasoning      → indirect candidates
            weakest of the pool out, strongest of these in
phase 2, 3  read the pool closely        → what is placed
```

| Why here | |
|---|---|
| Phase 1 matches words with words | a file some hops away never becomes a candidate, and no later phase can bring it back. In the probe, 29 of the 36 questions with no answer file placed were lost there (`calibration_experience.md` §1) |
| The pool keeps its size | phases 2 and 3 cost what they cost now. Phase 1.5 pays only for its own scans |
| Phase 1 is untouched | with no records, or none that match, the pool passes through as it is |
| Phase 1's strong finds are a place to start from | §8.2, the second way in |

**One hop of it is built**, in another place. A live reasoning window is scanned against
stored windows, and the 32 it most resembles vote for the sections that reasoning used
(`files/experience_table/by_signature.rs`). It runs only for reasoning, after the phases,
and joins what it finds below what they chose. Phase 1.5 takes its place.

### 8.2 Finding them

**Two ways in:**

- **By the words.** The question's window, or a reasoning window, is scanned against the
  records of the conversations this reader may draw on (§3). What it matches is reasoning
  that looked like this.
- **By the files.** Phase 1's strongest sections are looked up in the records: when
  reasoning stood on these, what did it need next? This is a table on the host and costs
  no scan. It works even when no earlier question was worded like this one.

**Then the recursion:**

1. **Collect** what the matched records used. These are indirect candidates.
2. **Step on.** Each record was followed by another in its conversation, or by a child.
   Those records' own stored signatures are the next probes, and what they stood on is
   looked up in turn.
3. **Repeat** until a hop brings nothing new, every path is under a floor, or a cap on
   hops is reached. The cap starts at three; the sweep sets it.

It follows how earlier reasoning went on without decoding any. A hop is one scan with
every probe in it.

**How a path is scored:**

```
path    = match at each hop, multiplied · decay for each hop
section = sum over its paths, over the root of how many records point to it
```

- Decay keeps a near find ahead of a far one unless several paths agree.
- The division is the experience table's: a section every path ends at does not crowd out
  the one wanted.
- A record is stepped through once, so a circle ends.
- Agreement counts by conversation, not by record (§6).

### 8.3 Who gives way

A direct score and an indirect one are not the same measure, so "weaker" needs one that
is. **The records give it: how often a candidate at this score turned out to be used.**
Each side's scores are read against that, from records outside the question's own tree,
and both become a chance of being needed.

Then:

1. **The head is kept.** The strongest direct candidates are never dropped, however strong
   the indirect ones are.
2. **Found both ways is stronger.** A weak direct candidate that the recursion also reaches
   moves up and is not dropped. This may be worth more than the swaps: it picks out which
   of the weak ones to believe.
3. **The rest is a swap.** The weakest direct candidate gives its place to the strongest
   indirect one, while the second's chance is higher by a margin.
4. **To a limit.** At most a share of the pool is replaced.

| Dial | What it does |
|---|---|
| The head | how much of the pool is safe |
| The margin | how much better an indirect candidate must be |
| The share | how much of the pool can turn over |
| Hops, decay, floor | how far it goes |

If no records say how good a score is, nothing is swapped. The dials have no values here;
§9 finds them.

**What a swap risks.** The one dropped may have been the answer. In phase 1 as measured,
84% of questions have an answer in the top 300 and 93% in the top 1,000, so weak places do
hold answers. Every trial therefore counts **what was lost** beside what was gained (§9.2).

### 8.4 Read fairly afterwards

**Phases 2 and 3 judge a file against the question, and an indirect file does not resemble
the question.** That is why phase 1 missed it. Judged so, it may be thrown out as soon as
it is let in, and phase 1.5 would do nothing.

How it should be read instead is not known, and neither is whether the recursion belongs
after phase 1 at all. Both are experiments (§8.5). §8.1 to §8.3 are the starting shape and
the first arm, not the answer.

**So a calibration record keeps everything any arm could need:** the window's signature, and
the keys and queries phases 2b and 3 read. They are too large to keep for every
conversation. For a few hundred they are affordable, and what is not kept can only be had
again by decoding. Everyday conversations keep what the winning arm uses.

Each candidate keeps the path that brought it, so a wrong one can be traced to its hop.

### 8.5 The experiments

Four questions, each with its arms. The first of each is where it starts.

**A. Where does the recursion go?**

| Arm | Recursion runs | For it | Against it |
|---|---|---|---|
| **A1** | after phase 1 | reaches furthest; all later phases can read what it finds | starts from the noisiest list |
| **A2** | after phase 2 | starts from cleaner files: the top file is an answer for 29% of questions after the locks, 9% before, and the top ten hold one for 59%, 54% before | what it finds has missed phase 2 |
| **A3** | after phase 3 | starts from the best there is | latest, and needs a pass of its own for what it finds |
| **A4** | in a loop: phases 1 and 2, step on, again | each hop is cleaned before the next | the dearest, a phase 2 a hop |
| **A5** | beside phase 1, from the words alone | adds least to the wait | loses the way in by files |

**B. How is an indirect candidate judged?**

| Arm | Phase 2 | Phase 3 | |
|---|---|---|---|
| **B1** | by the probe that found it | by the probe that found it | each in its own terms, then joined |
| **B2** | by the question | by the question | today's rule. If this holds up, nothing else is needed |
| **B3** | skipped | by the question | the locks match wording, which is what an indirect file lacks; attention may still know it |
| **B4** | skipped | by the probe that found it | |
| **B5** | skipped | skipped | placed by its path's chance, in seats kept for it |
| **B6** | **completely fair**: every candidate, direct or not, by the question and by every path's probe | the same | one contest and one set of rules, no candidate marked by how it was found |

B6 is the cleanest in principle. All candidates share one attention, so each is weighed
against all the others under each probe, and a file's score is what it draws over the
probes, each probe weighed by its path's chance and the question by one. A direct file can
gain by it too, when the stored reasoning wants it. It costs a pass a probe, so the probes
are capped.

**C. Who gives way?**

| Arm | |
|---|---|
| **C1** | the weakest are swapped, by chance of being needed (§8.3) |
| **C2** | nothing is dropped; the pool grows |
| **C3** | nothing is swapped; being found both ways only moves a candidate up |
| **C4** | a fixed number of seats, whatever the scores say |

**D. How does it step?**

| Arm | |
|---|---|
| **D1** | by words and by files |
| **D2** | by words alone |
| **D3** | by files alone, which needs no scan |
| **D4** | by the conversations' tree alone: from a record to its children, with no new match at each hop |
| **D5** | D1, and through the map's edges as well (§5.1) |

Each with one, two and three hops.

**And when:** at the first reading, at each reasoning window, or both. At the first reading
it adds to the wait for the first word, so its time is reported by itself.

**New ideas join as arms.** One is worth adding when it can be stated in a line and says
what would show it wrong.

### 8.6 Running them

All the arms together would be 5 × 6 × 4 × 5 before hops. They are not run together.

1. **Floor and ceiling first.** Today's selection is the floor. The ceiling is the needed
   files put straight into the pool, judged under each B. **This comes before any
   recursion is written**: it says how much a perfect phase 1.5 could give, and which B
   lets it. An arm of B that throws out files known to be needed is finished there.
2. **B, with the needed files put in**, then the best two carried on.
3. **A**, with those two.
4. **D**, then hops.
5. **C**, then its dials.
6. **The best of each question together**, with the next best of each swapped in one at a
   time. The arms affect one another, and this is where that shows.

**What each run costs.** Nothing here decodes a reply. The scans and the reading phases run
on the card from what the records hold, as they do at a live reprojection, so an arm is
scored over hundreds of records in minutes **[E]**, beside the conversations.

**Kept honest:**

- Every arm in a comparison reads the same snapshot, and no record reads its own tree.
- With this many arms, one will look good by luck. **A winner counts only once it has won
  again on trees that arrived after it was chosen.** Conversations keep coming, so there
  are always some.
- An arm wins by what it gained less what it lost (§9.2), for the same number of sections
  placed at the end. Between two that cannot be told apart, the simpler is taken.
- The winner is then tried live, where it leads the reasoning itself, and only then on the
  battery, once.

**Losers are removed**, not left behind a switch. The arms belong to the harness. Production
has one path.

### 8.7 What the first set said

**[Measured]** on 49 conversations, 348 windows (BlackWorld, 2026-12-27;
`candle-conversation/examples/experience_arms`): a task each, drawn from the code's own map.

- **What a window attends to is not what its question needed.** One design document was
  "used" by all 49 conversations, whatever they were about, and a handful of files by a third
  of them. Scored by that, naming the five most used files matched every walk, and both looked
  like ten points of recall. The label that says something is what the conversation **went on
  to open with a tool**, which selection had not given it: 235 over the 164 windows that had
  any.
- **By that label the walk finds nothing yet**: 0 to 3 of the 235, as a random draw does. No
  arm has won, so none is live.
- **Why: the set does not cover the code.** Of 95 files these conversations opened, 6 were
  opened by any other. A walk can only find what some conversation has reached. That share is
  what to watch as conversations accumulate, and it can be read before any arm is scored.
- **The question's cut was the loss within reach.** Of the needed files phase 1 had already
  listed, phase 2 threw out near half. Sparing phase 1's best 30 is worth 6.4 ± 1.7 points of
  what was opened, but the battery's answers were no better for it, and it is not in production
  (`docs/provenance_selection_v2.md` §6.6).
- **What a walk finds must be spared too.** Needed files put into the pool by hand are kept
  7% of the time by the cut, and 99% spared it. So arm **B3** is the design.
- **Six at a time, briefly.** A conversation deep in a tool loop holds some 3 GB of the card,
  and past what the decodes can carry selection stops being run at all
  (`decode_floor_holds_after`), so a wide set of long conversations records nothing. Four wide,
  a question each and closed after six minutes, gave 40 an hour.

## 9. Building it while the conversations run

### 9.1 The method

Once reading is settled, the conversations start and the routine is built beside them.
Neither waits for the other to finish. Scoring a routine needs records and no decode,
and records arrive from the first conversation on.

- **Every new tree is a test before it is a teacher.** As a tree finishes, the current
  routine is scored on it with nothing of it held. Only then does it join. So the test
  set is always fresh, and no tree is ever scored against itself.
- **Routines are compared on one snapshot.** The set grows, so a score from an hour ago
  and one from now are not the same test. Each comparison names a snapshot, and every
  routine in it is scored there.
- **A curve comes free:** how much is found against how many trees are held. Where it
  goes flat, more conversations stop paying, and the run can end early.
- **Trees run in mixed order**, by area and by kind, so an early snapshot is a small
  version of the whole and not one corner of it.
- **Misses steer nothing but the map.** A connection the routine misses may be walked
  again by another task. A battery result never chooses a task (§5.3).

### 9.2 What is measured

For each record, over a pool of the same size:

- **gained:** used, or found by a tool, and in the pool only because of phase 1.5, by hops;
- **lost:** used, and dropped to make room;
- **moved up:** weak in phase 1, used, and kept because it was found both ways;
- the time of the scans and lookups.

A setting that gains less than it loses is refused, whatever else it does.

| Compared | Tells |
|---|---|
| Phase 1 today | the floor |
| One hop, by words; by files; by both | what stored reasoning adds, and which way in earns it |
| Two and three hops | what the recursion adds |
| The same swaps, chosen by the map alone | whether the conversations earn their cost |
| The same swaps, at random from the same folders | that a gain is not only turning the pool over |
| A pool larger by as much, with nothing dropped | whether the swap is needed at all |

**What this cannot see.** The records come from conversations led by today's selection,
so a routine that would have led the reasoning elsewhere is scored on a path it would
not have taken. Tools stay on, so a conversation can reach what it was not offered. A
routine that wins here is then tried live.

### 9.3 Order

| | Step | Waits for |
|---|---|---|
| 1 | Reading: knots and twigs, on a short sweep | the two checks now running |
| 2 | The record with its sources, the rule and the marker | nothing; built beside 1 |
| 3 | The map, and selection asked for each edge | nothing; built beside 1 |
| 4 | A first batch of about ten trees, checked for anything the record lacks | 1, 2, 3 |
| 5 | The conversations go on, in mixed order | 4 |
| 6 | Phase 1.5: the ceiling, then its experiments on snapshots (§8.6) | about ten trees; beside 5 |
| 7 | The routine live, then the light battery on the marked set | 5 and 6 |

**Step 4 is the one gate not to skip.** A field missing from the record is missing from
every conversation after it.

**One thing on the card at a time.** The sweep and the conversations both need it, and
conversations beside a sweep would spoil its times. The routine's scans take milliseconds
and can share.

**The short sweep** settles the state an anchor starts from, one knot a file, and twigs
live or sealed, on the cases far from the question first. The whole ladder of
`docs/knots_and_twigs.md` §8 is many hours of card time and follows later. If it changes
how files are read, the conversations' tokens can be decoded again as they stand to take
new signatures. The path stays the one that was taken.

**What the short sweep must show** to put knots and twigs live: over at least 60 cases,
half of them far from the question,

- named better than today's headers by at least two standard errors of the paired
  difference;
- no loss at any position of more than 10 points;
- the wait for the first token and decode by the clock within a tenth of today's.

At 60 cases two standard errors are about 12 points **[E]**, so only a large gain passes.
If it does not pass, today's headers stay. The first batch (step 4) still runs on them,
since it tests the record, and the full set waits for a decision.

**A first night [E].** Steps 1 to 4, step 5 begun and step 6 on its first snapshots. At
the old runs' 140 an hour, and ten runs to a conversation, that is about 14 conversations
an hour: some tens by morning, not the full set. Enough to see whether recursion helps,
not enough to settle its dials.

**Sealing the sections again** does not come first. It keeps every section's key, so
records stay good, and it can follow.

### 9.4 Measured on the battery

The light battery runs twice, so a gain can be laid to its cause:

1. **with knots and twigs**, reading no conversation;
2. **with the marked set and phase 1.5**, once the winning arm is live.

Both are compared with the light battery on today's build. It is small and shows a large
change, not a few points. The full 128 follows if the second holds. Nothing is written to
an ingested file, committed or deployed on that machine while one runs.

**What there is to win.** In the v3 battery the memory alone recalled 53.0%. Of the items
its answers needed, 68.4% stood in front of the model and it named 70.5% of those
(`docs/unbounded_agents_v3.md` §9.12):

| | Share of the items | What is aimed at it |
|---|---:|---|
| Never in front of the model | 32% | the conversations and phase 1.5 |
| In front of it and not named | 20% | knots and twigs |
| In front of it and named | 48% | |

**Not aimed at here:** looking up an exact name, where a text search read 64% of direct
questions against the memory's 47%. That is left for v4.

## 10. Decided

| Question | Decision |
|---|---|
| When does an everyday conversation teach? | **After it has ended well**: its last turn answered, no turn failed, it was not deleted, and nothing was added for a while (a dial, an hour to start). If it goes on later, what is new teaches when it next ends well. A calibration conversation teaches as its tree finishes (§9.1) |
| How long does a connection last? | Until its section changes. Age alone does not end it |
| What counts as relied on? | Both are recorded, named in the answer and read hard while it was written. §8.5 is scored by either having happened, and reported by each |
| What does a child keep of its parent? | Its whole context up to the gap |
| Does a hop step to the next record alone? | Yes, and to the first of each child |
| Does phase 1.5 run at the first reading? | Yes, with its time reported by itself |
| What does a record keep for phases 2b and 3? | In the calibration set, everything. In others, what the winning arm uses |
| The per-section runs already built | Removed when phase 1.5 goes live. Until then their phase stays closed |
| Knots and twigs before the full tuning? | Yes, if the short sweep passes (§9.3) |
| Text search | Not here. v4 |

**Set by the first batch, not by choice:** the number of trees, children to a tree and
depth; the size of a record; what a conversation costs. To start: three children to a
conversation and two levels below the root.
