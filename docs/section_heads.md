# Section heads: the start of every placed section, computed where it is read

A knowledge-base section is sealed once and read behind whatever else its range
holds. Read so, the model finds its text and doubts, misnames or denies it
(`docs/placed_section_layout.md` §6). This document is the fix: **the first 1,024
tokens of each placed section are computed again, on every KV layer the model
reads with, as the range's sections are read one after another.** The rest of the
section stays as it was sealed.

## 1. The fault

One question, its answer file, and *k* other files the failed run had placed
beside it, on Qwen4-35B-A3B Q8 (BlackWorld, 2026-12-24, the sealed-fresh
harness). Right answers, scored by whether the reply names the answer's file:

| Beside the answer file | As sealed | Same prompt prefilled fresh |
|---|---|---|
| 0 or 1 other | 6 of 6 | 6 of 6 |
| 3 to 42 others | 1 of 9 | 8 of 9 |

Sealing the file again the ordinary way recovers 2 of 6; sealing it behind what
it is read behind, 6 of 6. Its storage precision makes no difference (Q8 against
C5: 2 of 7 each). So the fault is the context a section was sealed in, not its
bytes, its position, or the length of the prompt.

## 2. How much has to be computed again

Each arm takes the first *n* tokens of every placed section from a fresh
prefill, the rest as sealed. **Where the answer file stands decides how much is
needed.** Beside the question, 512 tokens on eight layers recover every case; the
farthest from it, they do not. Three cases with the answer file farthest, by
tokens and by how many of the lowest KV layers take them:

| Fresh | 8 layers | Every layer |
|---|---|---|
| 512 tokens | 1/3 | 1/3 |
| 1,024 tokens | 1/3 | **3/3** |
| The whole section | 3/3 | 3/3 |

1,024 tokens on every layer is the least that reads both. K alone and V alone
recover nothing; both together, all. Quantized at C5, C4 or C0 they read alike.

**The state has to run on from one head to the next.** Heads computed each from
the state the prompt leaves, as if every section came first, read 4 of 4 beside
the question and 0 of 4 farthest from it. Run on, they do not have to see the
rest of the sections before them: heads computed behind the other heads alone
read as well as heads computed behind whole sections.

## 3. The design

- **A head** is a section's first whole chunks holding at least 1,024 tokens
  (`HEAD_TOKENS`; the whole of a shorter section) on the KV layers the trunk
  reads (`HEAD_KV_LAYERS`), K and V. It is laid over the stored rows when the
  section is placed (`section_heads/overlay.rs`). The index page is the stored
  one.
- **A run** reads the heads (`section_heads/runs.rs`): one sequence holding the
  prompt before the range, as members are sealed behind it, then each head in
  the order its section entered, attention and recurrence both running on.
- **A head is made when its section enters, and kept while it stays.** A section
  that leaves takes nothing with it: the heads after it were computed behind
  more than now stands, never behind something else.

### 3.1 What enters goes last

A run only ever reads on, so **what enters goes in after what is placed, beside
the question** (`docs/placed_section_layout.md` §3.2), and nothing placed is
passed. The range was ordered the other way, strongest beside the question and
newcomers at the far end, and reordered as the reading moved: 73–83% of an order
survived a relayout counted from the question's end and 3–20% counted from the
front, so nearly every head would have been made again at nearly every relayout.

Once a question's range is open, what enters it is what the decode reads hard
enough, what a tool asked for, and the best of each reasoning window's choice,
and no more than about two sections between one boundary and the next. The rest of the set waits beside the range.

### 3.2 What is shared

A head's key chains the prompt, every section its run read before it, and the
section (`section_heads/chain.rs`), so the heads of all conversations form a tree
from the prompt's end. Two that opened on the same files hold one copy of every
head, up to where their files part. The mandatory files stand first in every
range; the run that has read them and no more is kept as a **trunk**, and each
opening's run starts from it.

### 3.3 What is kept

The scheduler holds the heads by key (`section_heads/store.rs`) in the KV arenas,
quantized at the level the collection's members are sealed at (C5): ~5.5 MiB a
section, ~700 MiB for a full range no other conversation shares. A slot at work
never loses the heads its sections are read under; up to 512 MiB of the rest is
kept, the least recently used going first, and relief takes them before anything
else. A run holds the store's copies and its own recurrent store, ~144 MiB; one is
kept for every slot at work and the last two that are not. The store is a holder
a compaction rewrites.

Nothing here is persisted. A restart makes heads again as sections are placed.

### 3.4 Identity

A section under another head is another piece: the head's key is folded into the
section's stamp at the three places a slot's contents are compared
(`headed_stamp`), so a slot is laid out again when a head changes and kept when
none does.

## 4. How a pass is laid

The KV layers above the head's, the drafter's own, take each section's stored
rows first, so the least any layer holds, where a pass writes from, is the
heads'. Heads fill a pass up to its token budget. One that ends inside a chunk
ends its pass, so every head keeps the chunk windows its section was sealed in. A
stored section can carry a trailing empty chunk on some layers alone; the layers
are aligned before anything is laid over them.

Runs ride one pass side by side, each a row of it, when several conversations owe
a layout at one drain (`Scheduler::read_together`). It saves the fixed cost of a
forward and no more: a pass costs its rows.

A slot's heads and run are let go of only once it is idle and no layout has asked
after them for a minute (`HEADS_REST`). Idle alone does not say so: a turn being
laid out again stands on no view for a moment, and relief that ran there let a
decoding conversation's go, 46 to 67 sections read again at 15 to 20 s a time.

Nothing has a kernel of its own: a pass is a wave over the trunk, a sealed
injection and the ingest's quantize. A pass the device has no room for ends the
run; the sections left are placed as sealed and asked for again at the next
layout.

The collection's prompt and its state reach the scheduler from the ingest
(`Sequence::read_collection_behind_prompt`); a substrate with none is read as
sealed.

## 5. Measured

BlackWorld, Qwen4-35B-A3B Q8, 2026-12-24, through production's own path: the
harness's sealed side is a fork of the dialogue base with the files placed. Each
case is a question production had failed; right is naming the answer's file.

| Answer file | As sealed | With heads | Everything fresh |
|---|---|---|---|
| Beside the question, 3 to 12 other files | 0/4 | 5/5 | 5/5 |
| Farthest from it, 7 to 40 other files | not run | 6/6 | 6/6 |

The first column is the four of these cases the fault was isolated on. A range of
60 sections read whole takes ~9 s on an idle card, a section that enters ~0.3 to
0.6 s behind a full one.

The light battery, one run of its 120 questions through memory alone (C1), against
the same questions on the build before it the same day:

| Questions | Before | With heads |
|---|---|---|
| All 120 | 40.8% | **47.2%** |
| Direct (43) | 16.7% | 34.7% |
| Transitive (41) | 46.3% | 48.6% |
| Architectural (36) | 63.4% | 60.6% |
| An answer file placed at the opening, in both (78) | 50.1% | 60.1% |

27 questions scored better, 10 worse and 83 the same: +6.4 points, standard error
2.8. An answer took 388 s against 168 s.

**What an answer costs is what enters its range.** That first version let a
range turn over without limit, up to 471 sections in one answer. Clearing it a
sixteenth at a time, letting about two sections in between boundaries, and
keeping a working slot's heads (§4) took an answer to 118 s:

| | Conversations at once | Seconds an answer | Answers a minute |
|---|---|---|---|
| Before section heads | 16 | 168 | not recorded |
| Heads, turnover unbounded | 8 | 388 | 1.2 |
| Heads, turnover bounded | 8 | 273 | 1.5 |
| Heads, turnover bounded | 4 | **118** | **1.9** |

Four at once finish more than eight: eight conversations' heads take ~4 GB, which
sends experts off the card, and a pass that streams them back reads a section in
0.43 s against 0.35 s. On the 72 questions the bounded version was asked, it
scored 46.9%, 7.1 points over the build before heads (standard error 4.3).

## 6. What it does not do

- The harness scores whether the file is named, not whether everything in it is
  read: past a head, a section is still read as it was sealed.
- A section placed in an earlier question keeps its place when a later one ranks
  it first.
- The dialogue's own sealed turns are not computed again.
