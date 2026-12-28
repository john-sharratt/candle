# The section scaffold: an attention tree over stored sections

A knowledge-base section is sealed once and read behind whatever else its range
holds. Read so, the model finds its text and doubts it, or credits it to a
neighbouring file (`docs/placed_section_layout.md` §6). This document is the fix.
**Each section is sealed under a header that says what it is, and when sections
are placed only their headers are read live, one after another in a single run.**
Everything else of a section is the K/V it was sealed with.

Its proposed next form, one knot a file with twigs at its parts, is
`docs/knots_and_twigs.md`; nothing of it is built.

## 1. The fault

One question, its answer file, and *k* other files a failed run had placed beside
it, on Qwen4-35B-A3B Q8 (BlackWorld, 2026-12-24, the sealed-fresh harness). Right
answers, scored by whether the reply names the answer's file:

| Beside the answer file | As sealed | Same prompt prefilled fresh |
|---|---|---|
| 0 or 1 other | 6 of 6 | 6 of 6 |
| 3 to 42 others | 1 of 9 | 8 of 9 |

Storage precision makes no difference (Q8 against C5: 2 of 7 each), and neither
does the reader's recurrent state: fresh K/V under the state production's
recurrence has, which never ran over the files, reads 3 of 3. The fault is in the
stored K/V: no section was computed in the presence of the others, so nothing in
it tells its rows from a similar file's. The failures name the right text and
the wrong file.

## 2. The idea

The stored sections hold the content; nothing stored can hold the coherence
between sections that were never computed together. So the coherence is computed
live, and kept thin:

- **The stem** is one live run: the prompt, then every placed section's header,
  in the order the sections entered, attention and recurrence both running on
  from one header to the next.
- **A branch** is a section's stored body: prefilled once, at its seal, and
  reused untouched.
- **A knot** is the section's header. It is the last thing the stem reads
  before the branch and the first thing the branch was sealed behind, so it is
  in both: the live run computes it among the other headers, and the stored body
  was computed looking at the same text.

Branches never attend one another's bodies as they are computed. What they share
passes through the knots, which is why what a header says matters (§4.3).

**A header anchors only when it is in both places** (§4.2): read live above a
body sealed without it, it does nothing; sealed with the body and not read live,
a little; both, the whole gain.

## 3. The design

### 3.1 The header

Each section of a file opens on (`zend/src/files/section_header.rs`,
`named_header`):

```
## migrate_flight.rs, lines 219-377 of 525
File: candle/candle-nn/src/kv_cache/chunked/migrate_flight.rs
<what the section is, in a paragraph>
Defines: HeldChunks::hold, try_hold_chunk_locations, LocationHold, …

```

- **Where it stands:** the file's name, the section's lines and the file's, the
  workspace path.
- **What it is:** for a section of 256 tokens or more, a paragraph the model
  writes from the section's own text (§3.2). A shorter section is read nearly
  whole by its own header's live read, so it says the first sentence of its
  file's opening comment or its first heading, and nothing where the file opens
  on neither. A section whose summary came back empty says the same. A shebang
  line is not the opening comment, and neither is a line opening on `#` in a
  language that does not comment with it (`#pragma once`, `#include`,
  `#![allow(..)]`): the first comment past them is.
- **What it defines:** the names of the code items its parts carry in their
  fences (`files/section_scopes.rs`), a method by its type's name
  (`files/item_name.rs`: `Map::get` for `impl Map<K, V> > fn get`, the type
  without its generic arguments, lifetimes, borrows or path), the public ones
  first, tests left out; for a Markdown document, its headings outside fenced
  examples. As many as fit in 200 characters. A name is an item's own: no
  placeholder (`_`), no one-letter local, no `impl` of a tuple, and no bare
  name beside its owner's (`usize::to_index`, not also `to_index`). A file of
  keys — YAML, TOML, JSON — names none: its siblings share them. A comment is
  never a definition: a section of keys, or of a script with no carved item,
  has no `Defines:` line.

A folder's listing has no header: it is what files are led by.

### 3.2 The summary

Written at ingest, once a section (`zend/src/files/section_summary.rs`): a
conversation of its own that holds the summariser's system prompt and the
section, argmax, thinking off, at most 128 tokens, asked for at most 70 words that end on a whole sentence
with the most telling first, what the section defines or explains, what it is
for, and what sets it apart from the files beside it. A summary that
does not end a sentence was cut by its budget: it is kept up to its last full
stop when that stands past its first third, and otherwise up to its last
clause, neither cut ever inside a backticked span; one with no clause to cut at
is kept as it is. It is told to say nothing of the file's other parts or of
where the section ends.

The summary is the decode's first line that says anything: past a closed
reasoning block, before one left open, and without a leading `Summary:` label.
A decode that leaves nothing is an empty summary, not a failure: the file is
sealed, and that section's header says what a short section's does (§3.1).

The summary is kept in the file's record (`FileRecord::headers`, a
`SectionHeader { tokens, summary }` per section), so a file sealed again — by a
restart that could not restore it, or by another member — is sealed under the
same header, and its members land at the same addresses.

### 3.3 The seal

A section is sealed as its header followed by its text, one member
(`files/headed.rs`, `files/ingest.rs`). Its address is its tokens', so a header
is part of what a member is. The seal recipe names the arrangement
(`SEAL_RECIPE`, `own-kv-layers-2+header-1`): a substrate sealed under another
recipe restores nothing and seals every section again, under the file keys it
had, so the calibrations asked of each section stand.

### 3.4 The live read

When a range is laid out, each placed section whose record gives it a header is
given a **head**: the whole chunks that hold its header's tokens, on the KV
layers the model reads with, K and V, computed on the slot's run and laid over the
stored rows (`candle-conversation/src/scheduler/section_heads/`,
`HeadRead::Header`). The index page is the stored one.

- **A run** is a sequence holding the prompt before the range, as members are
  sealed behind it, then each head in the order its section entered
  (`runs.rs`). A section that enters costs its own head, read on from where the
  last one ended.
- **A head is made when its section enters and kept while it stays.** A section
  that leaves takes nothing with it: the heads after it were computed behind
  more than now stands, never behind something else.
- **What enters goes last**, beside the question, and nothing placed is
  reordered (`docs/placed_section_layout.md` §3.2): a run only reads on.
- Heads are keyed by what they were computed behind (`chain.rs`), so two
  conversations that opened on the same files share them (`store.rs`), and a
  range's mandatory files are read once for all (`runs.rs`).
- **What enters while its turn decodes rides the turn's next step**
  (`section_heads/ride.rs`). Its rows join the step's wave behind the verify
  blocks, as a static run's do, and the layout that brings it waits for them one
  step, never two. Read on its own a head is a forward no turn decodes in: 137 ms
  a layout, once a second, on a conversation's tour of the workspace
  (BlackWorld, 2026-12-26). A read's cost is the experts its few hundred rows
  touch, nearly every one whatever the rows, so it is paid per read and not per
  section: a step's re-layout rests 500 ms from the slot's last
  (`projection.layout_rest_ms`), and what enters meanwhile shares it. A
  reprojection's heads ride too, and it does not rest. A turn's first
  reprojection, an opening, a range that brings more than 1,024
  tokens of heads, and a step that refuses them read their heads as passes of
  their own.
- Beside decodes a wave carries 1,024 tokens of heads for each question a reply
  is held up for (`creep_slice::beside_decodes`), eight such shares at most: one while
  the replies are as many as the questions waiting for their first word, seven
  with 28 waiting behind 4. At one share whatever waited, the first words of 32
  questions asked together came after 69 s (BlackWorld, 2026-12-28).
- Eight questions have their heads read at once, whatever the replies under way read
  for themselves (`HeadRide::takes_a_question`). Counted together, sixteen replies left
  no room for a question for eighty seconds, and thirteen first words came after 138 s
  and more (BlackWorld, 2026-12-28).
- Heads are quantized at the collection's level as they are made, a pass's all
  in one gap (`docs/kv_quantize_in_the_gap.md` §5); a pass the
  device has no room for ends the run, the sections left are placed as sealed,
  and the next layout asks again.

A header with its paragraph is about 200 tokens, so a head is 6 to 8 chunks. A
range of 30 sections costs about 6,000 live tokens at its opening, about a
second, and a section that enters mid-answer about 40 ms. The 1,024-token head
this replaces cost 30,000 and 11 seconds (§4.1).

## 4. Measured

`POST /v1/substrate/zend/scaffold-trial` (`zend/src/session/scaffold_trial.rs`)
asks one question over the same placed files once for each way of storing and
reading them, through production's own path: a fork of the dialogue's base with
the files pinned, decoded argmax. An arm's stored variants are probe records,
sealed for the trial and retired with it. BlackWorld, Qwen4-35B-A3B Q8,
2026-12-25. Each case is a direct question of the 128-question battery that the
memory had answered wrongly or in part with an answer file placed, its answer
files and ten of the files that run had placed, with the answer files either
beside the question (near) or first of the files (far). The score is the share
of its answer files the reply names; "live" is the wait before the first decoded
token.

An arm is `{header, crowd, stand, says, live}`. With `header` or a `crowd` the
trial seals each file again as a probe: under a header that says what `says`
names, or as its text alone, behind `crowd` other files' headers. With neither,
it seals nothing and places the ingest's own records. Those were stored without
headers when the tables below were measured, which is what their "as it stands"
rows are. The ingest now seals every section under its header (§3.3), so the
same arm places sections under the ingest's headers, and with `live` absent
reads those headers live: the design of §3 whole, not a section with no header.
The trial as it is cannot store a section with no header and nothing ahead of
it, so a run of it does not measure the "as it stands" rows again. Its `sized`
headers are also not the ingest's: they give a paragraph by the stored member's
tokens, the ingest's header among them, where the ingest counts the section's
text alone, and their summaries are written by the trial's process, not read
from the record.

### 4.1 Headers, read live

Thirteen questions, near and far (26 cases). The header here is the file's
opening comment and its parts' scopes, no summary.

| Stored | Read live | Named | Near | Far | Live |
|---|---|---:|---:|---:|---:|
| as it stands | nothing | 41% | 50% | 33% | 4.1 s |
| as it stands | 128 tokens of each section | 47% | 57% | 37% | 5.5 s |
| under its header | nothing | 52% | 56% | 47% | 4.5 s |
| **under its header** | **128 tokens** | **64%** | 53% | **75%** | **4.9 s** |
| behind 8 neighbours' headers, as one text | nothing | 53% | 59% | 47% | 4.2 s |
| header, behind the 8 | nothing | 51% | 51% | 51% | 4.0 s |
| header, behind the 8 | 128 tokens | 58% | 60% | 56% | 4.6 s |
| as it stands | 1,024 tokens (the head this replaces) | 63% | 63% | 63% | 15.9 s |

Paired against the first row, the header read live is +23 points (standard error
9; better on 11 cases, worse on 4), the 1,024-token head +22 (8).

### 4.2 The header has to be in both places

The same headers as sections of their own, read live, ahead of each file's
members as they stand — nothing of the file sealed again — over 22 cases: 36%
against 38% as it stands. The live header helps only a body sealed behind it.

### 4.3 What the header says

Seven questions, near and far (14 cases), each header ending in the names its
section defines:

| The header says | Read live | Named | Named in the finished answer | Live |
|---|---|---:|---:|---:|
| (stored as it stands) | nothing | 38% | 17% | 4.0 s |
| the file's opening comment, scopes | 128 | 55% | 32% | 5.5 s |
| the opening comment, bare names | 160 | 45% | 38% | 6.4 s |
| a 48-token line the model writes | 160 | 50% | 37% | 5.9 s |
| **a 128-token paragraph the model writes** | 256 | **69%** | **67%** | **4.9 s** |
| (as it stands, 1,024 tokens live) | 1,024 | 67% | 37% | 13.7 s |

The paragraph is better than the stored sections on 7 of the 14 cases and worse
on 1 (+31 points, standard error 13), and its answers reason with the fewest
second thoughts (3.1 an answer against 8.2). A paragraph says what a section
calls and is called by; a line has room for what it is. The trial ended at 14
cases when the build under test was replaced by the one that seals this way.

### 4.4 A scaffold at the seal

Sealing each file behind other files' headers, each followed by a gap as wide as
the section it heads — the scaffold a range is read on, with nothing in it but
the file — and reading headers live, on the 26 cases of §4.1: behind the eight
files nearest in the tree 70% (near 69%, far 71%); behind eight drawn at random
57%. The nearest files' scaffold is level with the header alone within the
cases' noise, and costs each small file several seals; the ingest seals a
section behind its listings and its file, as before.

### 4.5 The head this replaces

Before headers, the first 1,024 tokens of every placed section were read live on
every KV layer the model reads with (2026-12-24). On eleven hard cases it named 11 of 11 where
the stored sections named 0 of 4; on the light battery's 120 questions it scored
47.2% against 40.8% the same day, with an answer taking 388 s against 168 s, and
118 s once a range's turnover was bounded. It re-read about a third of every
placed section for every conversation: no longer provenance, and 12 seconds at
an opening. Its runs, chains and store are the ones headers are read on.

## 5. Prior work

Reusing K/V computed apart is the problem of position-independent KV caching.
EPIC (arXiv 2410.15332) recomputes the first tokens of each reused chunk, at
most 32; CacheBlend (2405.16444) the tokens whose K/V deviates most. SurroKV
(2612.32638) seals each chunk behind one fixed surrogate text, discarded, and
recomputes a tenth of the tokens the question attends. KV Packet (2604.13226)
wraps each document in trained soft-token headers and trailers; KVLink
(2502.16002) reads trained link tokens between documents. HYPIC (2607.01299) and
LinearKV (2608.11231) carry the reuse to models with recurrent layers. Peng et
al. (2611.06397) find, as §1 does, that reuse loses most when the other chunks
are of the target's kind. What is here and in none of them: a header written for
the section, in words, sealed with it and read live among the others', with no
training — and §4.2's finding that it works only as both.

## 6. What it does not do

- The scores are whether a reply names its answer's file. A section's body is
  read as it was sealed.
- A section placed in an earlier question keeps its place when a later one
  ranks it first.
- The dialogue's own sealed turns have no headers.
- The trial's cases are code files of a few thousand tokens; sections under 256
  tokens, whose headers carry no summary, are untested by it.
