# Knots and twigs: anchors computed live from one static state

Status: **measured, not adopted** (2026-12-27). The scaffold trial reads knots and
twigs as §3 has them, computed side by side over the stored bodies; the short sweep
of `docs/conversation_experience.md` §9.3 did not show the gain it asks for (§8.9),
so production reads headers as `docs/section_scaffold.md` §3.4 says.

A placed section is read as it was sealed, under a header computed live. This
design makes the live part denser and cheaper to place where it counts:

- **one knot a file**, every file: the header of whichever of its sections stands
  first in the range, the start of the document or not;
- **twigs**, the markdown line each part of a section already opens on, computed
  live inside the section;
- both **attend to everything ahead of them, sealed bodies included**, and write
  nothing but their own rows;
- both start from **one static recurrent state**, the system prompt's, so none
  waits for another and any can be computed again alone;
- a twig is computed live only when a **score** says it is worth it. Otherwise its
  sealed rows are read, as they are today.

The files are not ingested again and no calibration is asked again (§5).

§8 is the sweep that tunes it. Its rule: find the best reading first, then loosen
which twigs are computed and when, and stop where the reading starts to fall.

Every figure below names where it was measured or says it is an estimate. Figures
marked **[E]** are estimates, to be replaced by the first sweep's.

---

## 1. Terms

| Term | What it is |
|---|---|
| **Section** | A run of whole parts of a file, up to 200 lines: what is placed, with its own sealed K/V |
| **Part** | One natural piece of a file: a function, a type, a heading's text |
| **Branch** | A file's placed sections: their sealed K/V |
| **Knot** | The header of a file's **leading section**, the one of its placed sections nearest the front of the range: name, lines, path, the paragraph written of it, what it defines (`section_scaffold.md` §3.1) |
| **Twig** | The fence line a part opens on: `` ```rust file=… part=… lines=… scope="…" `` |
| **Anchor** | A knot or a twig |
| **Sealed rows** | An anchor's K/V as the ingest computed it |
| **Live rows** | The same tokens' K/V computed at placement, over what is ahead of them now |
| **Static state** | The recurrent state the system prompt leaves, the same for every conversation on that prompt |

## 2. Why

### 2.1 What today's design leaves

- **One anchor for up to 200 lines.** Below its header a section is only what was
  sealed, and its rows have never seen another file.
- **Headers see headers.** The run they are computed on holds the prompt and the
  other headers, not the bodies between them.
- **A state for every conversation.** The run keeps the recurrent state its last
  header left, about 144 MiB a conversation, with trunks and idle runs beside it.
  A run that is lost is read whole again: 80 headers in 1.7 s (BlackWorld,
  2026-12-26).
- **A trace of what has left.** A header is kept while its section stays, so one
  computed behind a file that has since left keeps what it took from it.
- **Reading costs decode.** In a deep thinking round, steps that carried headers
  were 11% of the busy time and layout rebuilds 10% (BlackWorld, 2026-12-26).

### 2.2 What is known that bears on this

| Finding | Measured | Bears on |
|---|---|---|
| An anchor works only when it is both sealed with the body and read live | `section_scaffold.md` §4.2 | A twig is sealed in place already, so it can |
| A shared starting state reads better than one carried across files: 12 of 16 right against 9 of 16 | `kv_placed_unmask_theory.md` §7.1, §7.3, bottom K/V layers | The static state |
| What harms in a carried state is another file in it | the same, §7.3 | The static state |
| **Heads each computed from the prompt's state, as if their section came first, were read 4 of 4 near the question and 0 of 4 far from it** | 512 tokens on 8 of the 10 KV layers, 2026-12-24 | The static state, less than it seems: below. S1 |
| Everything prefilled fresh together reads 16 of 16 | the same, §7.1 | Anchors that see real bodies move toward it |
| Sealed sections read 6 of 6 beside none or one other file, 1 of 9 beside three or more | `section_scaffold.md` §1 | Crowding, in the score (§4) |
| A written paragraph names its file 69%, a written line 50%, bare names 45% | the same, §4.3 | Whether the later sections' headers can go (§8, S3) |

**Two rows are evidence against this design.** The first is the heads far from the
question. That build is this design's own shape: each head started from the prompt's
state and attended to everything placed ahead of it, sealed bodies under their heads
included, eight side by side reading one another as sealed. So its attention was
not cut off. But its heads were 512 tokens on 8 layers, which was itself too little
far from the question. With the state carried and the size the same, one of the
same four was read; at 1,024 tokens on all 10 layers with the state carried, every
far case was. The size did most of it. Asked on today's headers, the static state
reads as well far from the question as the carried one does (§8.5, S1).

The second is the last row: a twig's own words are nearer the bare names than the
paragraph. It was measured with one anchor a
section that saw no body. Twigs are about ten to a section and see the bodies, so
it does not settle the matter, and S3 asks it directly.

## 3. The design

### 3.1 What is placed

- **Every placed file has one knot, whatever its kind.** It is the header of the
  file's leading section. Every section is sealed under a header of its own, so any
  of them can lead, and a YAML file placed from its middle has its knot as a code
  file has.
- **No section is brought in to be a knot.** What a section brings when it enters is
  as today (`files/groups.rs`): a code file's first section comes with any other of
  its sections, and a document's or a configuration file's does not. It costs the
  design nothing either way.
- **The lead passes on.** When the leading section leaves, the file's next section
  in the range leads, and its header is computed live in its place. A section that
  enters goes last, so it never takes the lead from one already placed.
- **The other sections' headers** stay in their sealed rows, where the ingest put
  them, and are not computed live. S3 decides whether they should be, as thick
  twigs.
- **Order is unchanged:** what enters goes last, beside the question, and nothing
  placed moves (`placed_section_layout.md` §3.2).

### 3.2 What an anchor sees

An anchor attends to every position ahead of it: the prompt, the other files'
knots and twigs, and the sealed bodies between them. It reads them and writes only
its own rows. No sealed row is computed again or changed.

Attention looks back only, so what each sees is:

| Anchor | Sees | Does not see |
|---|---|---|
| A knot | every file ahead of its own | its own body; it has the written paragraph |
| A twig | the same, its knot, and the parts ahead of it in its branch | the part it opens |
| The next twig | the part before it, too | |

**So a twig opens the part below it and digests the part above it.** The last part
of a range has no anchor after it. A closing anchor there would be live only, not
sealed, so by §2.2 it may do nothing. It is an arm of S3 and not in the design.

Selection bounds the attention a row pays for: it reads its budget of positions
however deep the slot is (`hit_driven_projection.md`). Depth is still not free.
Tool results prefilled at about 400K positions ran near 2.2K tokens a second, and
80 headers on a shallow run near 12K (BlackWorld, 2026-12-26; part of the first was
a paging fault since fixed). S2 prices it.

### 3.3 The static state

Every anchor starts from the state the system prompt leaves. Three things follow:

1. **No order between anchors.** Each is a row of its own in one batch, across
   files and conversations.
2. **No state to keep.** The runs, the trunks and the chain that keys a header by
   what its run had read go. What remains is the static state, one a prompt, and
   the conversation's own, which decodes the reply as it does today.
3. **Any anchor can be computed again alone**, at any time.

The short per-layer-embedding history starts from the prompt too, so an anchor's
first few tokens do not see the tokens just ahead of them by that route. They do
by attention.

### 3.4 The pass

**One batch holds every knot and twig in scope.** Each is a row of it, reading the
slot up to its own first token and writing its own rows into a gap in the slot.
Nothing sealed is written.

This needs **no kernel change**, and the kernels are tested doing it
(`prefill_utils/tests_shared_slot.rs`, `delta_net/cuda/tests_prefill.rs`): rows of
20 to 40 tokens over one slot of 224, one filling a chunk, one inside a chunk and
one across two.

| What it needs | What the kernels do |
|---|---|
| Many rows over one slot | The int8 prefill kernel takes a header a row: a pointer to the slot's chunks, one to its position map, and where its new tokens start (`paged-decode/slot_types.cuh`). Rows may carry the same two pointers |
| Each row stops at its own place | A row reads up to its `kv_len` and no further |
| A row writes inside the slot | Its new K/V go where the position map puts their positions (`prefill_kernel.cuh`, the arena write). The kernel does not require that to be the slot's end |
| Sealed rows are not touched | It writes only at a row's own positions, and the gap there is a writable chunk of the anchor's own, laid in the slot in place of the sealed one |
| Each row picks its own blocks | The selection and the index scores are a row each, cut at a count a row |
| One static state for all | The recurrence reads its state through a pointer a row and writes what it leaves elsewhere. Rows may read one state; what they leave is thrown away |

**The anchors can see each other, live.** At each layer every anchor's K/V is known
before any anchor's attention needs it. In one launch the writes and the reads
would race, so a layer launches the attention twice: first with nothing selected,
which only writes the gaps, then in full. A twig then reads its knot and every
twig ahead of it as they are now, as one long prefill would, and one pass does what
would have taken two.

**[Measured]** (BlackWorld, 2026-12-26, on random values, the gaps full of other
values beforehand):

- The first launch leaves in every gap exactly what was handed to it, and every
  position outside the gaps with the bits it had.
- Each row of the second launch equals the same row launched alone after the ones
  ahead of it, to four decimals; through a selection of everything ahead, within
  0.017. Read before the first launch, the later rows are 0.88 and 0.96 off.
- 128 anchors of 40 tokens over 65,536 positions, 512 blocks a query: 6 ms to
  write, 29 ms to read, building the headers and the map included in both. The
  writing launch is a fifth of the reading one, not nothing.
- Three spans of the recurrence entering on one state, and leaving theirs in one
  buffer nobody reads, answer bit for bit as each does alone, and the state stands.

What is not tested: gaps in a slot whose other chunks are quantized, the whole
layer stack, and the host's part below.

**The work is the host's.** It assumes a batch row is a sequence, with a slot, an
offset at the slot's end and a state of its own. It has to learn a row that is a
place in another sequence's slot: its offset and position, its index left as
sealed, its state read and not kept. The slot's chunk table and position map are
then built once for all the rows, where a view for each would cost several
milliseconds an anchor.

The kernel written for rows inside a slot (`paged-glue`) is built for head
dimension 128, and this model's is 256. It is not needed.

A pass carries at most a budget of tokens, rides a decode step
(`section_heads/ride.rs`) while a turn decodes, and is refused like any other: the
sealed rows then stand, and the next layout asks again. An anchor whose gap is laid
and not yet written must not be read, so its sealed rows stay in the slot decode
reads until the pass lands.

### 3.5 Where the live rows go

The live rows are laid over the sealed ones in the slot, on the K/V layers the
model reads with, as a head's are today (`section_heads/overlay.rs`). The section's
own K/V and its index page are untouched, so taking a live twig off is putting the
sealed rows back.

K/V is held in chunks of 32 tokens, and a twig is about 40 tokens **[E]**, so it
rarely starts or ends on one. Two ways to lay it:

| | Computed | Cost |
|---|---|---|
| **Whole chunks** | the chunks the twig touches, about 80 tokens **[E]**, a little of the body with it | about twice the rows |
| **Exact** | the twig's tokens, the chunks around it cut into windows | more, smaller chunks for every decode step to walk |

A chunk's window already carries an offset and a length, and every layer of a
section must be cut the same way. S4 chooses.

## 4. Which twigs, and when

### 4.1 The score

A twig is computed live when it is worth more than its sealed rows. For twig `t` of
section `s`:

```
score(t) = use(s) · crowd(t) · gap(t) · size(t) · fresh(t)
```

| Term | Value | From |
|---|---|---|
| `use(s)` | the section's hit rate over the range's mean, at most 4 | counted at every step already (`section_step.rs`) |
| `crowd(t)` | `1 + log2(1 + k)`, `k` the placed parts of other files with the same file name or the same scope's last name | the parts' names |
| `gap(t)` | `1 − exp(−d / D)`, `d` the tokens back to the nearest live anchor | the layout |
| `size(t)` | 0 for a part under `P` tokens, else 1 | the part |
| `fresh(t)` | 1 if only sealed; if live, the share of the tokens it was computed over that have left since | §4.2 |

Twigs are taken highest first until the pass's budget `B` is spent, none under the
threshold `θ`. `gap` is worked out again after each one taken, so they spread.

- `use` is the section's, not the part's: hits are counted a section.
- `fresh` is 0 for a twig just computed, so one that draws attention by being live
  is not computed again for it.
- `size` drops the closing braces, bare `impl X {` lines and single imports. They
  were about a third of the parts of the one code file counted (17 of 50).

`D`, `P`, `B`, `θ` are the dials. The sweep sets them. They have no values here.

### 4.2 When

| Event | Knots | Twigs |
|---|---|---|
| A file enters | its knot, at once | none |
| A section of a file already placed enters | none; the file has its knot | none |
| A file's leading section leaves | the next one's header, at once | |
| A section begins to be read | | its best, by score |
| Something leaves | none; the anchors behind it are marked by how much of what they saw has gone | the same |
| A pass runs with room to spare | | the best-scoring, to fill it |
| A new question | every marked knot, in one batch | the best-scoring, to a budget of its own |

**Only what is behind a change is affected by it.** What enters is last, so no
anchor saw it. What leaves was seen only by the anchors after it.

**A pass is priced by the pass, more than by its rows.** Its experts took about
33 ms of a riding step whatever the few hundred rows (BlackWorld, 2026-12-26), so a
pass that runs for a knot carries twigs to its budget nearly free.

### 4.3 What it costs

All **[E]**, for a range of 110 sections, about ten parts to a section (5 to 17 in
the four files counted), two sections to a file:

| | Tokens | At 13K a second |
|---|---:|---:|
| Today, a header a section | 22K | 1.7 s |
| One knot a file | 11K | 0.8 s |
| Every twig, whole chunks | 88K | 6.8 s |
| Every twig, exact | 44K | 3.4 s |
| Every twig over `P`, exact | 29K | 2.3 s |
| **One file entering, its knot and its twigs** | 0.3–1K | under 0.1 s, plus the pass |

13K a second is a wide batch's rate over a shallow context. §3.2 says why these
anchors may run slower.

## 5. Why nothing is ingested again

- **The tokens do not change.** Each section stays its header and its parts, in the
  same order at the same addresses. The twigs are already in it.
- **The seal does not change**, so the seal recipe and the records do not.
- **The signatures do not change**, so provenance scores and calibrations stand.
- **Where the twigs are** is read from the section's own tokens when it is placed,
  and kept in memory. It is derived, so it is not stored.

## 6. What it removes

| Goes | Because |
|---|---|
| `section_heads/runs.rs`: runs, trunks, idle runs | no state is carried from one anchor to the next |
| `section_heads/chain.rs`: a header's key by what its run read | an anchor is held for the slot it is laid in |
| Reading a range whole when a run is lost | there is no run |

Two conversations that open on the same files share their headers today. Anchors
computed over the same tokens are the same, so an opening's can still be shared,
keyed by everything ahead of them.

## 7. What could be wrong

| Risk | How it would show | Then |
|---|---|---|
| A twig's words are too thin | S3: knot and twigs read worse than a header a section | the later sections' headers become thick twigs |
| The recurrent state mattered in the upper layers | S1: static reads worse than carried | keep the run for knots, static for twigs |
| Seeing every body blurs a file with its neighbours | S2: own file reads better than everything | anchors see the knots and their own file |
| Anchors far from the question are not read | S1 and S2, on the far cases | carry the state for knots |
| The host cannot lay many rows over one slot cheaply | the first pass's bookkeeping time | stop, and decide with that figure |
| Live twigs draw attention from the answer | S5: more twigs read worse past some share | the budget stops there |
| The score earns nothing | S5: random twigs do as well | drop the score, keep the spread |

## 8. The sweep

### 8.1 The rule

**First the best reading, at any cost. Then loosen one thing at a time, and stop at
the last setting that still reads as well.**

The best reading is `R*`: S1 to S4's winner, with every twig live and every anchor
computed again whenever something ahead of it leaves. It is measured against two
references on the same cases:

- **the floor**, sealed rows alone;
- **the ceiling**, every token prefilled fresh together (the sealed-fresh harness).

`R*` need not reach the ceiling. It is what the loosening is held to.

### 8.2 The control set

A set of its own, apart from the 128-question battery, so tuning on it cannot flatter
the battery. **240 cases**, built from questions whose answer file is known, each a
question with its files pinned in a fixed order.

| Varied | Levels |
|---|---|
| Where the answer file stands | first, middle, beside the question |
| Other files placed | 1, 3, 10, 30 |
| How alike they are | unrelated, same folder, same file name |
| Where the answer stands in its file | first section, a later one with the first not placed, the file's last part |
| Kind | code, Markdown, configuration |
| Parts to a section | few and long, many and short |
| Files the answer needs | one, two |

**Half tunes, half checks**, split by answer file so no file is in both. Every choice
is made on the tuning half. The checking half is run once, at the end (S7).

### 8.3 What is measured

**Reading**

1. **Named:** the reply names its answer file, as `section_scaffold.md` §4 scores
   it. This is the measure that decides.
2. **Margin:** the log-probability of the answer file's path, less that of the
   likeliest other placed file, asked for after the question. It needs no decode
   and moves before *named* does. It screens arms, and never decides one.
3. **Both files**, for cases that need two.
4. **Second thoughts** a reply, as §4.3 there counts them.

**Speed**

1. Tokens and passes of anchors a layout, and the time of each pass by part.
2. The wait before the first decoded token.
3. Decode by the clock over a fixed long thinking round: tokens from the first token
   to the end of the round.
4. Decode step time, which more and smaller chunks would raise.

Every arm decodes argmax, over the same cases, on a card with nothing else on it.

### 8.4 When a setting still reads as well

Each case is compared with itself under `R*`. A setting **holds** when:

- the one-sided 95% bound on its loss in *named* is under **5 points**, and
- no position or crowding level loses more than 10 points.

The trials so far had a standard error of 9 points over 26 cases, a spread of about
46 points a case. Over 240 that is 3 points, just enough for a 5-point bound. The
tuning half alone is 120 cases and 4.2 points, so there it can only rank settings
and rule out clear losses. **The chosen setting is confirmed over all 240, with the
checking half also read on its own.**

Settings are tried from the strictest to the loosest and the ladder **stops at the
first that does not hold**, so trying many does not make a lucky pass likelier.

### 8.5 The sweeps

**S0. References.** Sealed alone; today's design; everything fresh.

**S1. The state.** Today's headers, carried against static, each with attention over
the headers ahead of it. Nothing else differs. Judged far from the question first.

**[Measured]** (BlackWorld, 2026-12-26, build `7d50caefc`, the scaffold trial's
`from_prompt`): 29 questions of the battery, each with its answer files first of the
files (far) and last (near), beside up to ten others, 900 tokens decoded argmax, the
ingest's own headers. The share of its answer files a reply names, thinking included:

| | Cases | Carried | Static | Static better / worse / same |
|---|---:|---:|---:|---:|
| Far | 29 | 60% | 64% | 5 / 4 / 20 |
| Near | 29 | 78% | 76% | 2 / 3 / 24 |
| **Both** | **58** | **69%** | **70%** | 7 / 7 / 44 |

The mean difference is +1 point with a standard error of 4. There is no collapse far
from the question: replies naming none of their files are 6 of 29 there against 5.
That is not yet §8.4's bound, which needs the control set. The per-layer
embedding's few tokens of history ran on in both arms. Read a pass a header, as the
trial reads them, the static headers took 4.1 s to a first token against 1.4 s; one
batch (§3.4) is what would take that away.

**S2. What anchors see.** Knots alone; knots and their own file; everything ahead.
Read with its cost: the least that reads as well is kept.

**S3. Which anchors.** Every twig live.

| Arm | Knots | Later headers | Twigs | Closing anchor |
|---|---|---|---|---|
| a | a section | live | none | none |
| b | a file | sealed | none | none |
| **c** | a file | sealed | live | none |
| d | a file | live | live | none |
| e | a file | sealed | live | live |

`c` is the design. `d` wins only if it reads better by more than its cost, and `b`
says what the twigs add.

**S4. How they are laid.** Whole chunks against exact; anchors reading each other live against sealed; `P` at
0, 16, 32 and 64 tokens. The winner of S1 to S4 is `R*`.

**S5. Loosening which.** The share of twig tokens live: 100, 75, 50, 35, 25, 10 and
0%. At each share, chosen three ways:

- by the score;
- **at random**, the same number of tokens;
- by the spread alone (`gap · size`).

Then the score with each of its terms left out, at the lowest share that holds. A
term that does not matter is removed. If random holds as low as the score does, the
score goes and the spread stays.

**S6. Loosening when.** At the share S5 chose, from strict to loose:

| Dial | Strict → loose |
|---|---|
| An anchor behind something that left | at once → at the next pass with room → at the next question → never |
| A file's twigs | as it enters → as it begins to be read → only to fill a pass |
| `θ` | 0 → up to where nothing is computed |
| Rest between passes (`projection.layout_rest_ms`) | 0 → 500 → 1,000 ms |

S6 needs files to enter and leave as a turn decodes, which a pinned trial does not
do. It replays recorded turns, entries and leavings at the tokens they fell at, so
every arm sees the same ones.

**S7. The check.** The chosen setting, `R*` and today's design: once on the checking
half, then over all 240, then in production for speed over the same long thinking
rounds.

### 8.6 What comes out

One plot, reading against live anchor tokens, with the floor, the ceiling, `R*` and
the 5-point line on it, for the score, random and the spread. The setting taken is
**the cheapest that holds**. If it is no faster than today's and reads no better,
the design is not adopted.

### 8.7 The harness

The trial exists: `POST /v1/substrate/zend/scaffold-trial` answers a question over
pinned files once an arm (`zend/src/session/scaffold_trial.rs`). It needs:

| To add | For |
|---|---|
| The anchor's state: carried or static | S1 |
| What an anchor sees | S2 |
| Which anchors are live, and how chosen: score, random with a seed, spread, share | S3, S5 |
| Laid whole or exact; anchors reading each other live or sealed; `P` | S4 |
| The margin measure | screening |
| Pass times and token counts in each answer | cost |
| The fresh reference beside the arms | S0 |
| A replay of entries and leavings | S6 |

The arms are the trial's own, not switches in production: production has one path,
and it changes when the sweep has chosen. An arm seals nothing, since every one reads
the ingest's own records.

### 8.9 The short sweep

**[Measured]** (BlackWorld, 2026-12-26 and 27; `anchored.rs`, `HeadRead::Anchors`). A
control set of its own, drawn from the code by a script: which file defines this, which
call it, which function this comment describes. Anything whose names or files the battery
uses was dropped. The answer's files stand first of the range, far from the question. The
score is the share of what was asked for that the reply names, in its reasoning or its
answer, within 900 or 1,024 tokens.

| Arm | 16 other files, about 40 sections (32 cases) | 45 other files, about 90 sections (22 cases) |
|---|---|---|
| Today's headers | 83% | 68% |
| Headers, from the prompt's state | +5 ± 6 | −2 ± 8 |
| Headers over the stored bodies, from the prompt's state | | −5 ± 9 |
| One knot a file, twigs of 32 tokens and more | −2 ± 7 | |
| **A header a section, twigs of 32 tokens and more** | **+2 ± 8** | **+5 ± 9** |

- **No arm is better by two standard errors**, where 12 points were asked for. The best
  is ahead in both sets and by little. The sets are too small to say it gains nothing.
- **The static state costs nothing** that shows here either.
- **What anchors see did not matter on its own**: the same headers over the stored bodies
  read no better than over one another.
- **The cost is the host's.** 726 anchors over 91 sections took 12 waves of up to 64 and
  23 to 40 s, near 2 s a wave, with a calibration sweep beside them. A wave's rows are few; each
  anchor's view rebuilds its own slot tables, a few thousand entries on ten layers. Views
  now pass their tables on (`HeadRuns::tables`), which is not measured. Rows that share one
  slot's tables, as §3.4 has them, would not build any.

What would settle it: 60 cases or more of the crowded set, at the cost §3.4 promises and
not at this one.

## 9. Order of work

1. **The control set and the harness**, with S0. Without them nothing can be judged.
2. **The static state (S1)**, on today's headers. The smallest change, and it stands
   alone: if it reads as well, the runs can go whatever happens to the rest.
3. **Many rows over one slot (§3.4)**: a small test that each row equals the same row
   computed alone over the same prefix, and that a second row reads what the first
   wrote. Then S2. If a shared slot cannot be laid, stop here and decide with the
   figures.
4. **Twigs (S3, S4)**, giving `R*`.
5. **The score and the timing (S5, S6)**.
6. **The check (S7)**, then production, then removing what §6 lists.

## 10. Open questions

- Can hits be counted a part and not a section? The score would then know which part
  is read. The counters hold a round a section today.
- Does the drafter need live anchors? Its own K/V layer reads the sealed rows, as it
  does today.
