# Knots and twigs: one prefill through the live parts of a sealed range

Status: **built, and not in production.** The battery scores it level with today's
headers (§8.12), so by §9 production goes on reading headers as
`docs/section_scaffold.md` §3.4 says. An earlier build computed each anchor apart, from the prompt's state; §8.9 measured that
one, and it says nothing of this.

A placed section is read as it was sealed, under a header computed live. This design
keeps that prefill and puts it where its rows are read:

- **Knots**, every placed section's header, as today, and **twigs**, the line each
  part of a section already opens on, are computed live.
- They are **one ordinary prefill**, in the order they stand, **the recurrent state
  carried through them all**: the text the model runs through is knots and twigs and
  nothing else, as today it is headers and nothing else.
- Each of its rows stands **where it is read**, with the sealed bodies between. So
  attention gives it everything ahead: the prompt, the bodies, and every knot and twig
  before it as it now reads.
- The sealed bodies are read and never computed again.

The files are not ingested again and no calibration is asked again (§5).

Figures marked **[E]** are estimates.

---

## 1. Terms

| Term | What it is |
|---|---|
| **Section** | A run of whole parts of a file, up to 200 lines: what is placed, with its own sealed K/V |
| **Part** | One natural piece of a file: a function, a type, a heading's text |
| **Branch** | A file's placed sections: their sealed K/V |
| **Knot** | A placed section's header: name, lines, path, the paragraph written of it, what it defines (`section_scaffold.md` §3.1) |
| **Twig** | The fence line a part opens on: `` ```rust file=… part=… lines=… scope="…" `` |
| **Anchor** | A knot or a twig |
| **Sealed rows** | An anchor's K/V as the ingest computed it |
| **Live rows** | The same tokens' K/V computed at placement, over what is ahead of them now |
| **Run** | The sequence the live rows are computed on: the prompt, then the range as it stands, sealed bodies and live rows |
| **Slice** | A window on a chunk: where it starts in the chunk and how many tokens it holds. Several may share a chunk |

## 2. Why

### 2.1 What today's design leaves

- **One anchor for up to 200 lines.** Below its header a section is only what was
  sealed, and its rows have never seen another file.
- **Headers see headers.** The run they are computed on holds the prompt and the
  other headers, not the bodies between them.
- **A trace of what has left.** A header is kept while its section stays, so one
  computed behind a file that has since left keeps what it took from it.
- **Reading costs decode.** In a deep thinking round, steps that carried headers
  were 11% of the busy time and layout rebuilds 10% (BlackWorld, 2026-12-26).

### 2.2 What is known that bears on this

| Finding | Measured | Bears on |
|---|---|---|
| An anchor works only when it is both sealed with the body and read live | `section_scaffold.md` §4.2 | A twig is sealed in place already, so it can |
| Heads read one after another in a run, the state carried, are read wherever they stand; heads of the same kind each started from the prompt's state were read 4 of 4 near the question and 0 of 4 far from it | 512 tokens on 8 of the 10 KV layers, 2026-12-24 | The carried state |
| Today's headers read as well from the prompt's state as carried, 70% against 69% over 58 cases, 64% against 60% far from the question | §8.9's harness, 2026-12-26 | The same, the other way: the two are not reconciled, and the carried state is what production has |
| Everything prefilled fresh together reads 16 of 16 | `kv_placed_unmask_theory.md` §7.1 | Anchors that see real bodies move toward it |
| Sealed sections read 6 of 6 beside none or one other file, 1 of 9 beside three or more | `section_scaffold.md` §1 | Why anything is read live |

## 3. The design

### 3.1 What is live

- **Every placed section's header**, exactly its own tokens.
- **The fence of every part of at least `P` tokens.** The closing braces, bare
  `impl X {` lines and single imports under it were a third of the parts of the one
  code file counted (17 of 50). `P` is the design's one dial.
- **Order is unchanged:** what enters goes last, beside the question, and nothing
  placed moves (`placed_section_layout.md` §3.2).

### 3.2 What a live row sees

A live row attends to every position ahead of it: the prompt, the sealed bodies, and
every knot and twig before it, live. It reads them and writes only itself. Attention
looks back only, so what each sees is:

| Anchor | Sees | Does not see |
|---|---|---|
| A knot | everything placed ahead of its section | its own body; it has the written paragraph |
| A twig | the same, its knot, and the parts ahead of it in its section | the part it opens |
| The next twig | the part before it, too | |

**So a twig opens the part below it and digests the part above it.** Past the model's
own selection budget each row picks the blocks it attends to, as any row of a long
context does. The picks read the index the sections were sealed with, the live rows'
own entries among it.

### 3.3 The recurrent state

**Carried, as today.** The recurrent layers are given the live tokens alone, packed, as
one text. They run on from the state the last pass left, and leave theirs for the next
section that enters. They never see a body and never know one was skipped.

- What a normal prefill would have that this has not is the state the bodies would
  have left. Only running through them gives it, and that is the prefill this saves.
- The bodies still reach it. A quarter of the layers attend, and what they read of a
  body goes up the residual into every recurrent layer above. Only the three under the
  first attention layer get none.
- The per-layer embedding's few tokens of history run on the same way.

So a live row cannot be computed again alone. It is computed when its section enters,
behind what the run has read, and kept while the section stays (§4).

### 3.4 The pass

**It is a prompt's prefill whose rows have places.** A sequence is given, before its
next wave, the places its rows are to take in its own slot
(`BatchedInferenceSession::place_prefill`). The wave is any wave: the rows are packed
behind the others', and every step that works on packed rows is as it was. Three things
read the places:

| Step | An ordinary row | A placed row |
|---|---|---|
| Claiming chunks | past the slot's end | none: its places hold chunks already |
| The index | its keys are appended, then it selects | nothing is appended; it selects up to its own position (`indexer/select_shared.rs`) |
| Attention | one row of the launch a sequence, writing at its end | one row a run of places, all over one slot's tables, written first and then read (`prefill_utils/shared_rows.rs`) |

The recurrence, the embeddings and the experts are given one span, the sequence's
whole input, as for any prefill. So it is as wide as a prompt's waves are and it shares
their arithmetic.

**It has no waves of its own** (`section_heads/ride.rs`). A slot whose range places
sections with no live rows has a job, the sections still to be read on its run. Every
wave takes the next sections of the jobs that wait as full-depth members, as it takes
glue: 1,024 tokens beside decodes, a prefill's pass where nothing decodes, several
conversations' together. So nobody's decode waits for a range to open.

**Beside replies the cost is the tokens', not the step's.** Gathering heads for one wide
step gains nothing: 32 replies decoding, steps carrying about 950, 1,850, 3,700 and 5,300
head tokens each took roughly 0.15 ms a token over a step without any while the experts
stood on the card, and up to twice that or more late in a run when they did not, whatever
the width (BlackWorld, 2026-12-29, dev build). Fewer head tokens, or cheaper ones, is what
makes it faster.

- **A question waits for its range, a reply does not.** A submitted turn is admitted once
  its job is done. What enters while a turn decodes is placed as it was sealed, and laid
  out again under its live rows when they are made.
- **A pass refused for ground is one pass.** It comes off its run, the sections read
  before it stay read, and the job goes on in a pass half as wide.

**No kernel is changed.** The attention kernel takes a header a row, each naming the
slot's slices and position map and where its new tokens start; rows of one sequence name
the same two. The recurrent kernel is given packed tokens and never sees a place.

**Written, then read.** At a layer every live row's K/V is known before any row needs
it. In one launch the writes and the reads would race, so there are two: the first
selects nothing and writes, the second attends. A twig then reads its knot, and every
twig ahead of it, as they are now, as one long prefill would.

**[Measured]** (BlackWorld, `prefill_utils/tests_shared_slot.rs`,
`qwen4exp/tests_shared_sweep.rs`):

- Rows over one slot equal the same rows computed one at a time in order, to four
  decimals.
- On the released model, 64 tokens placed inside a finished context are the 64 a
  prefill gives there, equal on all nine attention layers.
- Text after the last row changes nothing in the rows before it, bit for bit. A row
  that stands inside its slot has index pages after it, and it is scored against the
  ones it sees and no others: its scores have a column for each and no more
  (`IndexCache::score_rows`).
- 128 rows of 40 tokens over 65,536 positions, 512 blocks a query: 6 ms to write and
  29 ms to read a layer.

**What a deep read costs is decoding what it reads.** A pass of short rows over a deep
range decodes the range for every 128 tokens it adds. A file is stored with a format for
each of a head's four sub-bands, and at level 5 none of 5,302 heads measured had one
format on each side, so the prefill's attention had to choose a format per element, one
format's lanes after another's. Each lane now decodes by its own sub-band's layout, four
tokens at a time, with no choice of format in the way
(`candle-kernels/src/paged-prefill/linear_block.cuh`).

**[Measured]** (BlackWorld, the card alone, `decode_ab bench-prefill`, one attention
launch, median ms; the output's bits are the same before and after):

| Rows | Depth | All Q8_0 | Mixed, before | Mixed, now |
|---|---|---|---|---|
| 48 of 64 tokens | 32,768 | 18.6 | 63.7 | 21.1 |
| 48 of 64 tokens | 65,536 | 20.7 | 66.3 | 23.9 |
| 2 of 512 tokens | 32,768 | 3.1 | 3.8 | 3.2 |
| 2 of 512 tokens | 65,536 | 3.6 | 5.2 | 3.7 |

### 3.5 Slices

The live tokens of a pass are written into **chunks filled one after another**, whatever
sections they are of. The slot holds slices of them:

```
sealed chunks   [ knot | body ........ ][ .... | fence | body ... ]
live chunks     [ knot · fence · knot · fence · fence · ... ]
the slot        live(knot) sealed(body) sealed(body) live(fence) sealed(body)
```

- **Exactly the anchor's tokens are live.** The sealed chunk under a fence becomes the
  slice before it and the slice after it. Nothing of a body is computed again.
- **Every layer is cut alike**, and every layer's live tokens are live, the drafter's
  own among them: a slot's layers share one position map, which names where in its chunk
  each token is. A layer that kept its sealed rows would hold them elsewhere in theirs.
- **The chunks are quantized whole, before they are sliced**, in the gap behind the pass.
  No chunk is ever written through one slice while another is quantized. They are held in
  Q8 on both sides, no format searched for: they are never persisted, and what they cost
  is their time.
- A live row held for a section is its slices and where they stand, laid over whatever
  sealed rows the section then has (`section_heads/overlay.rs`). The section's own K/V
  and its index page are untouched.
- What it costs is more slices in a slot. The kernels walk tokens through the position
  map, so a slice is a table entry and not a launch.

### 3.6 The run

The run holds the prompt and then the range as it stands. A section that enters is laid
at its end, live places open, and one pass writes them.

- **A section that leaves the range leaves the run**, its K/V and its index with it, so
  the run holds no body the slot does not. The live rows behind it were computed while
  it stood, and are kept, as today.
- **A trunk** is a run that has read a range's mandatory sections and no more, forked for
  each opening, as today.
- Live rows are held by what they were computed behind (`section_heads/chain.rs`), so two
  conversations that open on the same files share them.

### 3.7 Settling

**The longer a range holds something relevant, the better it can read it.** A range that
settles (`AnchorRead::settles`) opens on its knots alone. Then a second run reads it with
its twigs while a turn decodes on it (`section_heads/settle.rs`).

- **It goes from the left**, where what stays longest stands: what enters stands last.
- **It carries its own state from the prompt on**, so every row it reads is the row a
  range read whole before its turn would have.
- **What it has read takes the knots' place** a group at a time, 2,048 live tokens, and
  the turn is laid out again with it.
- **When it has read every section it is the slot's run.** What entered meanwhile it reads
  last. What enters later is read on from it at once, with its twigs.
- **It rides decode steps**, behind every range that opens. No question waits for it.
- Without the bodies nothing settles: a section would take other positions with its twigs
  than without.

**A state can be made again near a place, not at it.** A row is read on from the recurrent
state every live row ahead of it leaves, and a run holds the one at its end alone. The
recurrence forgets, so a state held elsewhere, read on over the live rows just before the
place, comes near the one that stood there.

**[Measured]** (BlackWorld, the released model, `qwen4exp/tests_shared_sweep.rs`, 137 rows
of 96 tokens in 71,168). How far the rows read after the place are from the run's own, as
a share of them. Rows as they were sealed are 54% away.

| Live tokens read again | From nothing | From the prompt's end | From the run's end |
|---|---|---|---|
| 0 | 47% | 37% | 25% |
| 96 | 46% | 33% | 21% |
| 288 | 40% | 30% | 20% |
| 768 | 39% | 26% | 18% |
| 1,536 | 36% | 22% | 16% |
| 3,072 | 32% | 20% | 16% |
| 6,144 | 27% | 18% | 15% |

**Rows that are right are not replaced by ones that are near.** Settled a few sections at a
time, each from a state made again over 768 tokens, a range answered 34.5% of 42 questions,
its knots alone 47.6% (−13.1 ± 9.2 points) and the same twigs read before the turn began
54.8% (−20.2 ± 8.7). So the run that settles carries its state, and a state is made again
in one place: a run lost over the bodies. Its live rows are held and laid as they are, and
the last 1,536 tokens of them are read again for the state what enters next is read on from.

## 4. When

| Event | What is computed |
|---|---|
| A range opens | every knot and twig in it, one prefill, less what the trunk has read |
| A section enters | its knot and its twigs, on the run, in the turn's next steps |
| A section leaves | nothing |
| A turn decodes on a range that settles | the next sections' knots and twigs, on a run of their own (§3.7) |
| A run is lost | the last 1,536 live tokens it held, for the state (§3.7) |

**[E]** for a range of 60 sections, a 200-token knot and six fences of 40 tokens each:
12K tokens of knots and 14K of twigs, 26K in all against 12K today.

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
| Views, each with the slot's tables of its own, that anchors were computed in | the rows share the run's |
| Heads rounded out to whole chunks, and passes ended where one is not full | slices |
| Heads each started from the prompt's state (`HeadFrom::Prompt`) | the state is carried |
| The score of which twigs to compute again, and when | a live row is computed once, when its section enters |

## 7. What could be wrong

| Risk | How it would show | Then |
|---|---|---|
| Seeing every body blurs a file with its neighbours | the same rows with no bodies between read better | leave the bodies out of the run |
| Live twigs draw attention from the answer | knots alone read better | raise `P`, or none |
| Twice the live tokens slow a turn | the ride is refused more, an opening takes longer | raise `P` |
| More slices slow a decode step | step time at the same depth | join slices that meet |

## 8. The sweep

> Written for the design of 2026-12-26, whose anchors were computed apart from one
> static state and again by score. Its control set (§8.2) and rule stand. Its arms on
> the state and the score are void.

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

> **Of the earlier build**: each anchor in a view of its own, from the prompt's state, a
> twig reading the twigs ahead of it as sealed. It does not measure this design.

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

### 8.10 Eighty questions of this design

**[Measured]** (BlackWorld, 2026-12-27, build `dccdeebed`). Eighty new questions of
§8.9's kinds, each over about 90 to 105 sections of 45 to 50 files, its answer's files
first in the range and far from the question. The three readings answer each question in
one request, 1,024 tokens each. *Named* is the share of what was asked for that stands
anywhere in the reply; *said*, in its answer proper.

| Reading | Named | Said | Cut at the length |
|---|---:|---:|---:|
| v3's headers | 58.1% | 35.6% | 37 |
| Knots over the bodies | 66.2% | 37.5% | 34 |
| **Knots and twigs of 32 tokens and more** | **84.4%** | **55.6%** | 26 |

| Paired | Named | Better / worse | Said | Better / worse |
|---|---:|---:|---:|---:|
| Knots − v3 | +8.1 ± 4.5 | 15 / 8 | +1.9 ± 5.1 | 14 / 12 |
| **Twigs − v3** | **+26.2 ± 4.7** | **28 / 2** | **+20.0 ± 6.4** | **27 / 8** |
| Twigs − knots | +18.1 ± 4.6 | 23 / 4 | +18.1 ± 6.6 | 26 / 11 |

The errors are one standard error. **The twigs are what gains.** Their cost was timed on
two questions of about 90 sections: 13 to 14 s against v3's 2.7 to 3.1 s.

### 8.11 The twig sweep

What a twig costs is its tokens, so the sweep asks which of them earn it. Two dials, in
the request (`Twigs` in `section_heads/spans.rs`):

| Dial | Values |
|---|---|
| **Part** of the fence that is live | `line`, the whole of it · `file`, up to `part=` · `place`, from `part=` · `scope`, the name of what the part holds · `end`, its last token |
| **Cool-off**: the tokens that pass after a live one before the next twig | 0 · 128 · 256 · 512 · 1,024 |

The parts are swept first, with no cool-off, then the cool-offs over the best one or
two. Beside them stands a ceiling, every section computed live (`live` past the longest
section), on a part of the questions. What wins is asked again on questions the sweep
did not use, and only then on the battery.

**[Measured]** The kinds of part, no cool-off, over the fences of the parts of 32 tokens
and more, 42 to 44 questions an arm, so an arm is good to about 9 points. Live tokens are those of a range of
110 sections.

| Live | File named | Answer said | Live tokens |
|---|---|---|---|
| Knots alone | 71.4% | 35.7% | 17.7K |
| `line` | 83.3% | 64.3% | 51.7K |
| **`file`** | 81.0% | 64.3% | 31.8K |
| `place` | 75.0% | 46.4% | 37.5K |
| `scope` | 69.3% | 45.5% | |
| `end` | 69.3% | 36.4% | |

The file's path is what earns it: `file` reads as well as the whole line for three fifths
of its tokens.

Asked again of the same 42 questions, `file` said 54.8% and knots 47.6%, and named 71.4%
and 75.0%. So what a run of 42 says of two arms moves by ten points and more, and what a
twig is worth is for the questions the sweep did not use.

### 8.12 The questions the sweep did not use, and the battery

**[Measured]** 70 questions the sweep did not use, over the same placed files an arm, the
answer's files farthest from the question:

| Live | File named | Answer said | First token, median |
|---|---|---|---|
| Today's headers | 66.4% | 52.1% | 6.5 s |
| Knots alone | 75.0% | 44.3% | 7.0 s |
| `file` twigs | 78.6% | 57.1% | 10.8 s |

`file` twigs beside today's headers: the file named +12.1 ± 4.5 points, the answer said
+5.0 ± 5.7.

**[Measured]** The battery's 128 questions, one run an arm, 16 at a time, BlackWorld,
2026-12-27. C1 is today's headers, K1 is `file` twigs over fences of 32 tokens and more:

| | C1 | K1 | K1 − C1 |
|---|---|---|---|
| Recall | 53.8% | 53.5% | −0.3 ± 2.3 |
| Grounding | 96.4% | 93.9% | −2.5 ± 2.2 |
| Answer's files placed at the answer | 75.8% | 74.2% | −1.6 ± 2.9 |
| Of the items in view, named | 73.7% | 74.1% | |
| Seconds an answer, mean | 222 | 248 | +25 ± 11 |

K1 scored higher on 16 questions, lower on 18 and the same on 94. **It does not read
better on the battery.** The gain in naming a file does not carry to its recall.

Of the 46.2 points C1 loses, 28.1 are items that were nowhere in view and 18.2 are items
in view that the answer did not name. How a placed section is read bears on the second
alone.

## 9. How it is judged

1. **The rows are right**: `qwen4exp/tests_shared_sweep.rs`, on the released model.
2. **It is fast**: an opening and an entry timed on the card, beside today's headers.
3. **It reads better**: the battery, beside today's headers. Production changes when it
   does, and what §6 lists goes with it.
