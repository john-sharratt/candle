# Hit-driven projection

A dialogue's slot is the model's native window, on the rotation it was trained
with, holding the K/V of whatever the model's own indexer keeps asking for. A
pool sized by the card (§7.2) stands behind it, its index rows on the device
and its K/V in the warm tier. The indexer scores the whole pool as it prefills
and decodes; what it would have read, had the K/V been there, is loaded at the
next projection, and what it stops reading leaves.

Admission runs in two phases. The pool admits whole conversations — the
dialogue itself, its inherited lineage, a conversation a working-set group
holds — by provenance's score and their hits.
The slot admits rounds of those conversations: a request and its answer, a
call and its result, each carved where a real conversation could have been
cut.

The knowledge base's files are not conversations and take neither phase. Each
is cut into sections sealed as members of the system prompt's `files`
collection, chosen for a question in three phases and placed in the
collection's own range (`docs/provenance_system_collection.md`,
`docs/placed_section_layout.md` §3.1–§3.5, `docs/provenance_selection_v2.md`,
`docs/section_scaffold.md`). A placed section is one round to the hit
machinery (`RoundKey::of_section`, `projection/rounds.rs`): §5 and §6 count
its hits as they count a turn's. Where §7 and §8 name a reading, a folder
summary, a guide or a journal note as a piece, they mean a conversation of
that kind placed as turns; zend's knowledge base holds none
(`projection/files_kinds.rs`).

This replaces the minimum YaRN factor and the dialogue's fixed budgets as its
admission rule: the `working_set` shares in `zend/src/prompts/projection.yaml`
stay only as caps inside the score-ordered slot fill (§7.2). It applies to
every model whose attention selects — Qwen4-35B-A3B, which every daemon runs
(`docs/qwen4_35b_a3b.md`), and Qwen3.8-Flash-Next; a model whose
attention reads every position takes none of it.

## 1. Why

The findings this answers were measured on Qwen3.8-Flash-Next, whose trained
window is 262,144 positions, and are in
`docs/results/model_not_seeing_context_2026-11-12.md`,
`docs/results/theorem_depth_tests_2026-11-10.md` and
`docs/qsa_stratified_selection.md`. In short:

- **Nothing is guaranteed a seat.** Each window of a query's selection spends
  the checkpoint's budget of 2,051 cells on the blocks its indexer ranks
  highest. The system prompt is attended only when its blocks rank, and at
  230K tokens they get 4–16 of their 69 blocks.
- **Production runs off the trained rotation.** `rope: min_yarn_factor: 2` puts
  every sequence on the ×2 rung, though the checkpoint was trained to 262,144
  positions at ×1 and its vendor advises a YaRN factor only when a context
  needs one.
- **The slot is larger than the trained window.** The dialogue's budgets sum to
  about 428K tokens, so the selection chooses among far more than the indexer
  was trained to choose among, cut into windows the checkpoint never saw.
- **Relevance is decided before the model reads.** Provenance fills the slot
  from its own scores. What the model's indexer then reads, and what it would
  have read, is not fed back.

## 2. The design in one page

| Part | What it is |
|---|---|
| **Rotation** | Every sequence on rung 1, the trained RoPE. The slot stays inside the trained window unless one exchange's floors alone pass it. |
| **Pinned ranges** | Declared ranges of the system prompt that every attention query attends, outside the selection budget, in their declared place. |
| **Pool** | Whole conversations as candidates — the dialogue, its inherited lineage, and every conversation provenance proposes — up to 2M / 500K / 256K tokens by card, at least 6 / 4 / 4 of each kind. Index rows only, at the sampled layers; no K/V moves until the fill places a round. |
| **Rounds** | The carving unit: one whole turn. Every slot of rounds opens each exchange on its request and closes it on its answer. |
| **Slot** | The pool's best rounds, K/V loaded, at most the trained window (1,048,576 positions on Qwen4-35B-A3B) less one append's reserve, seated at compact positions and selected in windows of 262,144. |
| **Hits** | Per round, how often the indexer selected its blocks (loaded) or would have (unloaded, the shadow scan), on a sample of the selecting layers, over every prefilled and decoded query. |
| **Openings** | A turn's opening is prefilled once, in chunks of at most `reserve_tokens` with a boundary between them; its hits move the slot at the next boundary. |
| **Projection** | At each projection boundary, hits move each round's score, the pool is re-chosen by conversation, and the slot by round: pins, floors, then score, each kind under its share of the room. |
| **Journals** | What leaves the pool is carried by journal notes. |
| **Knowledge base** | Files as sections of the `files` collection, in a range of their own; a placed section's hits are counted as a round's (`docs/placed_section_layout.md`). |
| **Kept objects** | What the substrate holds that no model computed — accounts, threads, tokens, world state, journal text — is exported as text before the model changes and imported after (§13.4). |

## 3. Terms

- **Piece**: one conversation the pool admits or drops whole: a conversation a
  working-set group holds, one link of the inherited lineage,
  or the dialogue itself.
- **Round**: one unit the slot places or removes whole, carved from a piece by
  the round grammar (§8.1): one whole turn of it.
- **Cell, block, chunk**: a cell is one position. A block is `ratio` cells
  (four on Qwen4-35B-A3B and on Flash-Next), one row of the index and the unit the selection ranks
  (`qsa_select.rs`); the checkpoint's budget is 2,051 cells, about 512 blocks.
  A chunk is the 32-token unit K/V is stored and quantized in, and plays no
  part in selection or hits. Hits are counted per block.
- **Pool**: the pieces whose sampled index rows are resident for this sequence.
- **Slot**: the rounds of the pool whose K/V is loaded. Only the slot is
  attended.
- **Selecting layers**: the layers that have a QSA index, in layer order
  (ten on Qwen4-35B-A3B; twelve on Flash-Next, layers 3, 7, … 47).
- **Sampled layers**: the selecting layers at the configured percentiles
  (§6.1).
- **Hit**: one block chosen by one query at one sampled layer, by the real
  selection or the shadow scan (§6).
- **Boundary**: a point where the projection runs. A reply reaches one at a
  line feed past the content gate and once `reproject_every_n_tokens` (64)
  tokens have passed since the last boundary, and never inside a tool call
  (`provenance::boundaries`, `scheduler/decode_state.rs`); each chunk of a long
  opening ends at one, the opening's last does not (§7.4).
- **Stride**: the queries between two boundaries.

## 4. Rotation

The slot holds at most `L0` positions, the schedule's trained window: the
checkpoint's own `qwen4exp.context_length` (`Qwen4ExpConfig::max_position_embeddings`,
`qwen4exp::rope::schedule`): 1,048,576 on Qwen4-35B-A3B, 262,144 on Flash-Next. A sequence's rung is a function of
its reach (`docs/progressive_yarn.md` §8), so a slot inside `L0` is on rung 1
at every wave: the frequencies and the temperature the checkpoint was trained
with.

- **The minimum factor is removed.** `rope: min_yarn_factor` leaves
  `projection.yaml`, and the schema field, its error
  (`projection/error.rs`) and the minimum-factor argument of `rope_key`
  (`candle-conversation/src/models/identity/rope_key.rs`) go with it. No
  deployment sets a floor.
- **The substrate starts empty.** The minimum factor is part of the model's
  identity key (`models/builder/mod.rs`), so removing it makes every sealed block
  another model's, and the model binding refuses the old substrate
  (`persistence/model_binding.rs`). That is what it is: past the first
  attention layer, every block's K and V were computed by layers that attended
  under ×2. No model-derived record is carried across. zend's and npcd's
  substrates are moved aside on every member when the build rolls out
  (§13.4); the knowledge base's sections are sealed again by ingest,
  and zend's conversations and npcd's NPC memory start empty.
  What no model computed — the custom objects and the blobs they name, and
  npcd's cast — is exported as text first and imported into the new
  substrates. Journals are git repositories outside the substrate and are
  untouched.
- **The reserve is one append, not a reply.** The slot's pieces fill
  `L0 − reserve_tokens` (default 16,384). The slot is re-chosen at every
  boundary (§7.2), so it only has to hold what can arrive between two of them:
  one cadence of decoded tokens and any tool calls written within it, or one
  prefill chunk (§7.4). A reply of any
  length ends inside rung 1, because each boundary sheds what the next stride
  needs, down to the floors of §8.5; what gives way when even those pass the
  slot is in §7.2.
- **The higher rungs stay for callers that drive a sequence past `L0`
  themselves** (the YaRN gates, a plain-prompt conversation), and for one case
  in zend's dialogue: one exchange whose floors alone pass the slot (§7.2),
  which moves the slot to the rung its reach needs.
- **Re-seating is free.** Keys and index rows are stored un-rotated
  (`progressive_yarn.md` I1) and rotated as they load, so seating a piece at a
  new compact position rewrites nothing.

## 5. Pinned ranges

A pinned range is a span of the system prompt every attention query attends,
at every selecting layer, whatever its score.

- **Declared in the schema.** A system-prompt item carries `pin: true` — a
  section, a section-tree node (every branch's variant of it) or a collection
  (every member, as it stands at each projection) — and `system_prompt:
  pin_tokens:` bounds them. zend flags the persona and the dials'
  instructions (`reasoning_stance`, `thinking_effort`, `response_length`),
  the `role` and `driven` options, `history_stance`, both grounding variants,
  `journal_intro`, `journal` and `tools_overview`: the short text that says
  how the model works, which beside a knowledge base range of 360,448 has to win a
  seat among a query's 2,048 to be read at all. The tools' signatures are not
  pinned, and are selected by score. Projection marks each emitted section
  with its pin
  (`ResolvedSection::pin`, `projection/pins.rs`).
- **Pinned in place.** A pin marks where an item already is; it never moves it.
  System-prompt sections are sealed after the sections above them, so the slot
  seats the system prompt in its declared order and the pinned ranges are
  wherever their items fall.
- **Outside the budget.** Pinned blocks are attended in addition to the
  selection's `top_k + ratio − 1` cells, as the forced recent span is
  (`Recent::Forced`, `qsa_select.rs`). They never enter the ranking, so they
  take no candidate's seat.
- **Carried as ranges.** Beside the prompt span (a single leading length,
  `IndexCache::set_prompt_end`, which a stratified selection ranks in every
  window), the index cache holds up to four `[start, end)` position ranges
  (`IndexCache::set_pins`, `qsa_select::MAX_PINS`), declared after each
  projection walk from the pinned sections' places (`pin_ranges_of` in
  `candle-conversation/src/scheduler/projection_assembler/slot_state.rs`) through
  `ManagedBatchedModel::set_selection_pins`. They move with every splice and
  cut, as the prompt span does, and reach the selection kernel as each row's
  block ranges (`PinRow`).
- **Bounded by `pin_tokens`.** The journal section grows by a line per
  stretch of the conversation, so the pinned total is not known at load.
  `pin_tokens` (zend: 2,560) bounds it: every whole pin that fits, in order
  (~2,200 in a dialogue, the workspace map ~600 of them; a coder's ~2,400 of role rules do not fit, and are
  selected by score), then the journal's entries newest
  first until one does not fit (`within_budget`); older entries stay in the
  slot, selected by score. The engine sizes every selection row and its union
  buffer for twice `pin_tokens` in blocks — every pinned section is its own
  sealed page and can end on a short block — plus one straddling block per range
  (`StrataTokens::pinned`, `Strata::pin_blocks`, `max_entries_for`); a row
  whose pins cover more gives up the front of its last pinned range, and is
  never refused (it is built inside a forward). The engine's bound is the largest any
  tenant asks; a sequence that declares pins on an engine bounded at zero is
  warned of at the declaration.
- **At most `MAX_PINS` (4) ranges a row.** Adjacent pinned items make one
  range; past four, the two nearest are joined across the gap between them
  until four remain (`coalesce_ranges`). An item's slot leaves a hole behind
  its text, which splits ranges in positions, but a hole holds no index
  blocks, so joining across one attends nothing more. zend's gaps between
  pinned items are holes, a coder's role rules and the journal's older
  entries aside.
- **The slot is the model's trained window.** There is no `slot_tokens`: the
  slot is `L0` as the engine reports it for its model, so the two cannot
  disagree. The working set's shares and `reserve_tokens` are checked against
  it when the engine is built; the shares and the conversation's `window` are
  caps (§7.2). The system prompt is measured as it is emitted and the fill
  (§7.2) places everything else in what it leaves, so the system prompt needs
  no margin and a slot never leaves the trained window on its own content.
  Only floors that alone pass the slot carry it out (§7.2), and the assembler
  warns when a placement does.
- **Cost.** Every pinned cell is read by every query at every selecting layer:
  at `pin_tokens`, half the checkpoint's own read. Forcing the 8K recent span
  cost +93% decode and confused reasoning after a tool call
  (`qsa_stratified_selection.md`), which is why the catalog is not pinned by
  default.

Pinning makes a range attended. The recurrent layers do not read the slot, so
it does not put the range into their state.

## 6. Hits

### 6.1 The sampled layers

`hits.layers` is a list of percentiles over the selecting layers, default
`[40, 65, 90]`. Percentile `p` over `n` selecting layers is the layer at index
`round(p / 100 · (n − 1))`; two percentiles that land on one layer use it
once. On Qwen4-35B-A3B's ten selecting layers that is the 5th, 7th and 9th; on
Flash-Next's twelve, the 5th, 8th and 11th: model
layers 19, 31 and 43.

Only the sampled layers hold index rows for unloaded pieces, and only they
count hits. The slot holds every selecting layer's rows, as it must: the real
selection runs at all of them.

### 6.2 The real selection

The slot is ranked in `StrataTokens::DEFAULT` windows of 262,144 positions
(`qsa_stratified_selection.md`), each spending the whole budget, plus the
pinned ranges forced and the query's tail; a slot inside one window is the
checkpoint's selection exactly. Nothing without K/V is ever named
in a selection.

Prefill rows and decode rows are selected alike: the wave's selection table
holds one row per query, decode slots first, then prefill rows, and every row
ranks the history it can see.

At a sampled layer, each selected block of a loaded round is one hit for that
round. The lowest score the selection kept, over every window, is that query's
**cut** at that layer; the last window is the shortest, so past one window its
kept scores set it. A row whose visible cells fit inside the budget attends all of them and
ranks nothing: it has no cut, counts no hits, and keeps no query for the
shadow scan.

### 6.3 The shadow scan

The real selection only sees the slot, so on its own it can keep a round and
never bring one in. The shadow scan asks, for what is pooled and not loaded,
what the indexer would have selected had it been there. A turn-by-turn carving
of large readings depends on it: without it, a round outside the slot has no
way back but its base score.

At each sampled layer, the stride's queries are scored against the unloaded
rounds' index rows.

- **In windows ending at the query.** The unloaded rows are cut into windows
  in pool order, each as long as the query's own context — its `C` candidate
  blocks (`qsa_shadow.cu`). Each window is seated directly behind the query:
  a window of `L` rows rotates its row `j` at `(C − L + j) · ratio`, on the
  sequence's own rung, so the query is the one the real selection used,
  rotated where it already is. The indexer ranks a context of the length the
  slot gives it, never longer than it was trained on, and its scores are on
  the scale of the real cut.
- **Windows hold unloaded rows only.** The slot's prompt and pinned ranges are
  already attended and are not repeated in any window. The work is bounded by
  the pool, not by the window count: every unloaded row is scored once per
  query whatever `C` is, and a window's top-k is linear in its length, so a
  small `C` early in a dialogue makes many short windows for the same total.
  A window no longer than the budget keeps every block, and the cut alone
  decides its hits.
- **A hit is a block that would have been read.** Each window ranks its blocks
  as the real selection ranks the slot's: the checkpoint's budget, one
  window. An unloaded block is one hit for its round when it is in its
  window's selection **and** scores above the query's cut. The first condition
  keeps it to what the indexer would choose from a context that size; the
  second keeps a window of nothing relevant from handing out a full budget of
  hits.
- **Weighed as real hits.** A shadow hit counts into the same counter, at the
  same weight, as a hit on a loaded round. Above the cut it would have
  displaced a block the selection did read, so it is evidence of the same
  strength, and an unloaded round can outscore a loaded one on what the
  indexer asks for.
- **The same three layers.** The shadow scan runs at the sampled layers
  (§6.1) and nowhere else; those are the only layers whose index rows the
  pool holds for unloaded rounds.
- **Once per boundary, in one launch per sampled layer.** The stride's index
  queries on the sampled layers are kept beside the stride (four heads of 128
  F32 per token per layer: about 0.4 MB for 64 decoded tokens on three
  layers), each with its cut record — the lowest score the real selection
  kept, the query's position, its candidate blocks and its tail cells, which
  the selection kernel writes per row. The hit count's own launch copies them
  into slot `position mod 64` of the sequence's kept-query buffer, so decode
  and prefill launch nothing for it. A read of the counters (`take_hits`) asks
  for a scan; the first wave after it that finds thirty-two queries kept scores them
  against every unloaded window at each sampled layer, in one launch over the
  wave's asking sequences, before that layer's count writes the next stride's
  queries over them.
- **Half a stride, not one step's.** The knowledge base reads the counters at
  every decode step (`docs/placed_section_layout.md` §3.4), and a step keeps
  three or four queries. The kernel walks a window's keys once per query on one
  block of its grid, so a step's few queries leave the card almost idle for as
  long as a full stride takes: scanned at every step, a codebase tour's pool cost
  9 ms at each of the three layers, 27 of the step's 54 ms (BlackWorld,
  2026-12-24). Waiting for twelve scanned every fourth step and still took a tenth
  of the wall, 10.5 ms a layer (2026-12-26). Waiting for thirty-two
  (`SCAN_QUERIES`, half the slots) scans every eight to ten steps, about four
  times a second, and scores the same queries: what the scan finds enters a
  quarter of a second later at most, and its rate is over more of them.
- **A prefill keeps its last 64 rows.** A prefilled opening or chunk keeps the
  queries of its last 64 positions, as many as a decoded stride, and only
  those enter the shadow scan. They are the queries nearest the reply, whose
  question has been fully read; the opening's other rows still count real hits
  on the slot.
- **Nothing is attended.** The shadow scan writes counters and nothing else.

### 6.4 Counting

Counters are per round per sequence, on the device (`qwen4exp/hits.rs`). A
device map takes each block to its round, loaded or pooled, rebuilt when a
projection declares its rounds (`ManagedBatchedModel::set_hit_rounds`); after
the selection at a sampled layer one batched launch adds each chosen block
into its round's counter (`qsa_hits.cu`, a span table naming each sequence's
rows, map and counters), and each row that selected adds one query. The
counters are cumulative over a declaration.

**A conversation's tables stand in one fixed block** (`qwen4exp/hit_block.rs`): the
stride's kept queries, the map, the counters and each sampled layer's row map of
the unloaded rounds, one slot of an arena of their own
(`SlotTenant::ChatTables`, `docs/vram_span_partition.md` §9). It is 8 MiB on a
card of 48 GiB or more, two to a region, which holds a map over the trained window
and rows for a pool of 2.2M tokens; 4 MiB on a smaller one. What a table has no
room for is left out from its end, said in the log, and not counted. The block is claimed
when a projection declares the rounds, between forwards, and every later
declaration is written in place, so a wave never needs ground for one. It is let
go of as soon as nothing runs or waits on the conversation
(`Scheduler::rest_idle_hits`): what was counted is still read, from the summary,
and the next turn's projection takes a block again. As buffers of held ground, made
wherever there was room, 1.4 MB of row maps held the span's frontier over 29 GB
for as long as their conversations were loaded (BlackWorld, 2026-12-28).

After the wave's last sampled layer a second launch publishes
each sequence's counters into a mapped pinned block (`qwen4exp/hit_summary.rs`)
— a sequence word, the counts, the word again — as MoE routing publishes its
summary. The reprojection reads the newest finished block at the boundary
(`take_hits`) and takes the difference from its last read; nothing on either
side waits, and what is still in flight is in the next read. A row inside the
budget made no selection and counts nothing.

A counter's identity is the round's: (piece id, round index), stable across
projections (§12 item 8), so the hook that declares them is
`set_hit_rounds`. Counters are kept per sequence, and per round within it.

**A turn's view counts into its conversation's counters, whichever view it
is.** The rounds are declared on the conversation's slot; a turn decodes on a
view carved from it, which shares the slot's counters under the declaration it
was carved under (`qwen4exp::hits::fork_holder`). A mid-decode reprojection
rebuilds the slot, declares again, carves a fresh view and moves the turn's
state onto it, and the counting moves with the state (`hits::move_holder`): the
fresh view counts under the new declaration, and a view finalizing into its
conversation leaves the conversation's own counters as they were. Carried by
the fork alone, every view after a turn's first reprojection counted nothing —
on BlackWorld (2026-11-19) a reply's first read held 228 queries and its next
twenty none — so no round's momentum ever moved and the shadow scan never ran.

A round's **hit density** over a stride is its hits divided by its blocks, by
the number of sampled layers, and by the queries that could have hit it. A
round is loaded or unloaded for a whole stride, since membership changes only
at a boundary, so that count is one of two: for a loaded round, the stride's
rows that made a selection (every such row of a prefill, every decoded token);
for an unloaded round, the rows kept for the shadow scan (at most 64). Each
query is then one unit of evidence whichever way it was counted. Density, not
count, so a long round does not outrank a short one by size. A piece's
density is its rounds' hits over its blocks, on the same denominators. A decoded stride is at most 64 queries, so one
stride's density is noisy; the momentum (§7.1) is what the score reads, and at
a leak of 0.2 it carries about the last five strides.

## 7. Projection

### 7.1 Score

Each round — one whole turn (§8.1) — and each piece carries a base score and a
hit momentum. Pieces and rounds are scored apart: a piece's score decides
whether it is pooled, a round's decides whether the slot holds it.

- **Base** is on the one band a reprojection scores on, `0 ..= 1,000`, where
  1,000 is one full-strength hit (`LINEAGE_BASE`): provenance's normalized
  score for each turn of a retrieved piece, the turn's own belief score for a
  round of the dialogue, as the history is scored today, and `lineage_base`
  for a link of the inherited lineage (§8.4). There is no distance base: the
  dialogue's recent exchanges hold their seats as floors (§8.5), and older
  rounds compete on evidence like everything else. Ties break oldest first.
- **Hit momentum** `h` follows the stride's density `d`:
  `h ← (1 − β) · h + d`, with `β` the leak (0.2).
- **A round's score** is `base · (1 + gain · h)`, and a round with no base
  that the indexer reads is given what its reads alone are worth over the
  `lineage_base` floor, `lineage_base · gain · h` (`ProjectionScores::lift_turns`).
  That credit is every round's — a pooled piece's as well as the dialogue's
  own and the lineage's — so the shadow scan's hits can bring in a turn
  provenance did not score, not only reorder the ones it did.
- **A piece's strength** is its momentum lifted by its own hit momentum,
  `m · (1 + gain · h)` (`docs/zend_working_set.md` §4.3), where
  `m ← (1 − β)·m + fresh` and `fresh` is its best turn's provenance score this
  reprojection. Strength ranks pieces for the pool and never enters the fill:
  every unit of the fill, whatever kind, competes on the band.

`hits.gain` (default 1) and `hits.beta` (default 0.2) are schema fields beside
`hits.layers`.

### 7.2 Choosing the pool and the slot

At each boundary:

1. **Pool, by piece: the candidate set.** The pool is the only set the slot
   fill draws working-set rounds from. Its pieces are the ones holding a
   floor (§8.5), then pieces by strength (§7.1) — one the turn's loop
   withheld left out
   (`docs/zend_working_set.md` §4.5) — kind by kind. A piece enters or leaves
   the pool whole, with its index pages only: no K/V moves for a pooled
   piece until the fill places one of its rounds.
   - **The scan's leaders first.** Each kind's minimum count is filled first
     by the pieces this boundary's scan scores highest — by their fresh
     score, not their strength — and then by strength
     (`WorkingSet::choose`). Hits reorder what the question ranks; they never
     push it out of the pool. Without this, a piece the indexer had read
     during the opening — whatever the slot held — out-ranked
     by its lifted strength a piece the question named.
   - **Size, per card: the larger of a token budget and a count per kind.**
     2,000,000 tokens on the 72 GB card, 500,000 on the 24 GB card, 256,000
     on the 16 GB card (`working_set::PoolSize::for_card`) — the smaller
     cards' pools give their index rows' device memory back to the expert
     zone, which on the 24 GB card sat on its floor while the QSA index held
     3.7 GiB — and at least 6
     pieces of each kind on the 72 GB card and 4 on the others — readings,
     folder summaries, guides and journal notes each filled to its count by
     its own strength before the token budget is spent by strength across
     kinds. A run of large readings cannot crowd the other kinds out.
   - **Type shares bind here.** Documents hold at most 35% and configuration
     15% of the pool's token budget (`docs/zend_working_set.md` §4.10): a
     measure on what provenance proposes, not on what the indexer picks. The
     budget, not the pooled readings' running total, so a type's room does
     not move as the pool fills.
   - **The working set is the pool** (`working_set::WorkingSet::observe`):
     its membership is chosen again at every observation by these rules,
     and the scheduler pools the slot's placed pieces and then the working
     set's members in their order (`scheduler::pool::pool_order`).
   - **Admission is not throttled.** Every piece that ranks in at a boundary
     enters the pool at that boundary. Its index pages come from memory when
     resident or cached (§7.6), from the redo log when cold; the reads run in the
     reprojection's `pool:index_read` span, and their count, bytes and time
     are logged (§12 item 26).
   - **The pool keeps an insertion order.** A piece keeps its place in it
     from when it entered until it leaves, and the slot seats placed pieces
     in that order (step 6), never by strength.
   No configuration overrides the pool's size, in `projection.yaml` or the
   machine config. The slot is the same on all three cards. The pool is per
   sequence: each dialogue chooses its own.
2. **Shared index pages.** A piece's sampled-layer index pages are placed on
   the device once per card, whichever sequences pool it, and refcounted: a
   sequence pooling a piece takes a reference, one dropping it gives the
   reference back, and the pages are released when the last reference goes.
   Many pool pieces are file readings every dialogue shares, so pool memory
   grows with the distinct pieces pooled, not with the dialogues open. Hit
   counters stay per sequence: the shared page says nothing about who read it.
   The pages are read-only once placed, so a sequence's selection, the shadow
   scan and the hit map all address them through the span's descriptor tables
   (AGENTS invariant 2b) without a copy. They live in the span's KV-regions
   tenancy, beside the slot's index pages, allocated from the region pool.
   Index pages are sealed and persisted with a record's K/V (warm, and in the
   redo log), so a piece's rows come from wherever its K/V is: a cold piece's
   rows are read from the log on admission and it is scored from the boundary
   after they land.
3. **K/V only for what the fill places.** A pooled piece's K/V stays where
   it is — hot, warm or cold — until the fill places one of its rounds. A
   round placed from the warm tier loads at PCIe speed; a cold one loads from
   the redo log, one boundary later, and holds no room while it is in
   flight: the slot is filled without it, and it is placed at the next
   boundary if it still ranks. A round placed in the slot is hot.
4. **Slot, by round.** One fill replaces the budget passes of the working set
   and `select_conversation`, and `slot_room` with them. Its room is
   `L0 − reserve_tokens`, less the system prompt as emitted (pinned ranges
   included) and what the turn has already appended. Rounds in this order:
   1. **Floors** (§8.5), in their own order: the current exchange (its first
      turn, its newest tool turn and the reply as it grows), the dialogue's
      first exchange's floor, then the recent exchanges newest first.
   2. **Everything else by score**, highest first, whichever piece it comes
      from, each round admitted only while its kind is under its cap and its
      kind's entry allowance (step 5) has room. A round of a piece not yet
      placed brings the piece's floor — its first and last turn — with it,
      and is admitted only if all of them fit.

   Every other group of the projection, on the dialogue's layer or any
   other, is part of the last tier: each exchange it selects is a unit, whole,
   at its selection score, under its layer's `window` as cap (the dialogue's
   `window` for a group on the dialogue's layer). On a selecting engine
   nothing is flexed; the flexbox sizes the layers only for a model that does
   not select.

   **When the floors pass the room, they give way from the bottom.** A recent
   exchange that does not fit sheds its tool turns, oldest first, and leaves
   whole once it has none left; the recent exchanges go oldest first. If the
   current exchange alone still passes the room, its own older tool turns go,
   oldest first; its first turn, its newest tool turn and the reply stay.
   Only when those and the first exchange's floor alone pass the room does
   the slot run past `L0`, on the rung its reach needs (§4), and the
   assembler warns. A reply therefore stays on rung 1 unless one exchange's
   request, newest result and reply alone outgrow the trained window.

   **The caps are shares of the room, and they sum to it.** Each kind's cap
   is its share of the room this projection has, so no kind can crowd
   another out and the slot never passes the trained window, whatever the
   system prompt's tools section or the reply's length:

   | Cap | Share of the room | At a 646K room |
   |---|---:|---:|
   | `readings` | 12% | ≈ 78K |
   | `folders` | 1% | ≈ 6K |
   | `guides` | 3% | ≈ 19K |
   | `journals` | 6% | ≈ 39K |
   | `window` — the dialogue's own rounds and the inherited lineage, its floors included | 78% | ≈ 504K |

   The room is `L0 − 16,384` (the reserve) less the system prompt as emitted,
   its reserved ranges at their full size — the knowledge base's 360,448
   among them — less the turn's own appended tokens: about 646K on
   Qwen4-35B-A3B's 1,048,576 slot (`zend/src/prompts/projection.yaml`, the
   dialogue layer's `working_set:` block). A round whose kind is at its cap is
   skipped and the fill goes on to
   the next by score. Floors count toward their kind's cap but are never
   skipped for it. The caps bound conversations placed as turns: inside the
   knowledge base's range the kinds compete on one band, uncapped by these
   shares (`docs/placed_section_layout.md` §3.5).

   **A reading has a minimum and a maximum** (`projection/fill.rs`). Before
   the rounds by score, the readings the pool ranks highest by momentum each
   take their best-scored round and their floor, strongest first, until half
   of `readings` is placed this way (`minimum_cap`); what the minimum places
   does not leave at that boundary. No one reading takes more than two fifths
   of `readings` (`reading_piece_cap`, ≈ 31K at a 646K room): its next round
   is skipped and the room goes on to the next by score. Without them, one
   large file took the budget: on 2026-11-20 (e) the largest reading held
   70–87% of `readings` in the projections measured — `scheduler/mod.rs`
   (18,740 lines) 16 of 104 rounds, ~52K — and a 7-round file the pool ranked
   first got none, its rounds each outscored by the large file's
   (`docs/results/dependency_battery_2026-11-20_e.md`).
5. **Rounds in and out: a third of a budget per boundary.** At most a third
   of each working-set kind's cap — counted in the placed rounds' K/V tokens,
   rounded up to whole turns, a new piece's floor included — may enter the
   slot at one boundary, so no budget is flushed at once and what the
   momentum carries comes in over a few boundaries. The first boundary after
   a new user message has no allowance: the question changes what is read,
   and it chooses its rounds whole. The minimum is outside the allowance.
   Rounds leave only as entries scored above them need their room, the round
   the model's own selection read least first (its turn's lift less one,
   `ProjectionScores::reads`), then the lowest scored; a round displaced does
   not enter again at that boundary. The selection's reads are what tells a
   large file's unread rounds from a small one's read ones: in (e) the model's
   selection gave `recorded_reply.rs` four times its share of the slot's
   hits and `scheduler/mod.rs` a quarter of its. A piece whose last tool turn
   leaves goes whole, floor and all, only when the entry outscores its floor
   as well. A round entering the slot has its K/V and its remaining
   layers' index rows brought to the device; one leaving keeps its sampled
   rows while its piece stays pooled.
6. **Seating: stable.** Slot rounds are seated at compact positions: the
   system prompt in its declared order, then the lineage, then each placed
   piece in the pool's insertion order (step 1) within its kind's group —
   the groups in the schema's layer order — with its rounds in its own order,
   then the dialogue's rounds as the projection orders them. A piece
   entering is seated where its insertion order puts it, a piece leaving
   closes its gap, and nothing else moves, so a rebuild keeps the slot's
   prefix up to the first change (`scheduler/piece_identity.rs`).

### 7.3 Membership and positions

The dialogue's own
exchanges are placed by birth, not re-chosen by score
(`docs/placed_section_layout.md` §3.7): at every boundary of a
request the slot holds the current exchange and the newest past exchanges its
window holds — its share of the room before the request appended anything,
the same at every boundary since the system prompt's ranges are their full
size whatever they hold — every turn of each, none shed
(`projection/dialogue_fill.rs`). Between requests the oldest whole exchanges
drop out of the window's far end. Step 4's floors, `recent` and scored older
rounds do not apply to the dialogue's own exchanges; the knowledge base
is placed by relevance in its own range (§3.1–§3.5 there).

The slot's membership changes only at a boundary, and a reply crosses many of
them. Between two boundaries the slot's positions are fixed; at a boundary the
slot may be renumbered under a reply in progress, as reprojection does today,
and the reply's own tokens move with it.

A piece chosen at a boundary is loaded through the deferred placement the
scheduler already runs (`scheduler/decode/decode_step.rs`, the deferred glue fire): its
K/V comes up from the warm or cold tier while the sequence's next wave is
built, and the sequence decodes against the slot once the placement lands. A
piece leaving the slot is released at the same placement.

### 7.4 Openings

A turn's opening — the user's turn, or a tool result — is prefilled once,
against the slot the last boundary chose. Its prefill rows are selected
(§6.2), so the sampled layers count real hits and its last 64 rows are kept
for the shadow scan, exactly as decoded queries are. **No boundary fires at its
end**: the reply decodes on the slot the question was prefilled against, so
the recurrent layers' state and the attended K/V were computed together. The
first boundary after it is the rule's first in the reply — a line feed past
the content gate, or the cadence 64 tokens in. A boundary fired at the
opening's end
re-chose the slot with nothing forwarded over it but the token or two after
`<think>`, and was never measured; on 2026-11-20 (c), with the request read
once, the direct questions' declines named the journals and guides that slot
held. The first boundary to score the question is the question's
**opening**: the first after a new user message chooses its rounds whole, with
no allowance (§7.2 step 5). A new question marks it on the dialogue's working
set even when the set was cleared away when the dialogue opened
(`Substrate::working_set_clear_withheld`) — missed there, the first question's
slot was filled a third of a budget at a time.

**No early strides.** A reply's strides are the rule's from its first token:
the opening's last 64 rows give the shadow scan its first queries over what
the question pooled, and the first boundary applies them. Boundaries at 8, 16
and 32 reasoning tokens were tried (2026-11-20, batteries (a)–(d)) after the
answer file of "where is `recorded_reply` defined" entered at the 64-token
boundary, once the reasoning had written that it had read nothing holding the
symbol; they cost three reprojections (about 215 ms each on the 72 GB card) in
a reply's first 32 tokens, and went with the boundary at the opening's end
(`docs/results/dependency_battery_2026-11-20_e.md`).

An opening longer than `reserve_tokens` is cut into chunks of that length
with a boundary between them, so a long tool result moves the slot as it
arrives and the slot never passes `L0`. Each chunk is prefilled once, against
the slot the boundary before it chose.

The prefill group carries an opening no further than its next multiple of
`reserve_tokens` (`ActivePrefill::stops_every`). Where a chunk lands on one
with tokens still to come, the opening waits (`awaiting`), rides no group,
and its reprojection is queued like a decode's. The reprojection holds the
turn as an opening rather than a decode (`scheduler/held_turn.rs`): the same
swap, the opening's prefilled part captured as the turn's tail and counted
against the slot's room, and on completion the opening goes back to the
prefill group on the carved view to prefill its next chunk. A reprojection
that does not run — a selection the slot already holds, or no ground for
the scan — lets it go on against the slot it has. A staged or captured
calibration prefill is not cut: its projection points and recurrent arms are
its own.

**A projection forwards nothing again.** A rebuilt slot carries the turn's
tail whole, and the turn samples on from its pending token. What the
projection placed reaches the recurrent layers through the tokens forwarded
after it. The re-feed — the turn's last 8 tokens forwarded again over every
rebuilt slot, the recurrent state folded on top — was built and withdrawn
(`docs/archived/reprojection_refeed.md`): it wrote each boundary's last tokens into
the recurrent state twice, and the reasoning it ran under looped.

**A request is read twice; every other opening once.** The question a new
user message opens is first prefilled, on the conversation's own slot,
to the token before its last, so nothing is sampled. That reading is scored
like a boundary — the question chooses the knowledge base's sections through
the three phases, with every other request waiting (`scheduler/first_files.rs`,
`docs/provenance_selection_v2.md` §9.10), its fresh scores feed the working
set's momentum, and the
boundary takes the question. Its hits on the
knowledge base's sections are kept as the range's first step
(`docs/placed_section_layout.md` §3.2). They count the mandatory seed files,
which the knowledge base places in both readings. Their rates seed the files set's hit momentum,
and the opening orders the range by it, as the first decode step would. What
the reading's hits rate is where the question's attention went, whatever slot
held it. Its hits on the conversation rounds are discarded, as is its view:
nothing was sealed, so the parent stands where it stood. The turn is then
submitted again unchanged, and its opening projection places
what the question ranked, chosen whole, before the question is
prefilled the second time and the reply decodes
(`scheduler/first_reading.rs`). The second reading only prefills: like every
opening it takes no boundary at its end, so its slot is the first reading's
ranking until the decode's own boundaries move it. A
first reading that cannot be scored fails the turn.

A tool result, a turn group's case, a calibration's staged prefill and a
replay are read once. The failure that would have justified reading them twice
was attention never reaching a seat the slot held (§1), which the one window
over a trained-length slot and the pinned ranges answer directly; a second
prefill of every tool result is a cost with nothing left to buy.

### 7.5 What provenance does now

Provenance proposes pieces for the pool and gives their turns their base
score. It no longer decides what is attended: with only index rows to pay for,
it can propose many times what the slot holds, and the indexer's hits — the
real selection's on placed rounds, the shadow scan's on pooled ones — decide
which of that is loaded. Only what the fill places moves its K/V.

### 7.6 The index page cache

Every pooled turn's index pages are read at each boundary that admits its
piece, and the redo log is opened unbuffered, so a page found nowhere in memory
is an NVMe read. The pages a pool reads are kept in one host-memory cache
(`index_page_cache/`), process-wide and shared by every substrate. It replaces
the weak map of the pages a slot held and the pool's read ring: one structure,
one eviction rule.

- **One slab, allocated once at startup, after the expert tier.** Its target is
  a share of host RAM, `total / 24` capped at 8 GiB (`HostRamBudget::
  index_cache_bytes`): 8.47 GB on BlackWorld's 189 GiB host, ~2.7 GiB on a
  64 GB host, ~1.3 GiB on a 32 GB one. The bytes come out of the tier pool beside the warm
  KV floor, so the expert tier is sized against a machine that already holds
  the cache. The slab is taken by the first of these that succeeds: the whole
  target pinned; half pinned and half pageable; the whole target pageable;
  then halving the pageable target down to 1 GiB. Below 1 GiB nothing is held
  and every page is read from the log. Pinned bytes are accounted as
  `PinnedUse::IndexPages`.
- **Blocks of power-of-two size classes**, 4 KiB to 4 MiB, carved from the
  slab as they are first needed and returned to their class's free list. A
  page larger than the largest class is read into ordinary heap memory and
  not cached.
- **A read lands in its block.** A cold page is read from the log straight
  into the block its record's size names — one copy out of the log's aligned
  window, where it was a zeroed buffer, a payload copy and a shared copy. The
  record's header and CRC are checked in the block, and the page is the
  payload's range of it.
- **Found by record, not by stream.** An entry answers only while the
  substrate names the same page record (`RecordIdentity`) for its stream, as
  the weak map's did.
- **Least recently used, unheld first.** A page a slot, a pool or a placement
  still holds is never evicted; a hit moves its entry to the newest end. When
  a class has no free block and the slab has nothing left to carve, the least
  recently used unheld entries of that class are evicted.
- **Nothing holds a page for longer than it reads it.** A restored section is
  registered by its stream (`SectionPages::insert_logged`), and its page is
  read through the cache when a slot borrows the section. A restore checks that
  the page reads and lets the bytes go, outside the cache. **The end of the
  section's generation is the one exception** (`logged_pages`): the index names
  the page no more while the resident copies go on serving, so whoever ends the
  generation reads the page first, and the section's entry holds it from then
  on. Held for every
  restored section, 6,656 knowledge-base pages took all 8.47 GB of
  BlackWorld's slab for good (2027-01-02): 11 hits since start against 77,650
  reads that found no block, and every projection read all its turns' pages
  from the disk, 88 ms each.
- **A block outlives its uploads.** Placement uploads a page's codes and
  scales from the page's own bytes, without decoding them into copies. From
  pinned memory that upload is asynchronous, so placement waits for its own
  copies before it returns: the caller's borrow of the bytes covers the
  copy, and an entry is evicted only when nothing holds it. No block is ever
  re-tenanted while a copy reads it, and nothing else has to know.
- **A refresh places its pages together** (`pool_positional_states`): the
  pool reads every page its walks need, holds them, and hands them over in
  one call, which places every missing layer of every page in one launch and
  waits for the copies once. Placing page by page cost one launch and one
  wait each, 8–35 ms of a steady boundary and ~240 ms of a first one.
- **The cache's state is reported** in the memory report's host section:
  the slab's pinned and pageable bytes, bytes in use, entries, and hits and
  misses since start.

## 8. The conversation

### 8.1 The round grammar

Every piece placed in the slot reads as a conversation that could have
happened: the user speaks, the assistant answers it, a tool's result follows
the call that asked for it. No carving ever seats two user turns or two
assistant turns side by side.

A conversation of tool use has one shape:

```
U request · (A call · U result)* · A answer
```

- the **request**: the user's turn that opens it;
- each **tool round**: the assistant's call and the result returned for it;
- the **answer**: the assistant's closing reply.

The turn store keeps a turn as a user record and an assistant record
(`Conversation::couple_turn`): turn `n` is the result of call `n − 1` and the
reply that makes call `n`. **The rounds the slot places are whole turns**
(`projection/rounds.rs`): round 0 is the first turn (the request and the
first call), the last round is the last turn (the last result and the
answer), and the rounds between are the tool turns. The first and last turn
are the piece's floor: when any round of a piece is placed, its floor is
placed with it. Every turn is placed whole, so every carving reads `U A U A …`
from the request to the answer.

- **Whole turns, never records.** A turn's index pages always start and end
  with the turn, so a whole turn is always placeable with every row it has.
  The page edge between a turn's two records is only where the seal cut one.
  Turns sealed before the creeping wave group cut there (bc47bed15,
  2026-11-15) have a page straddling the edge. Measured 2026-11-18, a
  reading's turn with pages `[0, 4858, 4907, 4908]` against an edge of 4850
  could not be placed a record at a time, and every reprojection of a
  dialogue that carved it failed. So records are never placed alone, and
  nothing reads the record edge.
- **A dropped tool turn parts a call from its result.** In a run of kept
  turns, each call is followed by its own result. At a gap, a kept turn's call
  is followed by the next kept turn's result, for another page. The result's
  fence names its own file and lines. The battery measures what the gap
  costs.
- **Ragged, not padded.** Each turn ends on its own partial chunk and partial
  block, as every system-prompt section already does (§5). Seated turns take
  consecutive positions; the short tail is a short page in storage, never
  dead positions in the slot.
- **Seated in their own order.** Kept turns keep the order they were read in,
  so the pages they hold read in file order.

### 8.2 A file is sections, not a reading

A file is not read as a
conversation of `file_read` rounds: `zend/src/code_read/` cuts it into chunks
of whole lines, at most `PAGE_LINES` (200) each, and seals each into the
knowledge base as a member, its text
prefilled and never decoded, and the knowledge base places those sections by
relevance in its own range of the system prompt
(`docs/provenance_system_collection.md` §7,
`docs/placed_section_layout.md` §3.1–§3.5). A placed section is one round,
named by its scan id (`RoundKey::of_section`), with a hit counter of its own.

### 8.3 The dialogue

The dialogue is carved by the same grammar, in whole turns, and each exchange
is a piece of it for the floor rule: its first turn and its last, never the
user's turn without its answer. Its own exchanges are placed by birth (§7.3);
the two rules below act on the other groups of its layer and on the lineage.

- **Recent exchanges are floors, whole.** The current exchange and the
  `recent` (16) before it hold every turn they have, and give way only as
  §7.2 says when the floors pass the room: tool turns oldest first, then the
  exchange whole. The current exchange keeps its first turn, its newest tool
  turn and its last.
- **Older exchanges compete by score.** An older exchange's first and last
  turns are one unit of the fill, the **pair**, scored from their turns' base
  and lifted by their hits; a plain question and answer is one turn, its own
  pair. Each of its tool turns is a unit of its own, scored the same way, and
  is admitted only with the pair: a tool turn that ranks before its pair
  brings the pair with it and enters only if both fit. So the history is
  score-ordered, and what remains of any exchange opens on its request and
  closes on its answer. A reading's floor comes only with its first placed
  tool turn (§8.1).

### 8.4 The inherited lineage

A conversation's inherited lineage is its ancestors' turns, capped by
`Substrate::INHERITED_CHAIN_TOKEN_CAP` (64,000 tokens). zend's dialogues are
forked from no priming chain — a repository's root listing and its README,
ARCHITECTURE, AGENTS and CLAUDE are the knowledge base's mandatory files
(`zend/src/files/seed.rs`) — so the lineage is what a fork inherits from the
conversation it was forked from. Each turn of it is scored like the
conversation's history from a base of its own — `lineage_base` on the
conversation group's selection, default one full-strength hit (1,000,
`LINEAGE_BASE`), with the ancestor whisker that makes the oldest ancestor go
first and whole — and competes in the slot fill's score tier (§7.2) as a
round of the dialogue's kind, counted against `window`. It holds its seat
against everything below its base and gives way to a turn that outscores it:
one the indexer keeps reading, whose score its hits have lifted (§7.1).
Seated, the lineage keeps its order, after the system prompt and before
everything else.

### 8.5 Floors

Always in the pool and the slot, whatever their score, in the order of §7.2:

- the system prompt, its pinned ranges with it (§5);
- the current exchange: its first turn, its newest tool turn and the reply as
  it grows, and its older tool turns until §7.2 sheds them;
- the dialogue's first exchange's floor;
- the dialogue's most recent exchanges (`recent`, 16), whole, newest first;
- each placed piece's first and last turn (§8.1), which come with the piece's
  first placed tool turn rather than on their own.

There are no locks. Every `file_read` runs for real and its result is a round
of the dialogue (`docs/zend_working_set.md` §4.5).

Everything else is scored round by round. When provenance scores are low the
dialogue fills the slot; when they are high the oldest unread rounds give way.

### 8.6 Journals

An exchange that has left the pool is no longer attended and cannot be scored.
What it decided is carried by the journal, whose notes are pieces provenance
proposes like any other. Notes are written as notes about the work, never in
the assistant's first person: a compressed turn written as if the assistant
had said it is read back as something it said
(`projection.yaml`, the dormant `summary:` block).

## 9. What changes where

| Piece | File |
|---|---|
| The rung from the schedule alone, no minimum factor; kept objects exported and imported across a model change | `zend/src/prompts/projection.yaml`, `candle-conversation/src/projection/{schema/mod,error,builder/mod}.rs`, `candle-conversation/src/models/{builder/mod.rs,identity/rope_key.rs}` |
| `hits:` block; `pin: true` on system-prompt items and `pin_tokens`; `reserve_tokens`; `lineage_base` on the conversation rule; each kind's share of the room as the fill's caps; `slot_tokens` and `lock_tokens` removed, the slot read from the engine's `L0` | `zend/src/prompts/projection.yaml`, `candle-conversation/src/projection/{yaml/mod,schema/mod}.rs` |
| Pinned ranges in place of the prompt span; forced in every row; one window over the slot | `candle-transformers/src/models/qwen4exp/{indexer/mod,qsa_select,wave/mod}.rs`, `candle-kernels/src/simple/qsa_topk.cu` |
| Sampled layers from percentiles | `candle-transformers/src/models/selection_strata.rs` beside `StrataTokens` |
| Index rows resident without K/V; the stride's kept queries and cuts; the shadow scan and its windows | `candle-transformers/src/models/qwen4exp/{resident_page,indexer/mod,hits,shadow}.rs`, `candle-kernels/src/simple/{qsa_topk,qsa_hits,qsa_shadow}.cu` |
| The block-to-piece table, per-piece counters and the mapped summary | `candle-transformers/src/models/{hit_layers.rs,qwen4exp/hits.rs,qwen4exp/hit_summary.rs}`, read in `candle-conversation/src/scheduler/{projection_assembler/mod,hit_density}.rs` |
| Openings chunked at `reserve_tokens` with a boundary between chunks | `candle-conversation/src/scheduler/{prefill/mod,decode/mod,held_turn,reproject_abandon}.rs` |
| Text export and import of every kept custom object and the blobs it names | `zend/src/api/kept_objects.rs` and `npcd/src/api/npc_routes.rs`, over `candle-conversation/src/persistence/kept_objects/` |
| Scores, the pool, the slot, floors, the lineage, exchanges and tool rounds as units | `candle-conversation/src/projection/{fill,dialogue_fill,rounds,project/mod}.rs`, `candle-conversation/src/scheduler/projection_assembler/mod.rs` |
| `ManagedBatchedModel` hooks for pinned ranges, hit rounds and summaries, and the trained window (no-ops for a model that does not select) | `candle-transformers/src/models/batched_inference/mod.rs` |
| The pool as the candidate set: per-card size and minimum count per kind, type shares, unthrottled admission, insertion order, index pages only | `candle-conversation/src/scheduler/{pool,pool_refresh,pooled_rounds}.rs`, `candle-conversation/src/working_set/` |
| Rounds carved by the grammar; slot order pins, floors, score; the third-per-boundary entry allowance | `candle-conversation/src/projection/{rounds,fill,dialogue_fill}.rs`, `candle-conversation/src/scheduler/projection_assembler/mod.rs` |
| Every turn placed whole, with all its index pages | `candle-conversation/src/projection/rounds.rs`, `candle-conversation/src/scheduler/projection_assembler/mod.rs` |
| A file sealed into the knowledge base as sections, in place of one `file_read` per reply (§8.2) | `zend/src/code_read/`, `zend/src/files/` |
| Shared sampled-layer index pages per card | `candle-transformers/src/models/qwen4exp/{resident_page,wave/mod}.rs`, the span's region pool |

## 10. Cost

- **Index memory.** One pooled key is 128 F32 per four tokens per layer, about
  384 bytes a token over the three sampled layers. The unloaded pool is at
  most about 680 MB at a 2M pool (about 1.77M unloaded), about 300 MB at 1M
  and about 110 MB at 512K. A per-kind minimum count past the token budget
  adds what those pieces hold. Pages are shared per card, so dialogues
  pooling the same pieces pay for them once.
- **Pool admission.** A pooled piece's index pages are read from memory when
  resident and from the redo log when cold, at the boundary it ranks in.
  The reads are the `pool:index_read` span; their count, bytes and time are
  logged per boundary.
- **No K/V for the pool.** Only a placed round moves K/V: from warm at PCIe
  speed, from cold a boundary late.
- **Shadow scan.** One launch per sampled layer on the first wave after a read
  that finds thirty-two queries kept (§6.3): up to 64 queries per layer against the unloaded keys, about
  680 MB a sequence at a 2M pool. A stride reads those keys once for all its
  queries, against once per token if it ran in the forward.
- **Ingest.** A file's sections are prefilled and nothing is decoded but each
  section's summary (`docs/section_scaffold.md`).
- **K/V.** At most the trained window.
- **Decode.** One window instead of two halves the cells a query reads at a
  full slot. The pinned ranges add their cells to every query's read.

## 11. What this does not do

- **A piece computed in another context is still read as one.** A reading
  sealed in its own conversation carries that context in its K/V; placed in a
  dialogue it can be attended and not used (`theorem_depth_tests_2026-11-10.md`).
  This design loads what the indexer asks for. It does not change what a loaded
  piece's K/V says.
- **The recurrent layers never see the slot.** Thirty of Qwen4-35B-A3B's
  forty layers carry a state that ran over the conversation's own stream
  and nothing placed beside it, pinned ranges included.

## 12. Built

Every item is built; each names the section it answers to and where it
lives. Items 18–26 are the pool-first revision (2026-11-18, built 2026-11-19) of §7.1, §7.2,
§7.5 and §8.5. A built item is not the same as
a live one: the fill of item 12 was built and tested on the CPU and did not run
on the daemon until 2026-11-18 (§8.2). An item is live when the daemon's own
prompt dumps (`/v1/conversations/<id>/prompt-tokens`) and projection points
show it.

1. **Rotation (§4).** The minimum factor is gone from the schema, the engine
   asks, the model builder, the rung selection (`RungSelect` has no floor) and
   the identity key (`rope_key` names the schedule alone).
2. **Windows over the slot (§6.2).** `StrataTokens::DEFAULT` windows are
   262,144 positions, so a slot past that is ranked in several.
3. **Pinned ranges (§5).** `pin: true` on system-prompt items and
   `pin_tokens` in the schema, projection marks, assembler ranges, the index
   cache, the selection definition (`selection_entries`) and the selection
   kernel (`qsa_topk.cu`), which the kernel tests pin against the
   definition. Pins past `MAX_PINS` ranges, or a pinned collection that is
   not the last pin, are refused at construction.
4. **Sampled layers and counting on the real selection (§6.1, §6.2, §6.4).**
   Percentiles to layers (`hit_layers.rs`), the per-sequence map and
   counters, the batched count after each sampled layer's selection
   (`qsa_hits.cu`).
5. **The counters off the blocking path (§6.4).** Counters stand in
   the conversation's block in the span. After its last sampled layer the device publishes
   them into a mapped pinned summary behind a seqlock (`hit_summary.rs`:
   begin, token, generation, end, then `queries`, `shadow_queries`, then the
   hits), and a reprojection reads the summary without waiting on the
   device, as MoE routing's summary is read (AGENTS invariant 3). Queries are
   counted on the device.
6. **Whole-turn placement (§8.1).** Every turn is placed whole with all its
   pages, whatever its inner page cuts (`scheduler/tests/whole_turns.rs`).
7. **One read per reply (§8.2).** Replaced: code-reading ingest seals a file
   into the knowledge base as sections, its text prefilled and never decoded,
   with no reading conversation (`zend/src/code_read/mod.rs`).
8. **Rounds (§8.1, §8.3).** `projection/rounds.rs` carves every placed piece
   and the dialogue into whole-turn rounds; hits are declared and counted per
   round of each exchange, and a round's momentum lifts its turn. A round is
   named by its piece and index, so its counter and momentum follow it across
   projections.
9. **Score (§7.1).** Hit momentum per working-set member and per round,
   folded at every reprojection, lifting working-set strength and turn
   scores. Density reads each round against the denominator it was counted
   under: `queries` for a loaded round, `shadow_queries` for a pooled one
   (`scheduler/hit_density.rs`).
10. **Shared index pages (§7.2).** Index pages are resident per layer
    (`qwen4exp/resident_page.rs`). A sequence's pool holds a piece's sampled
    layers only, shared per card with every slot that places the rest, and
    the pool's rows are addressed by descriptor table.
11. **The pool (§7.2).** `working_set::PoolSize` by card size (`scheduler/pool.rs`); a
    dialogue's pool is its floors, then provenance's candidates lifted by
    their rounds' hits, up to the card's token budget; each pooled
    conversation's pages are held at the sampled layers
    (`scheduler/pool_refresh.rs`). The hit map covers loaded rounds, then
    pooled ones (`PooledRound`). Item 21 removes the pool's warm asks.
12. **The slot fill (§7.2).** `projection/fill.rs`: one fill after the
    system prompt — floors that give way from the bottom, then units by score
    under the caps, each round bringing its piece's floor, every unit placed
    once. A dialogue's lineage, working set and exchanges are one fill,
    carved back into whole turns in seating order (`dialogue_fill.rs`). It
    runs on the daemon since 2026-11-18 (§8.2). On a selecting engine every
    group of the projection enters the fill, so nothing is flexed.
    `slot_tokens` and `slot_room` are gone: the slot is the engine's `L0`
    less `reserve_tokens`. Items 18–26 change its candidates, scores, caps,
    entries and seating.
13. **The lineage (§8.4)** is scored from `lineage_base`, ancestors ranked so
    a tight window gives up the oldest first and whole.
14. **Hits across views.** A view carved from a slot counts into the slot's
    counters while the slot keeps the declaration it was carved under; a
    fork that projects for itself counts into counters of its own and starts
    with no pool.
15. **The shadow scan (§6.3).** The selection writes each row's cut (cut,
    query position, candidates, tail) beside its rotated query; the count
    kernel keeps the last 64 rows' of each sampled layer in slot `pos % 64`.
    On the first wave after a boundary, `qsa_shadow.cu` scores the kept
    queries against the pooled unloaded rounds, one launch per sampled layer
    over the wave's sequences, its descriptors built at scan time because
    compaction moves pages (`qwen4exp/shadow.rs`). Windows are seated behind
    each query; a hit is in its window's top `keep` and above the cut, and is
    counted into the same counters with `shadow_queries` as its denominator.
16. **Openings (§7.4).** An opening's rows are selected and counted like
    decoded rows, and no boundary fires at an opening's end: the reply's
    first boundary is the rule's (§7.4, item 28). On a selecting engine an
    opening longer than `reserve_tokens` is prefilled in strides of that
    length: each stride stops at its boundary and waits while a reprojection
    rechooses the slot from the hits its rows ran up, holding the turn as an
    opening (`scheduler/held_turn.rs`) and handing it back to the prefill
    group on the carved view. A reprojection that does not take the turn
    (an unchanged selection, refused ground) lets the opening prefill on
    against the slot it has. Staged and captured calibration prefills are
    never cut.
17. **Kept objects, exported and imported (§13.4).** zend and npcd each
    answer `GET /v1/substrate/{zend,npcd}/objects/export` and `POST
    /v1/substrate/{zend,npcd}/objects/import` (admin, as `/v1/npcs/export`
    is; under each daemon's own substrate path, as its other substrate views
    are, so the two tenants' routes never collide on one host). The library
    is `candle-conversation/src/persistence/kept_objects/`. The export is
    text, JSON Lines: a header line `{"format": "substrate-objects",
    "version": 1, "daemon": "zend" | "npcd", "taken_at_ms": …}`, then one
    line per kept custom object, `{"object": <CustomObjectPayload>,
    "stamp": [gen, epoch, hlc, origin]}` with its key, metadata and JSON value
    as stored and its record's original stamp, in the order of those stamps,
    then one line per blob a kept live object names, `{"blob": "<sha256
    hex>", "bytes_b64": "…"}`. An object names a blob by spelling its SHA-256
    in lowercase hex as a segment of its key or anywhere in its metadata or
    its value, the one spelling every object that names a blob writes; a
    spelling no blob answers names nothing. The key counts because a
    repository's pack record, `git/pack/<repo>/<sha256>`, names its pack there
    alone: read from the value only, BlackWorld's export (2026-11-14) carried
    3,659 packs' indexes and none of their packs, and the substrate it was
    imported into could not load its repositories.
    - **What is kept.** Every live custom object except those whose meaning
      is a model-derived record, which the move-aside destroys. One list in
      the code names the left-out prefixes: `cluster/` (the cluster's own
      state, rebuilt when the app starts over), `recurrent/` (recurrent reply
      rows, model state), `working_set:` (marks on turns that no longer
      exist; the locks they rebuild go with the dialogue) and `channels/`
      (sections npcd submits to a character's conversation, submitted again
      when the character's conversation is rebuilt). Every other key is kept:
      the prefixes are declared across both daemons and the host with no
      registry to walk, so the classification is the left-out list alone
      (`kept_objects::LEFT_OUT`), and a new prefix is kept unless it is added
      there. Kept objects that name a conversation, thread, turn or journal
      by id (`mcp/conversation/`, `mcp/chat/`, `journal/turns/`, MCP threads)
      keep the reference: a reader already resolves an id with no record
      behind it as absent, as it does a tombstoned one, and none refuses on
      it.
    - **The import** writes each blob, then each object, under the importing
      member's node with fresh stamps, in the export's order, so whatever is
      ordered by stamp comes back in its original order and replicates to
      the others like any write. A key already live is left as it is and
      named in the import's answer, with counts of what was written. It
      takes several exports at once — one from each member, one after
      another in the body, each starting at its header line — and writes the
      union, the latest original stamp winning per key, so an object a
      member held that had not reached the others yet is not lost.
    - **Tombstones travel too.** The export also carries every ceased key it
      holds, as an object line with `ceased: true`, in the same stamp order.
      In the union a tombstone competes with a live object on its stamp like
      any write, so a key deleted on one member before its tombstone reached
      another stays deleted. A key whose winner is a tombstone is not written
      at all: the new substrate never held it.

**The pool-first revision (2026-11-18), built 2026-11-19:** items 18–26
below. The pool's sizes live in `working_set::PoolSize`, set on the substrate
by the scheduler from the card; the shares in `working_set.shares`
(`working_set::FillShares`); the allowance in `projection::fill::Allowance`,
the slot's held turns recorded at each scanned boundary
(`Substrate::working_set_boundary`).

18. **The pool is the fill's candidate set (§7.2 step 1).** The fill draws
    working-set rounds from every pooled piece, not only from working-set
    members. Momentum and the withheld set move onto pool membership
    (`docs/zend_working_set.md` §4.3, §4.5); whole-file membership charged
    against a budget, the two admits per reprojection, the dislodge margin
    and the `max_file_tokens` refusal go.
19. **Pool size and kinds (§7.2 step 1).** 2M / 500K / 256K tokens by card, and
    at least 6 / 4 / 4 pieces of each kind; type shares on the pooled
    pieces.
20. **Unthrottled pool admission (§7.2 step 1).** `POOL_ADMITS_PER_BOUNDARY`
    goes; every piece that ranks in is admitted at its boundary, its index
    pages read in the `pool:index_read` sub-span of the reprojection's pool
    part.
21. **No K/V for the pool (§7.2 step 3).** `refresh_pool`'s `warm_turns` ask
    goes; a placed round moves its K/V, from warm or a boundary late from
    cold.
22. **Rounds on the band (§7.1).** A working-set round's score is its own
    turn's provenance score lifted by its hit momentum; a pooled round with
    no base is credited `lineage_base · gain · h`. Piece strength never
    enters the fill (`dialogue_fill::piece_round_score` goes).
23. **Caps as shares of the room (§7.2 step 4).** Readings 12%, folders
    1%, guides 3%, journals 6%, the dialogue's window 78%; no per-piece
    cap; guides and journals are kinds of their own.
24. **A third per boundary (§7.2 step 5).** Each working-set kind admits at
    most a third of its cap per boundary, floors included, rounded up to
    whole turns; no allowance on the first boundary after a new user
    message; rounds leave only as entries need room, a piece with no tool
    turn left leaving whole.
25. **Stable seating (§7.2 step 6).** Placed pieces are seated in the pool's
    insertion order.
26. **Locks removed (§8.5).** `WorkingSet::lock`, `restore_lock`, `release`,
    `release_one`, the lock marks, the engine's lock methods, `lock_tokens`,
    the fill's lock tier, `Refusal`, the `WorkingSetLock` origin and the
    assembler's refusal of a pinned turn that is not hot go — built. Per reprojection
    and per kind, one info line logs: pooled pieces and tokens, admitted and
    dropped; each pooled piece's page count beside its rank (the pool's size
    bias, `docs/results/dependency_battery_gap_analysis_2026-11-18.md`); hit
    pieces against placed ones and the top hit pieces by name; rounds
    entering and leaving against the allowance; each cap's use; and the
    `pool:index_read` count, bytes and time.
27. **The fill in the record.** Every projection record carries `pieces` —
    each working piece the fill was offered, with the best of its turns'
    scores, the best it left out, what it placed, and its standing in the
    pool: momentum, the boundary's fresh score, hit momentum, strength and
    path — and `unpooled`, the 24 strongest conversations the scan scored that
    the pool does not hold (`projection/fill_report.rs`). Read at
    `/v1/conversations/:id/projections/:turn/:event`: why a file the question
    named was not placed is the record's answer, not a reconstruction.
28. **The scan's leaders first; the first question opens (§7.2 step 1,
    §7.4).** Each kind's minimum is filled by the boundary's scan leaders
    before strength, and a dialogue's first question takes its opening
    whether or not its set exists yet — built 2026-11-20. The opening's end
    takes no boundary, the reply no early ones, and the cadence counts from
    the last boundary with nothing fired inside a tool call.
29. **A request is read twice (§7.4).** First scored and
    discarded; then submitted again with what it ranked —
    `scheduler/first_reading.rs`, `scheduler/first_reading_choice.rs`.

## 13. Tests and changing the model

### 13.2 Tests

Every item of §12 is unit-tested beside its code. Beyond them:

- **Kernels.** The shadow scan against a CPU definition of the same windows,
  top-k and cut, byte for byte on the counters; the hit count with pooled
  blocks in the map.
- **Grammar.** A property test over random pieces and slot sizes: every
  carving reads `U (A U)* A`, never two of one role adjacent, and every placed
  piece holds its request and answer.
- **Fill.** The caps sum to the room and each is its share of it; a kind at
  its cap is skipped and its room goes to the next; floors count toward caps
  and are never skipped; floors past the room give way in the order of §7.2;
  a kind admits at most a third of its cap per boundary, none limited on the
  first boundary after a user message; a piece's rounds are seated in the
  pool's insertion order whatever their scores; a pooled round with no base
  and hits enters on its credit.
- **Density.** A loaded and an unloaded round hit by every query they could
  have been hit by score the same density, whatever the stride's prefill and
  shadow row counts.
- **Refcount.** Two sequences pooling one reading share its pages; the pages
  outlive the first release and go with the last.
- **Kept objects.** An export imported into an empty substrate exports again
  line for line, but for the header's time and the stamps the import mints
  fresh, and with no tombstone the old one carried; `cluster/` objects are
  not in it; a live key is left as it was; the union keeps a key one member
  deleted after another last wrote it deleted.
- **Gates.** `/fast-test` and `/sweep` against a local, unclustered motherd
  (AGENTS "Test locally, not clustered"), and the MCP latency gate.

### 13.4 Changing the model

A build whose model identity key differs is another model's as far as the cluster is
concerned: its substrate refuses the old one, and the app's model lock closes
it 4412 at the handshake, so it is never a candidate, never certified and
never distributed (`replicated_substrate.md` §3.6). It goes out by that
section's operator procedure, which stops every member, moves each substrate
aside and starts the members on the new build with empty substrates. The
Zen MCP is served by the members it stops, so everything that needs it is
done before step 3.

1. **Build on every member's machine.** Push to `main`, then on each machine
   that runs a member build `cargo build --release -p motherd -p web` at that
   commit through `repo_job_start` pinned to its node, so each holds the new
   `target\release\motherd.exe` before anything stops. Builds only; nothing
   is staged. Every member's build must report the same identity — the
   commit, with no local digest — or the members do not share one build
   count. Compare them before step 3. A build that carries a local digest
   names the uncommitted input behind it: an input that is not motherd's
   (keep's own `keep.yaml`, a machine config) is taken out of motherd's
   build inputs in this change; one that is goes into the commit or is
   reverted by whoever owns it. Nothing stops until all match.
2. **Export.** From every member — the objects replicate, but one not yet
   carried to the others would be lost from a single export — save `GET
   /v1/substrate/zend/objects/export` and `GET
   /v1/substrate/npcd/objects/export` (§12 item 17), and once
   `GET /v1/npcs/export` (the cast: every character's record and the
   portraits they name, the `npc-cast` JSON Lines `substrate_inspect
   export-cast` writes — a portrait is a blob only its record names, so the
   kept objects never carry one), to files outside the data folders. Read
   each back to confirm its line count.
   They hold everything the substrates keep that no model computed:
   accounts, MCP threads, workers and OAuth tokens, journal text, Discord
   links, world state, kept images.
3. **Stop every member.** `curl -X POST http://127.0.0.1:8092/stop/motherd`
   on each machine's keep.
4. **Move the substrates aside.** On each member, rename the zend and npcd
   substrate folders its `motherd.yaml` names to `substrate.pre-hit` beside
   them. Nothing is deleted: restoring them with the old build is the rollback
   (`replicated_substrate.md` §15.1).
5. **Restart the gateways.** Each gateway through its own machine's keep, so
   it forgets its floors (§3.5) and the first member to join on the new build
   sets them, with no certification against members that no longer exist.
6. **Start the new build.** On each member, POST its `motherd.exe` to keep
   (`keep/stage/motherd.exe`, AGENTS "Manual release"); keep trials it on the
   empty substrates, and the first member admitted sets the app's new model
   lock. Confirm every member reaches `state: ready`.
7. **Import, first.** As soon as the members are ready and before any
   reading is asked for, on one member, `POST
   /v1/substrate/zend/objects/import` and `POST
   /v1/substrate/npcd/objects/import` with every member's exports, then `POST /v1/npcs/import`
   with the cast's; restart motherd through keep once so the characters
   spawn. These are admin HTTP calls to the member's own port, so they need
   none of the OAuth tokens they restore — only an admin's identity, from a
   peer the member believes (its gateway's address). Each route reads a body
   of up to `IMPORT_BODY_LIMIT` (8 GiB): one member's zend export alone was
   634 MB. Read each import's answer: every
   key written, none left as it was. A key left as it was means something was
   written between the start and the import (a sign-in, a thread) and is
   reported for a decision.
8. **Ingest.** The knowledge base's sections are sealed again by ingest
   (`zend/src/session/ingesting.rs`, `zend/src/files/ingest.rs`); it writes
   nothing the export holds.
9. **Check.** On each card, a dialogue places its pins and its knowledge
   base's sections and stays on rung 1; every character is back with its owner; Claude's
   Zen connector answers without signing in again.

Journals, keep's stable binaries, machine configs and the moved-aside
substrates are untouched.
