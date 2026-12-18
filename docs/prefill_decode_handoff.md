# The prefill → decode handoff

How a turn whose prompt has finished prefilling becomes a decoding sequence,
and what is done when the card cannot carry it into decode.

## 1. The ordinary handoff

1. The last chunk of a prompt lands (`prefill/wave_step.rs`), the wave group
   completes (`prefill/wave_run.rs::complete_wave_group`), and the first token
   is sampled while the wave still holds its logits row
   (`prefill/first_samples.rs::sample_first_rows`, `PrefillEnd::Sampled`).
2. `promote_finished_prefills_to_decodes` (`first_samples.rs`), called after
   every decode step and every loop pass, takes the finished prefills out of
   `active_prefills` and hands each to `finish_first_sample`, which streams the
   first token and inserts the sequence into `active_decodes`.

The decode a prompt runs was priced once, when the prompt was admitted
(`decodes_after: true` → `WaveRate::decode_would_carry`). By the time a long
prompt finishes, minutes later, the card it was priced against is gone. Joining
decode regardless, its K/V and recurrent store stay on the card and its decode
rows widen every step. On a card already below the decode floor, that is the
worst case: the turn holds VRAM and gets no airtime, and the expert zone
concedes ground to make room for it.

## 2. The checkpoint

At promotion, before the first token is streamed, a finished prefill is
**judged** (`prefill/handoff/park.rs::park_at_handoff`). It is judged only if
all of these hold:

- it is background work — its band is `Low` or `Normal`. **A `High` or
  `Urgent` turn crosses into decode without delay**, in every phase and
  whatever the floor; a band the engine cannot read is taken as `High`;
- it is an ordinary turn (`SealAction::Turn`), not a group case, a compression
  pass or a raw prefill;
- it runs on a view that holds a copy of its parent's state
  (`state_forked && !holds_parent_state`), not one a reprojection re-carved;
- its first sample succeeded;
- its prompt is at least `handoff.large_tokens` tokens.

A judged turn is **checkpointed** in a prefill phase (§6) always; otherwise
when the decode floor does not hold now (`decode_floor_holds_after(0)` — the
line admission defends) and a uniform draw falls under `handoff.park_chance`.
Otherwise it joins decode as in §1.

The checkpoint is the reprojection's swap (`reproject_prepare.rs`) without the
rebuild:

1. The outstanding gap is caught up, and the view's per-layer block counts are
   reconciled.
2. The turn's own blocks — from `turn_start_parent_blocks` on — are
   snapshotted off the view and **copied to warm memory**
   (`snapshot_sequence_tail`, then per layer the hot→warm path's
   `migrate_sealed_to_cpu_batch_async`: one gather and one copy through the
   scheduler's pinned scratch). Nothing has changed yet, so a failure here
   hands the turn to decode as if it had never been judged. Migrated one chunk
   band at a time — about a thousand bands a turn across the layers — this step
   cost ~0.45 s a turn on BlackWorld (2026-11-29).
3. The view's model state moves to the parent (`move_recurrent`): the
   recurrent store as the prefill left it, and the turn's index rows. The
   parent's store is then exported (`export_recurrent`). A failed export moves
   the state back and hands the turn to decode.
4. The view is unregistered, freed and released; the parent is cut back to
   where the turn began (`truncate_sequence_to_blocks`). The turn's K/V on the
   card goes with the last reference to it.
5. The parent's recurrent store is parked (`park_recurrent`) and its export
   kept with the checkpoint. A store the model keeps stays where it is.

The checkpoint (`ParkedTurn`) holds the turn as its prefill finished it, its
first sample, the view's metadata, the warm K/V, the exported store and the
bytes the K/V takes back on the card. No record is written to the substrate:
the turn is not finished, and nothing outside the engine sees it as anything
but a turn whose first token has not yet arrived.

## 3. Resuming

At every promotion pass, before any new finished prefill is judged, the phase
is stepped (§6) and — in a decode phase or while blending, never in a prefill
phase — the checkpointed turns resume oldest first
(`prefill/handoff/resume.rs::resume_parked_turns`) while the decode floor holds
with the turn's bytes back on the card and the decode set is under
`scheduler.decode_width` — or whenever nothing decodes at all, since nothing
else would free the ground the turn waits for.

Resuming is the reprojection's complete half (`reproject_view_complete`)
without the rebuild, because the parent still holds the prefix the turn was
prefilled against:

1. The warm K/V goes back to the card through the warm lift
   (`lift_warm_to_gpu`, `docs/warm_lift.md`): one plan over every layer and one
   scatter a ring slot, rebuilding the resident records as an elevate does —
   not a band at a time, which cost 0.6–1.2 s a turn. The card may refuse it
   for want of ground; then the turn waits as it was.
2. The exported store is staged back onto the parent (`stage_recurrent`).
3. The K/V is injected at the parent's tail (`inject_sealed_at_tail`). Its index
   rows never left the parent, so the K/V meets them; a gap is reported
   (`positional_coverage` against `sequence_position`).
4. A view is carved over the whole parent (`carve_view`) and the parent's state
   moves onto it (`holds_parent_state`), exactly as a re-carved view's does.
5. The turn is handed to `finish_first_sample` with its recorded first sample:
   its first token streams, and it decodes from there.

### 3.1 The state the view takes

The carve forks nothing: the view's whole carried state arrives in step 4's
move (`move_recurrent`, parent → view). After step 2 the parent holds its GDN
state as a **staged snapshot**, not a store, and the move hands that over
like a store (`batched_inference::move_gdn`), with the QSA index, PLE history
and seeds beside it. A move that read "no store" as "never ran a wave" handed
over nothing: on BlackWorld (2026-11-29) every resumed view decoded with an
empty index — `a query at position 142930 needs 35732 blocks but the index
cache holds 0 (0 in injected pages, 0 forwarded)` — and failed the wave it rode
with every turn on it. The hybrid lineage's move dropped the snapshot outright.

Each step of a checkpoint and a resume logs the sequence's index coverage
against its K/V (`prefill handoff coverage`, debug), which is how the move was
named: the parent covered its K/V at every step, the view covered nothing
after the move.

## 4. Admission while a turn waits

Admission holds **background** prompts and sections back — at the offer, band
by band (`admit_ground::ground` `peek`, `holds_background_admission`) — in a
decode phase, and while blending whenever a checkpointed turn waits. A prompt
already paid for is finished before another background one is begun: new
prefills would spend the ground the checkpointed turns are waiting for, and
would finish only to be checkpointed behind them. **`High` and `Urgent` prompts
are never held**, in any phase.

## 5. A parent wound down or torn down

A checkpointed turn counts as a turn in flight on its parent everywhere one is
asked about: the ephemeral fork's wait (`turn_in_flight`), the idle-slot checks
(`slot_doing`, so the recurrent-park sweep never parks the parent from its
record) and the stores report.

A parent that is wound down by a new submission, or torn down
(`discard_turn_views_of`), resumes its checkpointed turn first, whatever the
floor (`resume_parked_of`): the turn becomes a decode again, and is refused,
wound down or discarded exactly as a decode is. A turn the card has no ground
for even then ends with its caller told, its exported store staged back onto
the parent.

## 6. Background phases

A blended forward runs prefill and decode side by side at a balance that is
best for neither. Background work can instead alternate
(`prefill/handoff/phase.rs`):

- **Prefill phase.** Background prompts are admitted and prefill at full
  width. Every background turn that finishes is checkpointed (§2), so the
  backlog it builds holds warm memory and its recurrent stores are parked —
  the card carries prompts, not waiting decodes. Nothing resumes. It ends when
  the backlog reaches `handoff.backlog_turns`, when no background prompt is
  queued, waiting or prefilling, or after `handoff.max_phase_ms`.
- **Decode phase.** No background prompt or section is admitted (§4); the
  backlog resumes into decode as §3 lets it. It ends once the backlog is empty
  and the background decodes have drained to `handoff.drain_decodes`, or after
  `handoff.max_phase_ms`.
- **Blend.** At `handoff.backlog_turns = 0` there are no phases: background
  prefill and decode share every forward as the airtime split decides, and
  §2's chance rule is the only checkpoint.

**Neither phase touches `High` work.** Its prompts are admitted in every
phase, its decodes ride every forward, and none of its turns is ever
checkpointed. The airtime split between the bands is unchanged
(`prefill::decode_priority`).

**An `Urgent` turn ignores the forward mode altogether.** While one is queued,
prefilling or decoding, the phase is Blend whatever the mode (`next_phase`'s
first rule): its prefill rides no prefill wave, its decode no step built for
the other half, and the background around it blends as it would with no phases
at all. The phases pick up again once it ends.

Each flip is noted as a `background phase` engine event, with the backlog, the
decodes and the time the phase held.

### 6.2 Timed periods

With `handoff.prefill_period_ms` and `handoff.decode_period_ms` both above 0,
the phases flip **on the clock** — a prefill period for the one, a decode
period for the other, round and round — whatever the backlog. A period ends
sooner only with nothing left to run in it: a prefill period once no
background prompt is queued, waiting or prefilling, a decode period once
nothing is checkpointed or decoding. Each period runs one half of background
work only:

- **A prefill period is prefill only.** Every background turn that finishes
  is checkpointed (§2), so its K/V and recurrent store leave the card for the
  prompts the period runs. The background decodes still on the card are held
  out of every step while a background prompt prefills
  (`Scheduler::holds_background_decodes`), so the steps run as prefill waves —
  the rowless wave `decode_step` drives when no row rides — and a background
  debt (`creep_owed`) is cleared rather than holding the creep back for
  decode. With no background prompt prefilling the rows ride, so a step is
  never left empty.
- **A decode period is decode only** as far as admission reaches: no new
  background prompt is admitted, and the backlog resumes into decode (§3). A
  prompt already prefilling when the period began finishes.

A checkpointed turn is work to the scheduler loop: it does not block waiting
for a request while one waits, since it resumes only from a pass and
background admission is held behind it — with every live turn checkpointed,
nothing else would wake the loop.

`High` work rides every step of both. The fixed periods apply with
`handoff.auto` at 0; at either 0 the phases follow §6.

On BlackWorld under calibration (2026-11-29, 120 s readings, each cell read
twice) a 2 s prefill period and a 15 s decode period scored best — 33.3 against
22.8–27.7 for the rest of a 2/5/15 s grid — with the shortest gap between a
stream's tokens, 138 ms against 205–425 ms.

### 6.3 Automatic periods

With `handoff.auto` at 1, the default, the engine starts, sizes and stops the
periods itself (`prefill/handoff/auto.rs`):

- **Start** once background prompts and background decodes have both been in
  hand for `handoff.engage_ms` while blending: the two halves contend for the
  same waves, a prompt's prefill riding every decode step. Under calibration
  on BlackWorld (2026-11-29) the decode floor held throughout, so a start on
  the floor failing never came — the contention, not the ground, is what the
  cycle removes.
- **Prefill** at most `handoff.auto_prefill_ms`, or one prefill cohort's sweep
  as the card measures it (`sweep_forecast`) where that is longer, and never
  past `handoff.max_phase_ms` — the longest a background decode is held for
  prompts. The period ends sooner once nothing is left to prefill, so the
  queue's drain time sizes it. **A period shorter than a sweep cannot finish
  what it starts:** the cohort it admitted crept on through the decode period
  beside every background decode until its turns were declared stalled. On
  WhiteWorld (2026-12-17) a sweep took 6.6 s against a 2 s period in an 11 s
  cycle, and 32 admitted prompts stood 47 s beside 59 decodes; BlackWorld's
  sweep of 0.69 s keeps the 2 s period.
- **A prefill period finishes what it admitted, while the card's cache
  misses** (`handoff::phase::finishes_admitted`): past its time it admits no
  more background prompts, and holds the decodes out until the prompts it
  admitted have finished prefilling, at most `handoff.max_phase_ms`. A cohort
  that straddled into the decode period crawled there a share of a slow
  decode step at a time: on WhiteWorld (2026-12-17) one admitted late in a
  7 s period stood 72 s through the 17 s decode period after it, its turns
  were declared stalled, and its wall time — the sweep — sized the next
  period longer still. A card whose cache misses nothing ends its periods on
  the clock as before.
- **Resumed at most to the width the card steps best at, while its cache
  misses** (`handoff::decode_ceiling`): checkpointed turns resume while the
  decode set is under the width the card has measured stepping the most
  decodes a second in the last minute, and half again (at least eight more,
  so a card on which wider pays keeps finding it), never past
  `scheduler.decode_width`. A card whose cache missed nothing in the last
  wave window keeps `scheduler.decode_width`. The decode model prices a miss
  by residency alone, and each turn added routes its own experts; on a card
  that cannot hold them all the cache churns them out from under one another:
  on WhiteWorld (2026-12-17) 19 decodes stepped in 300 ms at 68% hits and 40
  in 850 ms at 40%, and each decode period resumed every checkpointed turn,
  76 at once.
- **A drained decode period refills, while the card's cache misses**
  (`handoff::phase::refills`): once it has held at least a prefill period's
  length, a decode period whose background decodes have drained below half
  the best width (`handoff::phase::refill_below`), with nothing left
  checkpointed and prompts waiting, ends then rather than at its time. Its
  turns finish as it goes, and the width left steps a fraction of what the
  card can: on WhiteWorld (2026-12-18) a 14.6 s period drained 22 decodes to 4
  while 69 prompts waited — 118 decodes a second at 22, 62 at 4. Decode keeps
  half the cycle at the least. A card whose cache misses nothing keeps its
  periods on the clock.
- **Decode** long enough that the prefill period is `handoff.prefill_share`
  of the cycle: `prefill × (1 − share) ÷ share`, between the prefill period
  and `handoff.max_phase_ms`. Every background decode waits out the prefill
  period, and that wait is the cycle's fixed cost; the share bounds it. At
  2/15, calibration's ~2 s prefill periods took ~13 s of decode, the grid's
  best while calibration reprojected; once it no longer did, 0.2 (~8 s of
  decode) scored ~10% higher and is the default, and 0.3 pushed the gap
  between a stream's tokens past 160 ms (BlackWorld, 2026-11-29).

  A cycle sized from its flips' cost — the turns checkpointed times a round
  trip, over a share of the cycle — shrinks itself, because the turns a cycle
  checkpoints are the prompts that end inside it: a shorter cycle checkpoints
  fewer, reads as cheaper, and is cut shorter again. On BlackWorld
  (2026-11-29) such a rule went from a 19.7 s decode period to 2.6 s in nine
  cycles.
- **Stop** at a decode period's end that leaves nothing checkpointed and
  nothing waiting to prefill: the halves no longer contend. An ingest alone
  (prompts, no decodes) or decodes alone never start it.

Each decode period chosen is logged (`auto periods: the decode period`, debug)
with the prefill period it was sized from and the turns left checkpointed.

## 7. Why a chance and not a rule

Whether checkpointing pays depends on the load: a card full of long background
decodes gains from it, a card serving one live conversation only delays that
conversation. A probability lets the tuner step it like any other lever
(`throughput_tuner`) and find where it starts to pay, rather than a switch that
is either never on or always on. At `0` — the default, for both resident and
streaming cards — every turn goes straight to decode.

The phases are a lever on the same terms: `handoff.backlog_turns = 0`, the
default, blends, and the tuner moves it like any other.

## 8. Tunables

| Name | Default | Range | What it sets |
|---|---|---|---|
| `handoff.large_tokens` | 4096 | 32 – 1048576 | The least prompt a turn is judged at the handoff for while blending. A short turn's tail frees too little to be worth the round trip through warm memory. |
| `handoff.park_chance` | 0 | 0 – 1 | The probability a judged turn the decode floor cannot carry is checkpointed while blending. |
| `handoff.backlog_turns` | 0 | 0 – 4096 | The background turns a prefill phase checkpoints before flipping to decode; 0 blends. |
| `handoff.drain_decodes` | 4 | 0 – 1024 | The background decodes at or below which a drained decode phase flips to prefill. |
| `handoff.max_phase_ms` | 60000 | 1000 – 3600000 | The longest a phase holds before it flips. |
| `handoff.prefill_period_ms` | 0 | 0 – 600000 | A timed prefill-only period (§6.2); with `decode_period_ms` above 0 the phases flip on the clock. |
| `handoff.decode_period_ms` | 0 | 0 – 600000 | A timed decode-only period (§6.2). |
| `handoff.auto` | 1 | 0 – 1 | 1: the engine starts, sizes and stops the periods (§6.3); 0: the fixed periods or the backlog do. |
| `handoff.auto_prefill_ms` | 2000 | 100 – 600000 | The longest an automatic prefill period holds background decodes for prompts, unless the card's measured prefill sweep is longer (§6.3). |
| `handoff.prefill_share` | 0.2 | 0.01 – 0.9 | The share of an automatic cycle its prefill period takes; the decode period is the rest. |
| `handoff.engage_ms` | 2000 | 0 – 600000 | How long background prompts and decodes must contend while blending before automatic periods start. |

## 9. Tests

`prefill/handoff/tests.rs`:

- The judgment: a large turn below the floor parks under the chance; chance 0
  never parks; chance 1 always parks a judged turn; a small turn and a turn the
  floor carries never park.
- The resume rule: the floor with the turn's bytes back and room in the decode
  set; with nothing decoding, regardless.
- A checkpointed turn gives up its view, its parent is cut back to the turn's
  start and its store parked, and the parent reads as busy; resumed, a new view
  stands at the depth the turn was prefilled to, holding the state its prefill
  left, decoding, with its first token streamed.
- A parent wound down resumes its checkpointed turn into a view first.
- A `High`, an `Urgent` and an unread band are never checkpointed, even in a
  prefill phase; a `Low` turn is.
- Background admission is held in a decode phase and while blending behind a
  backlog, never in a prefill phase.
- A prefill phase resumes nothing, even with nothing decoding; a decode phase
  resumes the backlog.
- The phases alternate on backlog, work, drain and expiry; a backlog of 0
  blends.
- Timed periods flip on the clock, whatever the backlog, work or decodes, and
  sooner only with nothing left to run in them.
- An `Urgent` turn blends in every phase and mode.

`prefill/handoff/auto.rs`: calibration's 2 s prefill period chooses 13 s of
decode; the decode period follows the prefill period between it and the cap;
the halves must contend for the whole engage time, and contend only with
prompts beside decodes; cycling stops once they no longer contend; the round
trip follows the measured cost.
- Only a timed prefill period with a background prompt prefilling holds
  background decode rows out.

`batched_inference/carried_move.rs`: a store moves; a staged snapshot moves
when the source holds no store; nothing moves from a sequence with neither.
