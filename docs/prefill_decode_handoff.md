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

- it is an ordinary turn (`SealAction::Turn`), not a group case, a compression
  pass or a raw prefill;
- it runs on a view that holds a copy of its parent's state
  (`state_forked && !holds_parent_state`), not one a reprojection re-carved;
- its first sample succeeded;
- its prompt is at least `handoff.large_tokens` tokens.

A judged turn is **checkpointed** when the decode floor does not hold now
(`decode_floor_holds_after(0)` — the line admission defends) and a uniform draw
falls under `handoff.park_chance`. Otherwise it joins decode as in §1.

The checkpoint is the reprojection's swap (`reproject_prepare.rs`) without the
rebuild:

1. The outstanding gap is caught up, and the view's per-layer block counts are
   reconciled.
2. The turn's own blocks — from `turn_start_parent_blocks` on — are
   snapshotted off the view and **copied to warm memory**
   (`snapshot_sequence_tail`, `sealed_to_cpu`). Nothing has changed yet, so a
   failure here hands the turn to decode as if it had never been judged.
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

At every promotion pass, before any new finished prefill is judged, the
checkpointed turns resume oldest first
(`prefill/handoff/resume.rs::resume_parked_turns`) while the decode floor holds
with the turn's bytes back on the card and the decode set is under
`scheduler.decode_width` — or whenever nothing decodes at all, since nothing
else would free the ground the turn waits for.

Resuming is the reprojection's complete half (`reproject_view_complete`)
without the rebuild, because the parent still holds the prefix the turn was
prefilled against:

1. The warm K/V goes back to the card (`sealed_to_gpu`). The card may refuse it
   for want of ground; then the turn waits as it was.
2. The exported store is staged back onto the parent (`stage_recurrent`).
3. The K/V is injected at the parent's tail (`inject_sealed_at_tail`). Its index
   rows never left the parent, so the K/V meets them; a gap is reported
   (`positional_coverage` against `sequence_position`).
4. A view is carved over the whole parent (`carve_view`) and the parent's state
   moves onto it (`holds_parent_state`), exactly as a re-carved view's does.
5. The turn is handed to `finish_first_sample` with its recorded first sample:
   its first token streams, and it decodes from there.

## 4. Admission while a turn waits

While any turn is checkpointed, admission begins nothing new
(`admit_ground::ground::settled`). A prompt already paid for is finished before
another is begun: new prefills would spend the ground the checkpointed turns
are waiting for, and would finish only to be checkpointed behind them.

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

## 6. Why a chance and not a rule

Whether checkpointing pays depends on the load: a card full of long background
decodes gains from it, a card serving one live conversation only delays that
conversation. A probability lets the tuner step it like any other lever
(`throughput_tuner`) and find where it starts to pay, rather than a switch that
is either never on or always on. At `0` — the default, for both resident and
streaming cards — every turn goes straight to decode.

## 7. Tunables

| Name | Default | Range | What it sets |
|---|---|---|---|
| `handoff.large_tokens` | 4096 | 32 – 1048576 | The least prompt a turn is judged at the handoff for. A short turn's tail frees too little to be worth the round trip through warm memory. |
| `handoff.park_chance` | 0 | 0 – 1 | The probability a judged turn the decode floor cannot carry is checkpointed. |

## 8. Tests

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
