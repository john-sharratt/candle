# Reprojection batching

How the reprojections that come due across the engine's turns are prepared as
one batch rather than one after another.

## 1. What a reprojection's prepare costs

A reprojection rebuilds a turn's slot around a fresh selection
(`scheduler/reproject_prepare.rs`). Its prepare is five steps:

| Step | Reads | Runs |
|---|---|---|
| 1–2 front: the turn's probe, from its slot | the slot | scheduler thread |
| 3 belief scan (`Conversation::score_beliefs`) | the substrate, the gallery arena | any thread |
| 4 observe: hits, working set, pool, challenger | the slot's state | scheduler thread |
| 5 projection (`project_with_mode_and_sink`) | the scored substrate, the tokenizer | any thread |
| rebuild (`reproject_rebuild`) | the slot | scheduler thread |

The scan is mostly host work — assembling each collection's gallery and each
turn group's files, then normalizing what comes back — around a few arena
launches. The projection walks the scored substrate. Neither touches the
scheduler's state.

Run one reprojection after another, every turn that came due in a decode step
paid its scan and its projection alone, on the scheduler thread. On BlackWorld
during calibration (2026-11-29) the reprojection band was ~39% of the wall
clock — ~60% of it the scan, ~35% the layout — while prefill forwards held 8%.

## 2. The batch

`drain_pending_reprojections` gathers every due turn's front, then prepares
them stage by stage (`scheduler/reproject_batch/`):

1. each front, one after another;
2. **the scans, side by side** on scoped threads — the batch's own, never the
   global pool a background scan may hold;
3. each scan fed back into its slot, one after another;
4. **the projections, side by side**;
5. each rebuild, one after another; then the one batched gap-fill forward and
   each view's completion, as before.

### 2.1 Launches

The gallery arena stays on the scheduler thread, its one scan thread. A
batch's scans reach it through a `LocalArena`, which holds each launch
(`HeldScan`) and sends it over the batch's own channel. The scheduler thread
serves them as they arrive, taking every launch waiting at once:

- **Launches that read the same segments under the same weights run as one**
  (`HeldScan::merge_key`, `HeldScan::merged`): the kernel answers one row per
  probe, so the merged answer is cut back into each sender's rows
  (`split_rows`). Votes and statistics launches answer per segment and run
  alone.
- **A keyed scan crosses as its plan first** (`scan_keyed_through`). The arena
  runs it on the index cached under the plan if one serves
  (`GalleryArena::scan_reused`), and answers `Unindexed` otherwise; only then
  are the segments built and sent with the plan, and the index is built and
  cached under it. A set of segments that has not changed is neither built nor
  fingerprinted again — the property `GalleryArena::scan_keyed` gives a scan on
  the arena's own thread. The seal scans' `RemoteArena` takes the same path.

### 2.2 The decode floor

A reprojection's scan places gallery pages, so it is not started while the
decodes are below the weight floor admission defends (`reproject_front`). Each
front passes that check before any scan of the batch has placed anything; side
by side, every scan would place its pages against that one reading. So a batch
runs in parts no wider than its threads, and the floor is read again before
each part: a part it no longer holds for keeps its turns on their views. A
batch spends at most one part past the floor, as one reprojection after
another spent at most one scan.

### 2.3 Accounting

The scan band (`REPROJ_SCAN_US`) and the layout band (`REPROJ_LAYOUT_US`) are
charged once per part — its wall clock, plus the fronts' warm-up queueing —
never the sum of scans that ran side by side. Each scan's census
(`projection::scan_census`) is taken on the thread that ran it and merged on
the scheduler's, which writes the per-minute `reprojection census scan` line.

## 3. The cool-off

A batch is only as wide as the turns due when it runs. After a batch, the next
waits **the longer of `projection.cooloff_min_ms` and `projection.cooloff_pct`
of the last batch's time** after it ended (`reproject_batch::cooloff`), so the
turns that come due meanwhile ride it together.

The share grows the wait with the work — a longer batch is one more worth
sharing. The floor is what lets a batch gather at all: turns come due a decode
step at a time, one or two a step, and a step ran ~250 ms on BlackWorld under
calibration (2026-11-29). With the share alone, 0.25 of a ~150 ms batch waited
~40 ms — shorter than a step — and the batches stayed 1.4–1.6 reprojections
wide, 6–8% of their launches merged. The floor's default, 500 ms, spans two
steps. At both 0 every step's reprojections run as they come due.

Each pending turn waits at most its own patience, and the queue runs once its
most impatient turn's is up:

- none for a `High` or `Urgent` turn — a person is waiting on it — or a
  played-back turn, whose reprojections fall where its recording's did;
- at most **`projection.cooloff_first_ms`** for a turn's first reprojection —
  its reasoning decodes on the query-blind opening projection until it lands —
  and for an opening stopped at a boundary, which makes no progress while it
  waits. A short thinking turn's reprojections are nearly all of these, so
  this is the value that decides whether a calibration's reprojections batch
  at all;
- the whole wait for any other background reprojection.

## 4. Telemetry

The window's `projection` phase row (`/v1/phases`) carries the batching:
`n` batches, `tok` reprojections they carried, `seq` the largest. The `scan`
row carries the launches: `tok` asked for by the scans, `n` run by the arena —
fewer by the merges. The `opening` row carries the submitted turns' openings
(§5): `n` batches, `tok` openings, `seq` the largest. Neither the `scan` nor
the `opening` row holds time of its own; theirs is the projection band's.

## 5. Opening projections

The other half of the projection band is the submitted turns' openings: a
`SubmitTurn` handler projects its turn's opening — the scored read of its
conversation, the projection and the composition its opening event carries —
before anything of it reaches the device (lifting and applying wait for
admission). That reads nothing of the scheduler's, and handled one request
after another every turn a drain took projected alone.

So a drain takes every request waiting at once and projects side by side the
openings of **the unbroken run of background submits it starts with**
(`opening_batch::project_openings`), then handles the requests in order, each
submit taking the opening made for it — the projection, its event, its segment
walk and a staged prefill's composition, all from the one read it was
projected against, so the handler reads the substrate no second time.

Only the head of the drain, because nothing is handled before it: no request
that writes the conversation — an ingest into it, a retirement, a restore,
which name no slot or another of its slots — can have moved what the run
projects against, and no submit a person waits on (`High`, `Urgent`) is held
behind it; the run ends at the first request that is neither. Within the run a
submit is projected ahead only where its handler projects it, on a parent with
no turn in flight (which its handler would wind down or refuse the turn over)
that no other submit of the run names. Any other projects as it is handled,
through the same `project_opening`. Submissions gather in the request channel
while a forward runs, so the drain needs no cool-off of its own.

## 6. Tunables

| Name | Default | Range | What it sets |
|---|---|---|---|
| `projection.cooloff_pct` | 0.5 | 0 – 20 | The share of the last reprojection batch's time the next waits. |
| `projection.cooloff_min_ms` | 500 | 0 – 10000 | The least a reprojection batch waits after the last, ms. |
| `projection.cooloff_first_ms` | 0 | 0 – 10000 | The most a turn's first reprojection, or an opening held at a boundary, waits for a batch, ms. |
| `ingest.read_workers` | 16 | 1 – 256 | Files, layer units or folders a reading pass reads at once, read when the pass starts — the width of the queue behind the batches. |

## 7. Tests

- `reproject_batch/tests.rs`: launches over the same segments run as one and
  each sender gets its own rows; a merged launch's failure is every sender's;
  jobs run side by side and come back in order.
- `gallery_arena/held_merge.rs`: what shares a merge key and what does not,
  keyed launches with and without segments, rows cut back by sender.
- `remote_arena.rs`: a keyed scan builds its segments only on a miss.
- `reproject_batch/cooloff.rs`, `tally.rs`, `projection/scan_census.rs`: the
  gate and its floor, the window's tally, a census merged across threads.
- `opening_batch/tests.rs`, `opening_batch/tally.rs`: which submits are
  projected ahead, and the window's opening tally.
