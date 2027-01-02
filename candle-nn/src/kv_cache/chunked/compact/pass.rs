//! Runs one compaction pass over every KV pool, from census to publish.
//!
//! A pass plans, claims and copies its moves within a time budget, has the card
//! rewrite the band addresses the resident records hold, and once both have landed
//! writes each piece's new place into its entry. Every holder of a gid follows at
//! that store. What keeps an address of its own, a live slot's decode buffer, is
//! marked in the same window. Until the records are rewritten nothing is published,
//! and a pass that stops leaves every piece where it stood.

use super::clock::PassClock;
use super::moves::SlotMoves;
use super::whole::moves_whole;
use super::*;

/// A quiesce at least this long logs whose work it waited on.
const SLOW_QUIESCE_MS: u128 = 50;

/// Pack every GPU KV pool toward the lowest addresses, within `budget`.
///
/// **Takes every backing, because one plan must reach every block table.** Arenas
/// pool globally across same-config layers, so the pool being packed is shared, but
/// each backing owns its *own* `sequences`, one per layer, and with them the decode
/// buffers whose headers hold the addresses a move changes.
///
/// # A move is one store
///
/// A gid names a piece, and the piece's entry says where it stands
/// (`docs/kv_fixed_names.md`), so a pass writes that entry and has moved the piece for
/// the block tables, the substrate, every cache and every clone on any thread. There
/// is no list of holders to keep complete and none to miss.
///
/// The `KvHead` record beside a chunk holds its bands' **addresses**, and one record
/// is shared by all of the chunk's holders. They name one piece, so one address is
/// right for all of them, and the card writes it in place (`follow`). A record is a
/// piece too: what holds *its* address, a slice header's `kvheads_ptr`, is marked
/// ([`super::super::types::SequenceState::mark_moved`]), and so is a live writer
/// window, whose heads stand inline in the slot's buffer.
///
/// **What a gid no longer does is hold a slot still.** Whoever computed an address from
/// one and uses it across a pass must keep the piece from moving: a forward by the
/// arena window, a migrate by registering what it holds (`HeldChunks`) or by holding
/// the locations, a gap quantize by standing outstanding, which refuses the pass.
///
/// `kv_integrity::report_boundary` is wired at both boundaries below under
/// `tensor-assert`. The engine probe's story gate is the oracle for this code, and one
/// clean run means nothing: require several in a row.
///
/// `gap` is the backings' gap quantize, when they have one. Its outstanding gap was
/// launched with addresses its lease and its jobs' bands had then, so the pass refuses
/// while one stands ([`CompactionRefused::GapOutstanding`]); the caller catches the gap
/// up first. Between gaps the cycle holds no slot at all.
pub fn compact_backings(
    backings: &[ChunkedKvBacking],
    gap: Option<&GapCycle>,
    budget: Duration,
) -> std::result::Result<CompactionReport, CompactionRefused> {
    note(0, 1);
    if gap.is_some_and(GapCycle::is_outstanding) {
        note(9, 1);
        tracing::error!(
            target: "candle_nn::kv_cache::compact",
            "compaction refused: a gap quantize is outstanding, and its launches hold the \
             addresses of the slots they read and write — catch it up before compacting",
        );
        return Err(CompactionRefused::GapOutstanding);
    }
    let Some(first) = backings.first() else {
        note(4, 1);
        return Err(CompactionRefused::NoDevice);
    };
    // The pass takes its own clock, after it has drained the device — see the note
    // on the budget in `compact_with`.
    let outcome = first.compact_with(backings, budget);
    match &outcome {
        Ok(r) => {
            note(1, 1);
            note(5, r.moves as u64);
            note(6, r.arenas_released as u64);
            note(7, r.regions_reclaimed() as u64);
            if r.clipped {
                note(8, 1);
            }
        }
        Err(CompactionRefused::WaveInFlight) => note(2, 1),
        Err(CompactionRefused::MigrateInFlight) => note(10, 1),
        Err(CompactionRefused::AlreadyPacked) => note(3, 1),
        Err(CompactionRefused::NoDevice) => note(4, 1),
        Err(
            CompactionRefused::ClaimsLost
            | CompactionRefused::CopyFailed
            | CompactionRefused::BarrierFailed
            | CompactionRefused::Fault(_),
        ) => note(9, 1),
        // Refused and counted before the pass, above.
        Err(CompactionRefused::GapOutstanding) => {}
    }
    outcome
}

/// What a pass that failed to copy says before it is abandoned: nothing is published,
/// so every piece still stands where it did.
fn copy_failed(e: candle::Error) -> CompactionRefused {
    tracing::error!(
        target: "candle_nn::kv_cache::compact",
        "compaction copy launch failed, abandoning the pass: {e}",
    );
    CompactionRefused::CopyFailed
}

impl ChunkedKvBacking {
    /// The body of [`compact_backings`], on the backing that owns the shared pool.
    pub(super) fn compact_with(
        &self,
        backings: &[ChunkedKvBacking],
        budget: Duration,
    ) -> std::result::Result<CompactionReport, CompactionRefused> {
        let candle::Device::Cuda(cuda) = self.device() else {
            return Err(CompactionRefused::NoDevice);
        };

        // **Nothing off-thread may be writing or reading a slot by an address it took.**
        // The arena window below excludes forwards, which run on this thread; it says
        // nothing about the persistence thread. A migrate holds locations while it
        // writes, and registers what it reads for the rest of its group, which the pass
        // steps around (`retain_unheld` below). See `migrate_flight`.
        let _locations = super::super::migrate_flight::try_freeze_chunk_locations()
            .ok_or(CompactionRefused::MigrateInFlight)?;

        // One window for the whole pass — see the module note on 199,888 refusals.
        // It holds the stream's lease for the pass with it.
        let _window =
            super::super::bump_arena::enter_arena_window(cuda.cuda_stream(), "a KV compaction")
                .map_err(|_| CompactionRefused::WaveInFlight)?;

        // **Quiesce the whole device before reading anything.** The two exclusions above
        // are host-side: neither waits for device work already launched to retire, and a
        // migrate's runs on a copy stream of its own, where stream order says nothing.
        // One device-wide barrier at between-forwards cadence removes the whole overlap,
        // side streams this module does not know of included. It comes after both
        // exclusions, or it would fence work the unexcluded window then replaced.
        //
        // Refused rather than continued if it fails: nothing has been planned.
        let quiesce = Instant::now();
        // The wait split by whose work it was: this thread's stream first, then
        // everything else the device still had in flight — what a slow quiesce
        // asks first.
        let own_stream = cuda.cuda_stream().synchronize().is_ok();
        let own_ms = quiesce.elapsed().as_secs_f64() * 1e3;
        let device_sync = self.device().synchronize();
        if own_stream && quiesce.elapsed().as_millis() >= SLOW_QUIESCE_MS {
            tracing::info!(
                target: "candle_nn::kv_cache::compact",
                own_stream_ms = own_ms,
                rest_ms = quiesce.elapsed().as_secs_f64() * 1e3 - own_ms,
                "compaction quiesce split"
            );
        }
        if let Err(e) = device_sync {
            tracing::error!(
                target: "candle_nn::kv_cache::compact",
                "compaction could not quiesce the device before planning, \
                 abandoning the pass: {e}",
            );
            return Err(CompactionRefused::BarrierFailed);
        }
        let quiesced = quiesce.elapsed();

        // **The budget starts after the wait, which is why this is taken here and
        // not by the caller.** Every deadline below is the pass's own work, and the
        // quiesce waits for whatever the pass arrived behind. Timed from before the
        // drain, a 50 ms wait against an 80 ms budget would put the planning deadline in
        // the past before the first pool was censused, and the harder the device was
        // working the more completely compaction would stop.
        let frontier_before = self.frontier_regions().ok_or(CompactionRefused::NoDevice)?;
        // Mostly full arenas first, by their base address (`whole`): what is left for
        // the slot moves below is the sparse ones.
        let whole = Instant::now();
        let arenas_moved = self
            .move_whole_arenas(backings, moves_whole)
            .map_err(|e| CompactionRefused::Fault(e.to_string()))?;
        if arenas_moved > 0 {
            advance_epoch();
        }
        let whole = whole.elapsed();

        let started = Instant::now();
        // From the census to the publish: a slot freed on another thread inside this
        // window is what the report's gaps are made of.
        #[cfg(feature = "tensor-assert")]
        let window = super::super::release_watch::PassWindow::open();

        // ── Plan every pool, and claim + copy within the budget ──────────────
        let mut report = CompactionReport {
            frontier_before,
            arenas_moved,
            timings: CompactionTimings {
                quiesce: quiesced,
                whole,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut pending: Vec<ChunkMove> = Vec::new();
        let mut pool_of: Vec<ArenaKey> = Vec::new();
        // **The census is the expensive half, so the clock is consulted between
        // pools.** `compaction_census` walks every arena's occupancy bitmap, and it runs
        // once per rung of the ladder. Planning the whole ladder unconditionally spent
        // the entire budget before a single chunk was claimed.
        //
        // A quarter of the budget for planning, and three quarters for the claims from
        // when the plan is done (`PassClock`). A pool left unplanned is where the next
        // pass starts from, and the order below puts the pool holding the frontier first.
        let clock = PassClock::start(started, budget);
        // **Highest arena first, because address is the quantity under attack.** Walked
        // in ladder order, a budgeted pass spends its census and its claims on whichever
        // rungs come first, and the pool that owns the topmost arena, the only one whose
        // position costs the weight side anything, can be last and never reached.
        //
        // The order comes from `pool_top_rank`, which answers without the census, so
        // deciding where to spend the budget does not spend it.
        //
        // **The `KvHead` record pool is ranked beside the band pools.** Its arenas are
        // regions like any other, so a sparse one high in the span holds the frontier up
        // exactly as a sparse band arena does.
        let record_key = if self.records_are_resident() {
            self.record_layout().ok().map(|l| l.key)
        } else {
            None
        };
        let mut by_rank: Vec<(usize, ArenaKey)> = SizeClass::all()
            .map(|class| ArenaKey::new(class, ArenaLocation::Gpu))
            .chain(record_key)
            .filter_map(|key| self.pool_top_rank(key).map(|(rank, _)| (rank, key)))
            .collect();
        by_rank.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        report.pools_ranked = by_rank.len();
        let mut census_by_pool: Vec<(ArenaKey, Vec<ArenaSlots>)> = Vec::new();
        // Every KV arena's region, censused or not: what the low arenas are
        // provisioned against (`provision_low_arenas`).
        let mut held: HashSet<usize> = HashSet::new();
        for (_, key) in by_rank {
            if clock.planning_is_over(Instant::now()) && !census_by_pool.is_empty() {
                report.clipped = true;
                break;
            }
            // A pass bounded per pool reads the arenas its walk can take from or fill
            // and no other (`census_subset`): the census of a 3,000-arena pool was
            // most of a pass.
            let Ok(load) = self.compaction_load(key) else {
                continue;
            };
            held.extend(load.iter().map(|a| a.rank));
            let only: Option<AHashSet<usize>> =
                census_subset(&load, planned_moves_cap(key, budget))
                    .map(|arenas| arenas.into_iter().collect());
            let Ok(census) = self.compaction_census(key, only.as_ref()) else {
                continue;
            };
            census_by_pool.push((key, census));
        }
        report.timings.census = started.elapsed();
        // Every arena the pass creates ahead of demand goes through `fresh`, which keeps
        // the empty sweep off it while the pass needs it and releases the ones nothing
        // landed in itself — see [`FreshArenas`].
        let mut fresh = FreshArenas::new(&*self.inner);
        let provision_started = Instant::now();
        self.provision_low_arenas(&mut census_by_pool, &held, &mut fresh);
        report.timings.provision = provision_started.elapsed();
        let walk_started = Instant::now();
        // **One list over every pool, highest source region first** — see
        // [`by_source_rank`]. The budget clips this list, so its order decides which
        // regions a clipped pass empties.
        let rank_of: HashMap<usize, usize> = census_by_pool
            .iter()
            .flat_map(|(_, census)| census.iter().map(|a| (a.arena_idx, a.rank)))
            .collect();
        let plans: Vec<CompactPlan> = census_by_pool
            .iter()
            .filter_map(|(key, census)| plan_pool(census, *key, planned_moves_cap(*key, budget)))
            .collect();
        // A pool cut short has work left, which the next pass resumes — reported apart
        // from the budget's clip; see `CompactionReport::plan_capped`.
        report.plan_capped = plans.iter().any(|p| p.clipped);
        let mut ranked = by_source_rank(&plans, |idx| rank_of.get(&idx).copied().unwrap_or(0));
        if ranked.is_empty() {
            // Nothing left to pack slot by slot, and the arenas moved whole are the
            // pass: done, and fenced.
            if arenas_moved > 0 {
                report.fresh_arenas = fresh.created();
                report.arenas_released = fresh.finish();
                report.frontier_after = self.frontier_regions().unwrap_or(frontier_before);
                return Ok(report);
            }
            return Err(CompactionRefused::AlreadyPacked);
        }
        // **Step around what a migrate group holds** — see `HeldChunks`. It reads those
        // slots by addresses it has taken. The group packs once it has installed and let
        // go.
        report.held = retain_unheld(&mut ranked, |(m, _)| {
            (m.from.0 * GID_STRIDE + m.from.1 as usize) as i64
        });
        if ranked.is_empty() {
            return Err(CompactionRefused::MigrateInFlight);
        }
        for (m, key) in ranked {
            pending.push(m);
            pool_of.push(key);
        }
        report.planned_moves = pending.len();
        report.pools_censused = census_by_pool.len();
        report.first_source_rank = pending
            .first()
            .and_then(|m| rank_of.get(&m.from.0).copied());
        report.timings.walk = walk_started.elapsed();
        report.timings.plan = started.elapsed();
        let mut phase = Instant::now();
        let claims_until = clock.claims_until(phase);

        // **Claim on the host, copy in one launch.** The claims' share of the budget
        // bounds the claim walk, and the copies it produced then go to the device as a single batched record
        // set. Checking the clock per batch keeps the branch off the inner path.
        //
        // Every slot this pass plans to read, so a claim cannot hand one of them back
        // as a destination — see the note in `SlotMoves::claim`. Built from the whole
        // plan, because the collision is across batches.
        let mut planned_sources: AHashSet<(usize, u32)> = AHashSet::with_capacity(pending.len());
        planned_sources.extend(pending.iter().map(|m| (m.from.0, m.from.1)));
        let mut moves = SlotMoves::with_capacity(pending.len());
        let mut planned = 0usize;
        for batch in pending.chunks(MOVES_PER_BATCH) {
            // **The first batch is unconditional.** A pass that plans and then claims
            // nothing is worse than no pass at all: it pays the census, the window and
            // the refusal, and leaves the pool exactly as it found it.
            if planned > 0 && Instant::now() >= claims_until {
                report.clipped = true;
                break;
            }
            let keys = &pool_of[planned..planned + batch.len()];
            planned += batch.len();
            // **Passed up, not absorbed.** A lost claim never arrives here: `claim`
            // skips one. The only things that come out of it as `Err` are an arena table
            // that would not resolve and a plan naming ground no arena owns — faults
            // that recur on the next pass and whose implied addresses land in another
            // tenant's region.
            moves
                .claim(self, batch, keys, &planned_sources)
                .map_err(|e| CompactionRefused::Fault(e.to_string()))?;
        }
        if moves.is_empty() {
            return Err(CompactionRefused::ClaimsLost);
        }
        // Every provisioned arena the plan put nothing in goes back.
        fresh
            .release_unused()
            .map_err(|e| CompactionRefused::Fault(e.to_string()))?;
        // From here until the pass ends, the slots it is about to move are declared
        // immutable and any instrumented write into them names its writer. See
        // [`ReadonlySources`] for why it is the sources and not the whole band.
        #[cfg(feature = "tensor-assert")]
        let _sources = ReadonlySources::declare(self.device(), &moves.copies);

        // **Every reference every live slot holds, and one content hash per slot**,
        // compared with the closing boundary's: a pass must leave every slot's bytes
        // exactly as they are. Behind `tensor-assert` because it reads megabytes back a
        // pass, and an instrument that fences suppresses the race it hunts.
        #[cfg(feature = "tensor-assert")]
        let entering =
            super::super::kv_integrity::report_boundary(backings, "entering a compaction", 0, None);

        report.timings.claim = phase.elapsed();
        phase = Instant::now();
        // One launch for every relocated slot, whatever the pool or the rung.
        self.copy_records(&moves.copies).map_err(copy_failed)?;
        // **Did the copy reproduce the bytes?** Read back over both ends of every copy,
        // before anything names the destinations.
        #[cfg(feature = "tensor-assert")]
        {
            self.device().synchronize().map_err(copy_failed)?;
            self.verify_copied_bytes(&moves.copies)
                .map_err(|e| CompactionRefused::Fault(e.to_string()))?;
        }
        // Behind the copies on the same stream, so a record that moved is rewritten at
        // both of its ends.
        self.follow_in_records(moves.band_addresses(), SLOT_EXTENT)
            .map_err(copy_failed)?;
        report.moves = moves.len();
        report.records_moved = moves.records();
        report.source_collisions = moves.copies.source_collisions;
        report.timings.copy = phase.elapsed();
        phase = Instant::now();

        // **Fatal from here**, as it is for a whole arena: the records name the new
        // slots, so the host must too, and copies not known to have landed cannot be
        // read through either. Device-wide, not this stream's: the emptied regions go
        // back below, and any stream may have been their reader.
        if let Err(e) = self.device().synchronize() {
            panic!(
                "compaction moved {} slots and could not fence the copies: {e}. The \
                 resident records already name their new ground.",
                report.moves
            );
        }
        report.timings.barrier = phase.elapsed();
        phase = Instant::now();

        // ── Every holder names the new slots from here ───────────────────────
        let moved = moves.publish(self);
        advance_epoch();
        report.timings.publish = phase.elapsed();
        phase = Instant::now();

        // ── What holds an address of its own is marked ───────────────────────
        // Fatal on a poisoned lock: an unmarked buffer names ground this pass is about to
        // hand back, and the next forward would read it.
        for b in backings {
            match b.mark_moved(&moved) {
                Ok(slots) => report.decode_slots_marked += slots,
                Err(e) => panic!(
                    "compaction moved {} slots and could not mark the decode buffers that \
                     name them: {e}",
                    report.moves
                ),
            }
        }
        report.timings.mark = phase.elapsed();
        phase = Instant::now();
        #[cfg(feature = "tensor-assert")]
        {
            let foreign = window.foreign();
            if foreign != 0 {
                tracing::warn!(
                    target: "candle_nn::kv_cache::compact",
                    foreign,
                    source_collisions = report.source_collisions,
                    "chunk slots were freed on other threads inside this pass",
                );
            }
        }

        // **Every reference the pass leaves behind, and every slot's content against
        // what it held on the way in.** An orphan count that rose means some party names
        // a slot the tables call free; a content hash that moved means it has already
        // been cashed in.
        #[cfg(feature = "tensor-assert")]
        super::super::kv_integrity::report_boundary(
            backings,
            "after a compaction",
            report.moves,
            Some(&entering),
        );

        // The arenas this pass provisioned go first, and are counted.
        report.fresh_arenas = fresh.created();
        let fresh_released = fresh.finish();
        report.arenas_released = fresh_released + self.release_empty_arenas().unwrap_or(0);
        report.frontier_after = self.frontier_regions().unwrap_or(frontier_before);
        report.top_arena = SizeClass::all()
            .map(|class| ArenaKey::new(class, ArenaLocation::Gpu))
            .chain(record_key)
            .filter_map(|key| {
                self.pool_top_rank(key)
                    .map(|(rank, live)| TopArena { key, rank, live })
            })
            .max_by_key(|t| t.rank);
        report.timings.release = phase.elapsed();
        Ok(report)
    }
}
