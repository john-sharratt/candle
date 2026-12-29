//! A freed sequence's decode slot buffer, handed to the sequence that takes
//! its place (`docs/placed_section_layout.md`, layout as host table work).
//!
//! A reprojection frees the view a turn decodes on and carves a new one from
//! the rebuilt parent, which keeps every piece the new projection shares with
//! the last. Carved empty, the new view serialised every attention layer's
//! whole table at its first sync — at 224K positions on BlackWorld
//! (2026-12-22) eleven rebuilds of 3.4 ms each, once every 2.4 forwards. So
//! the freed view's buffer goes with the turn: [`SequenceState::into_decode_table`]
//! takes it off the freed view with the chunk list it serialises, and
//! [`SequenceState::borrow_windows`] gives it to the new view as the view
//! borrows its parent — marked stale from the first chunk the two lists do
//! not serialise alike, and with the freed view's windows taken wherever they
//! are the parent's own rather than cloned again. The next sync extends it
//! from there as it does after a splice.
//!
//! A reprojection mostly changes one range of the knowledge base — a file in,
//! a file out — and its holes keep every later piece at its positions, but a
//! range of a different chunk count moves every later chunk along the list.
//! So past the first change the two lists are walked by position, and each
//! run of the new list that the old one holds unchanged at the same positions
//! ([`KeptRun`]) is handed to the buffer with it: the extend moves those
//! entries' headers from where they stood rather than serialising them again.
//!
//! An entry's bytes depend only on its own chunk, the positions the chunks
//! before it take, and whether it is the writer. Two lists that agree, chunk
//! for chunk, in everything a serialisation reads up to some index give the
//! same bytes for every entry below it but the writer's, and the extend
//! rewrites from the old writer at the latest. Agreement is decided on the
//! chunks themselves, never on what a caller says it kept. And an entry holds an
//! address, which a compaction can change under a chunk that stays what it was, so
//! a table that stood parked through one has its headers checked.

use super::*;
#[cfg(feature = "cuda")]
use crate::kv_cache::chunked::compact::compaction_epoch;
use crate::kv_cache::chunked::meta_pool::same_record;

/// No compaction runs without a device.
#[cfg(not(feature = "cuda"))]
fn compaction_epoch() -> u64 {
    0
}

/// A sequence's decode slot buffer taken off it with the chunk list it was
/// serialised from, for another sequence of the same layer to take up.
///
/// Holds the freed sequence's chunks, so their bands and records stay alive
/// until it is adopted or dropped — what the buffer's own pins hold already —
/// save those [`Self::release_unheld`] let go of while it waits.
pub struct DecodeTable {
    gpu_chunks: GpuChunks,
    chunks: Vec<ChunkWindow>,
    base_pos: u32,
    /// The first entry a commit made outside the decode kernel left behind
    /// the host list, not yet re-serialised: the freed sequence's pending
    /// writer mark ([`SequenceState::mark_decode_writer_stale`]) or the fill
    /// a commit noted before marking it.
    pending_from: Option<usize>,
    /// The compaction epoch it was parked at: a pass marks the live slots, and does not
    /// know of this buffer ([`Self::mark_moved_since`]).
    epoch: u64,
}

impl DecodeTable {
    /// Mark every entry whose header may name an address its chunk has left, when a
    /// compaction moved something since the table was parked.
    ///
    /// The chunks say nothing of it: a piece that moved is the same piece, so an entry
    /// that names where it stood still serialises like the adopting list's by every
    /// handle they share ([`serialise_alike`]).
    fn mark_moved_since(&mut self) {
        if self.epoch == compaction_epoch() {
            return;
        }
        for (i, chunk) in self
            .chunks
            .iter()
            .enumerate()
            .take(self.gpu_chunks.n_chunks())
        {
            if !self.gpu_chunks.names_ground_of(i, chunk) {
                self.gpu_chunks.mark_entry_stale(i, chunk);
            }
        }
    }

    /// Let go of every window only this table holds, and the pin on it,
    /// handing them back to drop: each entry keeps its span, so the list
    /// still walks by position, but names nothing, so it never serialises
    /// like any chunk of the sequence that takes the table up and is
    /// re-serialised by its first sync.
    ///
    /// **A reprojection parks the freed view's tables across its rebuild and
    /// the glue wave after it.** Holding the view's whole list held the
    /// ground of every chunk the rebuild let go of — the view's writer, the
    /// glue gaps the rebuild replaced — where no compaction could reach it.
    ///
    /// **Held only here is decided by the window's own allocation.** A
    /// window can serialise like a window of the adopting list only if that
    /// list holds the same allocation ([`serialise_alike`] compares by
    /// pointer), so one whose allocation nothing but this table holds — the
    /// window and, at its index, its pin — can never be taken up and goes.
    /// The count errs only one way: a holder anywhere else, a moment's clone
    /// included, keeps the window. Called once the rebuild stands, so what
    /// the rebuild let go of is held by nothing else.
    ///
    /// **Only a window with no resident record is counted.** One with a
    /// record is sealed history — a placed piece, a turn — which the
    /// substrate holds while it stands; reading its count would follow a
    /// pointer to its allocation, a cache miss for each of a deep slot's
    /// thousands of placed chunks, to keep it all the same. Passing it over
    /// keeps a window, which is the side the rule may err on. What is
    /// counted — the writers, the glue gaps, the turn's own chunks — is a
    /// handful a layer.
    pub fn release_unheld(&mut self) -> DetachedChunks {
        let mut released = Vec::new();
        let mut pins = Vec::new();
        for (i, window) in self.chunks.iter_mut().enumerate() {
            if window.is_released() || window.meta.is_some() {
                continue;
            }
            let ours = 1 + usize::from(self.gpu_chunks.pins_alloc(i, &window.gids));
            if Arc::strong_count(&window.gids.0) > ours {
                continue;
            }
            let span_only = window.released();
            released.push(std::mem::replace(window, span_only));
            pins.extend(self.gpu_chunks.repin(i, window));
        }
        DetachedChunks {
            chunks: released,
            pins: pins.into_iter().collect(),
        }
    }
}

/// Whether `a` and `b` serialise to the same entry at the same index, given
/// the same positions before them and neither the writer: the same bands
/// and record, the same window, the same palettes, scales and formats.
pub(super) fn serialise_alike(a: &ChunkWindow, b: &ChunkWindow) -> bool {
    entries_match::<false>(a, b)
}

/// Whether `a` and `b` agree in every field a serialisation reads: the band
/// and record allocations and the window always, and the palettes, scales
/// and formats by pointer — or, unless `BY_POINTER`, by value too.
fn entries_match<const BY_POINTER: bool>(a: &ChunkWindow, b: &ChunkWindow) -> bool {
    fn same<T: PartialEq, const BY_POINTER: bool>(x: &Arc<T>, y: &Arc<T>) -> bool {
        Arc::ptr_eq(x, y) || (!BY_POINTER && **x == **y)
    }
    a.gids.is_same_alloc(&b.gids)
        && a.usage == b.usage
        && a.lead == b.lead
        && a.offset == b.offset
        && same_record(&a.meta, &b.meta)
        && same::<_, BY_POINTER>(&a.k_pal, &b.k_pal)
        && same::<_, BY_POINTER>(&a.v_pal, &b.v_pal)
        && same::<_, BY_POINTER>(&a.k_scale, &b.k_scale)
        && same::<_, BY_POINTER>(&a.v_scale, &b.v_scale)
        && same::<_, BY_POINTER>(&a.k_fmt, &b.k_fmt)
        && same::<_, BY_POINTER>(&a.v_fmt, &b.v_fmt)
}

/// A run of entries a freed sequence's buffer serialised that the sequence
/// adopting it holds unchanged — the same chunks at the same positions — at
/// other indices: entries `old..old + len` of the buffer are entries
/// `new..new + len` of the adopting list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeptRun {
    pub(crate) new: usize,
    pub(crate) old: usize,
    pub(crate) len: usize,
}

/// The runs of `old[from..old_limit]` that `new[from..]` holds unchanged at
/// the same positions, found by walking both lists by position from `from`,
/// where they agree.
///
/// A relayout that replaces a range keeps every later piece at its
/// positions — its holes absorb the difference — but not at its index: a
/// range of more chunks or fewer moves every chunk after it along the list.
/// Walked by position, the first unchanged chunk after the range turns up at
/// the same position in both lists, and from there a run of chunks that
/// serialise alike stands at the same RoPE bases, its entries' bytes the
/// buffer's own. Entries of `old` in `stale` (sorted) — changed in place and
/// not yet re-serialised — are never part of a run.
pub(super) fn kept_runs(
    old: &[ChunkWindow],
    old_limit: usize,
    new: &[&ChunkWindow],
    from: usize,
    stale: &[usize],
) -> Vec<KeptRun> {
    let old_limit = old_limit.min(old.len());
    let (mut i, mut j) = (from, from);
    let (mut pos_old, mut pos_new) = (0u64, 0u64);
    let mut runs: Vec<KeptRun> = Vec::new();
    while i < old_limit && j < new.len() {
        if pos_old == pos_new {
            if stale.binary_search(&i).is_err() && serialise_alike(&old[i], new[j]) {
                match runs.last_mut() {
                    Some(run) if run.old + run.len == i && run.new + run.len == j => run.len += 1,
                    _ => runs.push(KeptRun {
                        new: j,
                        old: i,
                        len: 1,
                    }),
                }
            }
            pos_old += u64::from(old[i].span());
            pos_new += u64::from(new[j].span());
            i += 1;
            j += 1;
        } else if pos_old < pos_new {
            pos_old += u64::from(old[i].span());
            i += 1;
        } else {
            pos_new += u64::from(new[j].span());
            j += 1;
        }
    }
    runs
}

/// Where each entry of the new list, in order, stood in the old one: moved by
/// what the last of `runs` at or before it moved, and at its own index before
/// the first.
///
/// A section entering or leaving the knowledge base's range moves every later
/// chunk along the list by its own chunks, so looked for at its own index none
/// of them is found, and the whole list behind the change is cloned.
fn stood_at(runs: &[KeptRun]) -> impl Iterator<Item = usize> + '_ {
    let mut next = 0usize;
    (0usize..).map(move |k| {
        while runs.get(next).is_some_and(|r| r.new <= k) {
            next += 1;
        }
        match next.checked_sub(1).map(|i| runs[i]) {
            Some(r) => r.old + (k - r.new),
            None => k,
        }
    })
}

/// The first index at which `old` and `new` do not serialise alike, or the
/// shorter length when one is a prefix of the other; zero when the slots'
/// base positions differ, since every entry's position does.
pub(super) fn first_unlike(
    old: &[ChunkWindow],
    old_base: u32,
    new: &[&ChunkWindow],
    new_base: u32,
) -> usize {
    if old_base != new_base {
        return 0;
    }
    old.iter()
        .zip(new)
        .position(|(a, b)| !serialise_alike(a, b))
        .unwrap_or(old.len().min(new.len()))
}

/// Whether `a` is `b` as a holder sees it — the same band and record
/// allocations, palettes, scales, formats and signature parts, by pointer,
/// and the same window — so a list may hold `a` where it would hold a clone
/// of `b`.
pub(super) fn same_window(a: &ChunkWindow, b: &ChunkWindow) -> bool {
    fn opt_same<T>(x: &Option<Arc<T>>, y: &Option<Arc<T>>) -> bool {
        match (x, y) {
            (Some(x), Some(y)) => Arc::ptr_eq(x, y),
            (None, None) => true,
            _ => false,
        }
    }
    entries_match::<true>(a, b) && opt_same(&a.sig_parts, &b.sig_parts)
}

impl SequenceState {
    /// Free this sequence, keeping its decode slot buffer with the chunk list
    /// it serialises: `(table, chunks)`, the table `None` and the chunks
    /// handed back to drop when the sequence holds no buffer.
    pub(crate) fn into_decode_table(mut self) -> (Option<DecodeTable>, DetachedChunks) {
        if !self.has_decode_gpu_chunks() {
            let (chunks, pins) = self.take_chunks();
            return (None, DetachedChunks { chunks, pins });
        }
        let pending_from = match (self.decode_stale_from, self.fill_from) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let table = DecodeTable {
            gpu_chunks: self.gpu_chunks,
            chunks: self.chunks,
            base_pos: self.base_pos,
            pending_from,
            epoch: compaction_epoch(),
        };
        (Some(table), DetachedChunks::none())
    }

    /// Take `borrowed` — a parent's windows, by reference — as this view's
    /// chunk list, every one of it immutable (its writer boundary past the
    /// last), and `table`, the freed view this one replaces, as its decode
    /// slot buffer. Hands back what of the table's chunks the list did not
    /// take, to drop.
    ///
    /// **The freed view's windows are taken where they are the parent's
    /// own** ([`same_window`]), each looked for at the index it stood at
    /// ([`stood_at`]), and only the rest cloned:
    /// a reprojection's new view borrows the parent the old one borrowed,
    /// spliced past a range, so cloned whole the list cost every window's
    /// eight reference counts going up while the freed view's went down — at
    /// 300K positions on BlackWorld (2026-12-22) 5.8 ms a relayout, ~500 a
    /// minute.
    ///
    /// The buffer is marked stale from the first chunk the two lists do not
    /// serialise alike, or from the table's pending commit if that is lower,
    /// and keeps the runs past it the list holds unchanged ([`kept_runs`]).
    /// A table is refused — its chunks handed back — when this sequence
    /// already has a buffer.
    pub(crate) fn borrow_windows(
        &mut self,
        borrowed: &[&ChunkWindow],
        table: Option<DecodeTable>,
    ) -> DetachedChunks {
        let clones = |b: &[&ChunkWindow]| b.iter().map(|&c| c.clone()).collect::<Vec<_>>();
        let Some(mut table) = table else {
            self.replace_chunks(clones(borrowed));
            self.set_writer_start_idx(borrowed.len());
            return DetachedChunks::none();
        };
        table.mark_moved_since();
        let DecodeTable {
            gpu_chunks,
            chunks,
            base_pos,
            pending_from,
            epoch: _,
        } = table;
        if self.has_decode_gpu_chunks() {
            self.replace_chunks(clones(borrowed));
            self.set_writer_start_idx(borrowed.len());
            return DetachedChunks {
                chunks,
                pins: PinSet::new(),
            };
        }
        let first = first_unlike(&chunks, base_pos, borrowed, self.base_pos);
        let stale = pending_from.map_or(first, |p| p.min(first));
        // Past the stale mark the buffer's entries are kept only where a run
        // of the list stands unchanged: below the entries it holds behind the
        // host — the old writer's, a pending commit's, its own stale mark's —
        // and never one it was told changed in place.
        let old_limit = [
            Some(gpu_chunks.write_idx()),
            pending_from,
            gpu_chunks.stale_from(),
        ]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(chunks.len());
        let runs = if first == 0 && base_pos != self.base_pos {
            Vec::new()
        } else {
            kept_runs(
                &chunks,
                old_limit,
                borrowed,
                stale,
                &gpu_chunks.stale_entries_sorted(),
            )
        };
        let mut old: Vec<Option<ChunkWindow>> = chunks.into_iter().map(Some).collect();
        let list: Vec<ChunkWindow> = borrowed
            .iter()
            .zip(stood_at(&runs))
            .map(|(&b, at)| {
                let theirs = old
                    .get(at)
                    .and_then(Option::as_ref)
                    .is_some_and(|o| same_window(o, b));
                match theirs {
                    true => old[at].take().unwrap_or_else(|| b.clone()),
                    false => b.clone(),
                }
            })
            .collect();
        self.replace_chunks(list);
        self.set_writer_start_idx(borrowed.len());
        self.gpu_chunks = gpu_chunks;
        self.gpu_chunks.mark_stale_from(stale);
        self.gpu_chunks.keep_runs(runs);
        DetachedChunks {
            chunks: old.into_iter().flatten().collect(),
            pins: PinSet::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An entry is looked for where it stood.** Two chunks came in at index
    /// 3: what stood at 3 and 4 is at 5 and 6. One chunk then left: what is at
    /// 7 onwards stood at 6 onwards. Before the first run, and with none, an
    /// entry is where it was.
    #[test]
    fn an_entry_is_looked_for_where_it_stood() {
        let run = |new, old, len| KeptRun { new, old, len };
        let runs = [run(5, 3, 2), run(7, 6, 3)];
        let at: Vec<usize> = stood_at(&runs).take(10).collect();
        assert_eq!(at, [0, 1, 2, 3, 4, 3, 4, 6, 7, 8]);
        let none: Vec<usize> = stood_at(&[]).take(3).collect();
        assert_eq!(none, [0, 1, 2]);
    }
}
