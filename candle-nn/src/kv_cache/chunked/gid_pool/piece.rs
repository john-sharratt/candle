//! A piece's permanent entry: where it stands, and how many hold it
//! (`docs/kv_fixed_names.md`).
//!
//! A [`ChunkGid`](super::ChunkGid) names a piece, not a slot. The piece's place,
//! its arena and slot, is read from here at each use, so a move that writes it
//! once has moved it for every holder.
//!
//! **An entry's memory is never given back**, only its use: entries stand in
//! segments that live as long as the process, and one let go of is handed to the
//! next piece. So a walk that finds a slot's piece while another thread drops the
//! last reference to it reads an entry and never freed memory, and [`hold_at`]
//! asks the entry whether it still stands there.

use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use super::{ArenaKey, ArenaRefcounts, GID_STRIDE};

/// No piece: what a slot claimed and not yet named holds.
pub(super) const NO_PIECE: u32 = u32::MAX;

/// Entries a segment holds.
const SEGMENT: usize = 1 << 16;
/// Segments there can be: 268 million pieces, past every slot a card's smallest
/// class could give.
const SEGMENTS: usize = 1 << 12;

/// The place of an entry no piece uses.
const NOWHERE: i64 = -1;

/// One piece's entry.
#[derive(Debug)]
pub(super) struct Piece {
    /// `arena * GID_STRIDE + slot`, or [`NOWHERE`].
    place: AtomicI64,
    /// References held; 0 for a free entry.
    refs: AtomicU32,
    /// The device address of the place, kept for a `KvHead` record alone, whose
    /// address every slice header holds; 0 for any other piece.
    address: AtomicU64,
    /// The table of the arena it stands in. Locked by a move and by the last
    /// reference's drop, so whichever comes second finds what the first left.
    table: Mutex<Option<Arc<ArenaRefcounts>>>,
}

impl Piece {
    fn free() -> Self {
        Self {
            place: AtomicI64::new(NOWHERE),
            refs: AtomicU32::new(0),
            address: AtomicU64::new(0),
            table: Mutex::new(None),
        }
    }

    /// The record's device address, 0 for a piece that is none.
    #[inline]
    pub(super) fn address(&self) -> u64 {
        self.address.load(Ordering::Acquire)
    }

    /// Keep `address` as where this record stands.
    pub(super) fn set_address(&self, address: u64) {
        self.address.store(address, Ordering::Release);
    }

    /// One more reference, by someone who may hold none: `false` when there is none
    /// left to add to.
    fn add_if_held(&self) -> bool {
        self.refs
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n > 0).then(|| n + 1)
            })
            .is_ok()
    }

    /// Where it stands now.
    #[inline]
    pub(super) fn place(&self) -> i64 {
        self.place.load(Ordering::Acquire)
    }

    /// The pool it was claimed from, which a move never changes. `None` for a free
    /// entry.
    pub(super) fn key(&self) -> Option<ArenaKey> {
        lock(&self.table).as_ref().map(|t| t.key)
    }

    /// References held.
    #[inline]
    pub(super) fn refs(&self) -> usize {
        self.refs.load(Ordering::Relaxed) as usize
    }

    /// One more reference, by someone who holds one.
    #[inline]
    pub(super) fn add(&self) {
        self.refs.fetch_add(1, Ordering::Relaxed);
    }
}

/// The entries there are, by segment.
static SEGMENT_OF: [OnceLock<Box<[Piece]>>; SEGMENTS] = [const { OnceLock::new() }; SEGMENTS];

/// Entries let go of, and the first never used.
struct Free {
    returned: Vec<u32>,
    next: u32,
}

static FREE: Mutex<Free> = Mutex::new(Free {
    returned: Vec::new(),
    next: 0,
});

/// What a lock guards here is whole at every step, whatever a panic left of it.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The entry `name`.
#[inline]
pub(super) fn piece(name: u32) -> &'static Piece {
    let segment = SEGMENT_OF[name as usize / SEGMENT]
        .get_or_init(|| (0..SEGMENT).map(|_| Piece::free()).collect());
    &segment[name as usize % SEGMENT]
}

/// Name a piece for each of `places`, slots of `table`'s arena the caller claimed,
/// one reference each. One lock for all of the entries.
pub(super) fn name_all(table: &Arc<ArenaRefcounts>, places: &[i64]) -> Vec<u32> {
    let names: Vec<u32> = {
        let mut free = lock(&FREE);
        let reused = free.returned.len().min(places.len());
        let at = free.returned.len() - reused;
        let mut names = free.returned.split_off(at);
        let fresh = (places.len() - reused) as u32;
        assert!(
            free.next as usize + fresh as usize <= SEGMENT * SEGMENTS,
            "every piece entry is in use: {} of them",
            SEGMENT * SEGMENTS
        );
        names.extend(free.next..free.next + fresh);
        free.next += fresh;
        names
    };
    for (&name, &place) in names.iter().zip(places) {
        let p = piece(name);
        *lock(&p.table) = Some(Arc::clone(table));
        p.place.store(place, Ordering::Release);
        p.set_address(0);
        p.refs.store(1, Ordering::Release);
        table.set_piece(place as usize % GID_STRIDE, name);
    }
    names
}

/// One reference to `name` fewer. The last frees the slot it stands in, and then the
/// entry.
pub(super) fn drop_one(name: u32) {
    let p = piece(name);
    match p.refs.fetch_sub(1, Ordering::AcqRel) {
        1 => {}
        0 => panic!("piece {name} was let go of more often than held"),
        _ => return,
    }
    {
        let mut stands = lock(&p.table);
        let place = p.place.swap(NOWHERE, Ordering::AcqRel);
        let table = stands
            .take()
            .expect("a piece that is held stands somewhere");
        table.free_slot(place);
    }
    lock(&FREE).returned.push(name);
}

/// Take a reference to `name`, read from the slot at `place`. `false` when it does
/// not stand there: its last reference went between the two.
pub(super) fn hold_at(name: u32, place: i64) -> bool {
    let p = piece(name);
    if !p.add_if_held() {
        return false;
    }
    if p.place() == place {
        return true;
    }
    drop_one(name);
    false
}

/// Stand `name`, which the caller holds, at `to` in `table`'s arena, whose slot the
/// caller has claimed; and free the slot it left. `address` is `to`'s, kept for a
/// record ([`Piece::address`]).
///
/// Every holder names the new place from the store on. The caller has the bytes in
/// both places, the device drained and the chunk locations frozen
/// (`migrate_flight`).
pub(super) fn stand_at(name: u32, table: &Arc<ArenaRefcounts>, to: i64, address: u64) {
    let p = piece(name);
    let mut stands = lock(&p.table);
    let Some(left) = stands.replace(Arc::clone(table)) else {
        panic!("piece {name} is held and stands in no arena");
    };
    let from = p.place();
    table.set_piece(to as usize % GID_STRIDE, name);
    if p.address() != 0 {
        p.set_address(address);
    }
    p.place.store(to, Ordering::Release);
    left.free_slot(from);
}
