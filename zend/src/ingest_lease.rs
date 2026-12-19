//! One reader for a unit two members find at the same time.
//!
//! Branch ingest already skips a unit whose conversation has replicated
//! (`docs/replicated_substrate.md` §10.4). That misses the startup window,
//! where every member plans the same unread tree before any of them has
//! written a content key. Each file and each folder is leased under
//! `ingest/<content key>` before its conversation is minted. The member that
//! holds the lease reads it; the others leave that unit and take the next, so
//! the machines that are up read different units at the same time. The
//! conversation arrives with replication.
//!
//! A member that cannot propose — it is not joined — reads the unit itself.
//! Two such members can still both read it, and the lower version stamp
//! keeps the unit, as it does for any pair of readings that both finish.
//!
//! **A unit's calibration is leased the same way**, under `calibrate/<marker>`
//! ([`share_calibration`]). Every member's calibration pass plans the same
//! uncalibrated units from the same replicated substrate, and before this each
//! calibrated all of them: on 2026-10-31 BlackWorld and WhiteWorld both took
//! the same fifteen code_reading units, and WhiteWorld's copy — 24 questions a
//! unit, each in its own conversation — filled its card while BlackWorld's had
//! already sealed. The calibration arrives with replication like the reading.
//!
//! **A worker's turns are leased the same way**, under `worker/<conversation>`
//! ([`share_worker`]), for as long as a member runs them: every way of starting
//! one — a task, an answer, a handing, a boot scan finishing a round, the sweep
//! starting a lost task — takes it first. The worker's record replicates, so
//! it cannot decide this: on 2026-10-31 WhiteWorld's boot scan took a worker
//! back four seconds before BlackWorld's sweep did, each on a copy of the record
//! saying nobody ran it, and both wrote the conversation.
//!
//! **A worker never runs without its lease.** A unit read twice costs a reading,
//! and the lower stamp keeps one; a worker run twice writes one conversation
//! from two members and can commit from a base gone stale. So a member in a
//! cluster that cannot propose — rejoining, drained, in fault mode — leaves a
//! worker's turns to whoever can. On 2026-11-01 WhiteWorld, rejoining after an
//! upgrade, took a live BlackWorld worker this way and ran it for nine minutes.
//!
//! **A unit's lease lasts as long as its work moves.** [`Guard`] renews on a
//! timer for as long as it lives, and it lives as long as the reading or
//! calibration holding it waits — so every one of those waits gives up a turn
//! that has stood still for `candle_conversation::handle::STALL`
//! (`ConversationError::TurnStalled`), and the guard drops with the work. A
//! card that cannot admit the unit's turns hands the unit back within a minute
//! instead of holding it for as long as the card stays full
//! (`docs/replicated_substrate.md` §10.4).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cluster::replicate::{LeaseEvent, Replicator};
use cluster::reserve::{machine as reservation, Reservation};
use tokio::sync::broadcast::{self, Receiver};

use crate::ingest_holdoff::{holdoff, Holdoff};

/// How long a reading may hold its unit. A crash frees it when this runs out
/// unrenewed, and another member's next pass takes it.
const INGEST_TTL: Duration = Duration::from_secs(120);

/// How often the holder renews [`INGEST_TTL`] while the reading is still
/// running.
const RENEW_EVERY: Duration = Duration::from_secs(30);

/// How long to wait for the vote before leaving the unit for a later pass.
const CLAIM_WAIT: Duration = Duration::from_secs(5);

/// How long to wait for a previous holder's writes to arrive before deciding
/// the unit is still unread.
const APPLY_WAIT: Duration = Duration::from_secs(5);

const PREFIX: &[u8] = b"ingest/";

const CALIBRATE_PREFIX: &[u8] = b"calibrate/";

const WORKER_PREFIX: &[u8] = b"worker/";

const FACE_PREFIX: &[u8] = b"face/";

const EXCLUSION_PREFIX: &[u8] = b"exclusion/";

const PREWARM_PREFIX: &[u8] = b"prewarm/";

const RUN_PREFIX: &[u8] = b"experience/";

const READING_PREFIX: &[u8] = b"reading_adapter/";

/// The lease key for a content key.
pub fn lease_key(content_key: &str) -> Vec<u8> {
    prefixed(PREFIX, content_key)
}

/// The lease key for a unit's calibration, by its calibration marker.
pub fn calibration_key(marker: &str) -> Vec<u8> {
    prefixed(CALIBRATE_PREFIX, marker)
}

/// The lease key for the turns of the worker conversation `conv_id`.
pub fn worker_key(conv_id: &str) -> Vec<u8> {
    prefixed(WORKER_PREFIX, conv_id)
}

/// The lease key for a unit's face, by the unit's content key.
pub fn face_key(content_key: &str) -> Vec<u8> {
    prefixed(FACE_PREFIX, content_key)
}

/// The lease key for a group's chunk-exclusion learner, by the group's name.
pub fn exclusion_key(group: &str) -> Vec<u8> {
    prefixed(EXCLUSION_PREFIX, group)
}

/// The lease key for the shared journal run of a warm scope
/// (`docs/shared_journal_sections.md` §7.3).
pub fn prewarm_key(scope: &str) -> Vec<u8> {
    prefixed(PREWARM_PREFIX, scope)
}

/// The lease key for a calibration run, by its run marker
/// (`docs/calibration_experience.md` §2).
pub fn run_key(marker: &str) -> Vec<u8> {
    prefixed(RUN_PREFIX, marker)
}

/// The lease key for the reading adapter's calibration pass, by the trunk it
/// fits (`docs/kv_reading_adapter.md` §8.1).
pub fn reading_adapter_key(trunk: &str) -> Vec<u8> {
    prefixed(READING_PREFIX, trunk)
}

fn prefixed(prefix: &[u8], name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(prefix.len() + name.len());
    key.extend_from_slice(prefix);
    key.extend_from_slice(name.as_bytes());
    key
}

/// Whether `key` is one of this module's: a reading's, a calibration's, a
/// worker's, a face's, an exclusion learner's, a warm scope's, a calibration
/// run's or the reading adapter's pass.
fn is_unit_lease(key: &[u8]) -> bool {
    [
        PREFIX,
        CALIBRATE_PREFIX,
        WORKER_PREFIX,
        FACE_PREFIX,
        EXCLUSION_PREFIX,
        PREWARM_PREFIX,
        RUN_PREFIX,
        READING_PREFIX,
    ]
    .iter()
    .any(|prefix| key.starts_with(prefix))
}

/// What this member should do with a unit it found unread.
pub enum Share {
    /// Read it. The guard is dropped when the reading finishes or is abandoned,
    /// which hands the lease back.
    Mine(Guard),
    /// Leave it, for the reason given.
    Left(Left),
}

/// Why a unit is left. A unit left for any of them waits for a later pass, or
/// for a member elsewhere — but the log says which, because "another member
/// holds it" on a machine that is only reserved sends whoever reads it after
/// a lease no member holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Left {
    /// Another member holds its lease, or the vote for it was not won.
    Held,
    /// This machine is reserved (`docs/house_modes.md` §4): it reads nothing.
    Reserved,
    /// This member's ingest is off, or cooling down after a failure
    /// ([`crate::ingest_holdoff`]).
    HeldOff,
}

impl Left {
    /// The reason, for a log line.
    pub fn why(self) -> &'static str {
        match self {
            Left::Held => "another member holds its ingest lease",
            Left::Reserved => "this machine is reserved",
            Left::HeldOff => "this member's ingest is held off",
        }
    }
}

/// Holds an ingest lease until dropped, or nothing when this member is reading
/// because it could not propose.
pub struct Guard {
    seat: Option<Arc<dyn LeaseSeat>>,
    key: Vec<u8>,
    stop: Arc<AtomicBool>,
    renew: Option<JoinHandle<()>>,
    /// A previous holder handed the unit back and its writes were waited on.
    /// The caller checks the substrate again before minting a conversation.
    recheck: bool,
}

impl Guard {
    fn local() -> Guard {
        Guard {
            seat: None,
            key: Vec::new(),
            stop: Arc::new(AtomicBool::new(true)),
            renew: None,
            recheck: false,
        }
    }

    /// Whether the substrate should be consulted again before this unit is read.
    pub fn recheck(&self) -> bool {
        self.recheck
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(renew) = self.renew.take() {
            let _ = renew.join();
        }
        if let Some(seat) = self.seat.take() {
            seat.release(&self.key);
        }
    }
}

/// The member's replication, once it has joined. Absent until then, and a
/// daemon with no cluster never sets it: every unit is read here.
static SEAT: Mutex<Option<Arc<dyn LeaseSeat>>> = Mutex::new(None);

/// Who handed an `ingest/` lease back, and how far their own writes reached.
type Handback = (u64, u64);

/// Every ingest lease handed back and not yet taken up again.
type Handbacks = HashMap<Vec<u8>, Handback>;

/// `ingest/` leases handed back, so the next holder waits for those writes
/// before it decides the unit is still unread.
static RELEASED: Mutex<Option<Handbacks>> = Mutex::new(None);

static WATCH: OnceLock<()> = OnceLock::new();

/// Remember `replicator` and follow its lease events. Later calls replace the
/// seat the readings propose through; the event watch keeps the first one,
/// which is this process's replicator for the life of the load.
pub fn install(replicator: Arc<Replicator>) {
    let seat: Arc<dyn LeaseSeat> = Arc::new(ClusterSeat(replicator));
    *SEAT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&seat));
    if WATCH.set(()).is_ok() {
        let _ = thread::Builder::new()
            .name("ingest-lease".into())
            .spawn(move || watch(seat));
    }
}

/// This member's id in the cluster, or `0` when it has not joined one — what a
/// pass orders its queue by, so members order the same queue differently.
pub fn member() -> u64 {
    SEAT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |seat| seat.member())
}

/// The order this member walks a pass's queue of `keys` in, the units `first`
/// names ahead of the rest — see [`order_for`].
pub fn order(keys: &[String], first: impl Fn(usize) -> bool) -> Vec<usize> {
    order_for(keys, member(), first)
}

/// Each index of `keys`: those `first` names before all others, and within
/// each, by a hash of `member` and the key. Two members order the same queue
/// differently, so their pools meet on few units — walked in one order, both
/// reached the same units at the same moment, and every unit one held the
/// other passed over — and a member orders it the same way every pass.
/// `first` is what a pass wants read before anything else: the units a
/// drawing group draws, which place nothing until they are read.
fn order_for(keys: &[String], member: u64, first: impl Fn(usize) -> bool) -> Vec<usize> {
    let rank = |key: &str| {
        // FNV-1a over the member's bytes and the key's: stable across runs and
        // builds, which a std hasher does not promise.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in member.to_le_bytes().iter().chain(key.as_bytes()) {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    };
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by_key(|&i| (!first(i), rank(&keys[i]), i));
    order
}

/// Lease `content_key`. [`Share::Mine`] when this member should read the unit.
pub fn share(content_key: &str) -> Share {
    share_key(lease_key(content_key))
}

/// Lease the calibration `marker` names. [`Share::Mine`] when this member
/// should calibrate the unit; on a [`Guard::recheck`] the caller looks again
/// for a calibration carrying the marker before it asks for one.
pub fn share_calibration(marker: &str) -> Share {
    share_key(calibration_key(marker))
}

/// Lease the face of the unit `content_key` names. [`Share::Mine`] when this
/// member should seal it; on a [`Guard::recheck`] the caller looks again for a
/// face before it seals one. Every member's pass finds the same faceless units
/// from the same replicated substrate, as with calibration.
pub fn share_face(content_key: &str) -> Share {
    share_key(face_key(content_key))
}

/// Lease the chunk-exclusion learner of the group named `group`
/// (`docs/incremental_chunk_exclusion.md` §4.6). [`Share::Mine`] when this
/// member should fold it — one member in the cluster at a time, every other
/// installing the cut its records replicate.
///
/// **Left alone when this member cannot propose**, as a worker's turns are: a
/// unit read twice costs a reading, but two learners folding one group write
/// one group's records from two states, and the greatest stamp would keep a
/// mix of both. A member outside any cluster folds it itself; a reserved
/// machine leaves it.
pub fn share_exclusion(group: &str) -> Share {
    if reservation().holds() {
        return Share::Left(Left::Reserved);
    }
    let seat = SEAT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match seat {
        Some(seat) => claim_worker(seat, exclusion_key(group)),
        None => Share::Mine(Guard::local()),
    }
}

/// Lease the reading adapter's calibration pass for the trunk `trunk` (its
/// hex) names (`docs/kv_reading_adapter.md` §8.1). [`Share::Mine`] when this
/// member should fit it — one member in the cluster at a time, every other
/// installing the adapter its record replicates.
///
/// **Left alone when this member cannot propose**, as the exclusion learner
/// is: two members fitting at once would each write an adapter, and the
/// greatest stamp would keep one of two fits for the pairs both spent. A
/// member outside any cluster fits it itself; a reserved machine leaves it.
pub fn share_reading_adapter(trunk: &str) -> Share {
    if reservation().holds() {
        return Share::Left(Left::Reserved);
    }
    let seat = SEAT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match seat {
        Some(seat) => claim_worker(seat, reading_adapter_key(trunk)),
        None => Share::Mine(Guard::local()),
    }
}

/// Lease the shared journal run of the warm scope `scope`. [`Share::Mine`] when
/// this member should seal it; the others receive it by replication. A run
/// sealed twice costs a seal and keeps one stream, so a member that cannot
/// propose seals it itself, as it reads a unit.
pub fn share_prewarm(scope: &str) -> Share {
    share_key(prewarm_key(scope))
}

/// Lease the calibration run `marker` names. [`Share::Mine`] when this member
/// should run it; on a [`Guard::recheck`] the caller looks again for a run
/// carrying the marker before it starts one. Every member finds the same owed
/// runs from the same replicated substrate, as with calibration.
pub fn share_run(marker: &str) -> Share {
    share_key(run_key(marker))
}

/// Lease the turns of the worker conversation `conv_id`. [`Share::Mine`] when
/// this member should run them, having waited for the turns the last holder
/// wrote; [`Share::Left`] too when it cannot propose. Blocks for the vote, so
/// it is not called on the runtime.
pub fn share_worker(conv_id: &str) -> Share {
    let seat = SEAT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match seat {
        Some(seat) => claim_worker(seat, worker_key(conv_id)),
        None => Share::Mine(Guard::local()),
    }
}

fn share_key(key: Vec<u8>) -> Share {
    share_on(key, &reservation(), holdoff(), Instant::now())
}

/// [`share_key`] on `reservation` and `holdoff` at `now`. **A reserved machine
/// reads nothing** (`docs/house_modes.md` §4), and neither does one whose
/// ingest is off or whose last reading failed a moment ago
/// ([`crate::ingest_holdoff`]): every unit, calibration and face is left as
/// one another member holds is, for the next pass after the hold ends — or for
/// a member elsewhere, whose pass finds it unread. A worker's turns are not
/// leased here: they are Zen doing what someone asked of it.
fn share_on(key: Vec<u8>, reservation: &Reservation, holdoff: &Holdoff, now: Instant) -> Share {
    if reservation.holds() {
        return Share::Left(Left::Reserved);
    }
    if holdoff.leaves(now) {
        return Share::Left(Left::HeldOff);
    }
    let seat = SEAT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    match seat {
        Some(seat) => claim(seat, key),
        None => Share::Mine(Guard::local()),
    }
}

/// [`ask`] for a unit, which this member reads itself when it cannot propose.
fn claim(seat: Arc<dyn LeaseSeat>, key: Vec<u8>) -> Share {
    ask(seat, key).unwrap_or_else(|| Share::Mine(Guard::local()))
}

/// [`ask`] for a worker's turns, which are left alone when it cannot propose.
fn claim_worker(seat: Arc<dyn LeaseSeat>, key: Vec<u8>) -> Share {
    ask(seat, key).unwrap_or(Share::Left(Left::Held))
}

/// Put `key` to the vote, and what came of it. `None` when this member may not
/// propose at all.
fn ask(seat: Arc<dyn LeaseSeat>, key: Vec<u8>) -> Option<Share> {
    let mut events = seat.subscribe();
    if !seat.try_acquire(&key) {
        return None;
    }
    Some(voted(seat, key, &mut events))
}

/// Wait for the vote on `key`, already asked for.
fn voted(seat: Arc<dyn LeaseSeat>, key: Vec<u8>, events: &mut Receiver<LeaseEvent>) -> Share {
    let deadline = Instant::now() + CLAIM_WAIT;
    loop {
        if seat.holds(&key) {
            let recheck = wait_applied(&seat, &key);
            return Share::Mine(held(seat, key, recheck));
        }
        match events.try_recv() {
            Ok(LeaseEvent::Held { key: got }) if got == key => {
                let recheck = wait_applied(&seat, &key);
                return Share::Mine(held(seat, key, recheck));
            }
            Ok(LeaseEvent::Busy { key: got, .. }) if got == key => return Share::Left(Left::Held),
            Ok(LeaseEvent::Lost { key: got }) if got == key => return Share::Left(Left::Held),
            Ok(_) => {}
            Err(broadcast::error::TryRecvError::Empty) => {
                if Instant::now() >= deadline {
                    return if seat.holds(&key) {
                        let recheck = wait_applied(&seat, &key);
                        Share::Mine(held(seat, key, recheck))
                    } else {
                        Share::Left(Left::Held)
                    };
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(broadcast::error::TryRecvError::Lagged(_)) => {}
            Err(broadcast::error::TryRecvError::Closed) => {
                return if seat.holds(&key) {
                    let recheck = wait_applied(&seat, &key);
                    Share::Mine(held(seat, key, recheck))
                } else {
                    Share::Left(Left::Held)
                };
            }
        }
    }
}

fn held(seat: Arc<dyn LeaseSeat>, key: Vec<u8>, recheck: bool) -> Guard {
    let stop = Arc::new(AtomicBool::new(false));
    let renew_stop = Arc::clone(&stop);
    let renew_seat = Arc::clone(&seat);
    let renew_key = key.clone();
    let renew = thread::Builder::new()
        .name("ingest-lease-renew".into())
        .spawn(move || renew(renew_seat, renew_key, renew_stop))
        .ok();
    Guard {
        seat: Some(seat),
        key,
        stop,
        renew,
        recheck,
    }
}

fn renew(seat: Arc<dyn LeaseSeat>, key: Vec<u8>, stop: Arc<AtomicBool>) {
    let mut next = Instant::now() + RENEW_EVERY;
    while !stop.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(50));
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if Instant::now() >= next {
            seat.try_acquire(&key);
            next = Instant::now() + RENEW_EVERY;
        }
    }
}

/// Wait out a recorded hand-back. Returns whether one was recorded.
fn wait_applied(seat: &Arc<dyn LeaseSeat>, key: &[u8]) -> bool {
    let Some((by, through)) = take_release(key) else {
        return false;
    };
    let deadline = Instant::now() + APPLY_WAIT;
    while seat.applied(by) < through && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    true
}

fn handbacks() -> MutexGuard<'static, Option<Handbacks>> {
    RELEASED.lock().unwrap_or_else(|e| e.into_inner())
}

fn take_release(key: &[u8]) -> Option<Handback> {
    handbacks().get_or_insert_with(HashMap::new).remove(key)
}

fn note_release(key: Vec<u8>, by: u64, through: u64) {
    if !is_unit_lease(&key) {
        return;
    }
    handbacks()
        .get_or_insert_with(HashMap::new)
        .insert(key, (by, through));
}

fn watch(seat: Arc<dyn LeaseSeat>) {
    let mut events = seat.subscribe();
    loop {
        match events.blocking_recv() {
            Ok(LeaseEvent::Released { key, by, through }) => note_release(key, by, through),
            Ok(_) => {}
            Err(_) => break,
        }
    }
}

trait LeaseSeat: Send + Sync {
    fn try_acquire(&self, key: &[u8]) -> bool;
    fn holds(&self, key: &[u8]) -> bool;
    fn release(&self, key: &[u8]);
    fn subscribe(&self) -> Receiver<LeaseEvent>;
    fn applied(&self, origin: u64) -> u64;
    fn member(&self) -> u64;
}

struct ClusterSeat(Arc<Replicator>);

impl LeaseSeat for ClusterSeat {
    fn try_acquire(&self, key: &[u8]) -> bool {
        self.0.acquire(key, INGEST_TTL)
    }

    fn holds(&self, key: &[u8]) -> bool {
        self.0.holds(key)
    }

    fn release(&self, key: &[u8]) {
        self.0.release_lease(key, self.0.own_through());
    }

    fn subscribe(&self) -> Receiver<LeaseEvent> {
        self.0.lease_events()
    }

    fn applied(&self, origin: u64) -> u64 {
        self.0.applied_through(origin)
    }

    fn member(&self) -> u64 {
        self.0.node()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        id: u64,
        allow: bool,
        held: Arc<Mutex<HashMap<Vec<u8>, u64>>>,
        applied: Mutex<u64>,
        tx: broadcast::Sender<LeaseEvent>,
    }

    impl Fake {
        fn pair(id: u64, held: Arc<Mutex<HashMap<Vec<u8>, u64>>>) -> Arc<Fake> {
            let (tx, _) = broadcast::channel(32);
            Arc::new(Fake {
                id,
                allow: true,
                held,
                applied: Mutex::new(0),
                tx,
            })
        }
    }

    impl LeaseSeat for Fake {
        fn try_acquire(&self, key: &[u8]) -> bool {
            if !self.allow {
                return false;
            }
            let mut held = self.held.lock().unwrap();
            match held.get(key).copied() {
                Some(holder) if holder == self.id => {
                    let _ = self.tx.send(LeaseEvent::Held { key: key.to_vec() });
                }
                Some(holder) => {
                    let _ = self.tx.send(LeaseEvent::Busy {
                        key: key.to_vec(),
                        holder,
                    });
                }
                None => {
                    held.insert(key.to_vec(), self.id);
                    let _ = self.tx.send(LeaseEvent::Held { key: key.to_vec() });
                }
            }
            true
        }

        fn holds(&self, key: &[u8]) -> bool {
            self.held.lock().unwrap().get(key) == Some(&self.id)
        }

        fn release(&self, key: &[u8]) {
            let removed = self.held.lock().unwrap().remove(key);
            if removed == Some(self.id) {
                note_release(key.to_vec(), self.id, 7);
                let _ = self.tx.send(LeaseEvent::Released {
                    key: key.to_vec(),
                    by: self.id,
                    through: 7,
                });
            }
        }

        fn subscribe(&self) -> Receiver<LeaseEvent> {
            self.tx.subscribe()
        }

        fn applied(&self, _origin: u64) -> u64 {
            *self.applied.lock().unwrap()
        }

        fn member(&self) -> u64 {
            self.id
        }
    }

    /// **Each member walks the queue in an order of its own**: every unit
    /// once, the same order on every pass, and another member's differs.
    #[test]
    fn each_member_orders_the_queue_its_own_way() {
        let keys: Vec<String> = (0..64).map(|i| format!("v4:candle/f{i}.rs@{i}")).collect();
        let none = |_| false;
        let a = order_for(&keys, 0x8939_59be_acad_c372, none);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>(), "every unit once");
        assert_eq!(a, order_for(&keys, 0x8939_59be_acad_c372, none), "stable");
        let b = order_for(&keys, 0xa0ac_8817_8cb2_b57d, none);
        assert_ne!(a, b, "another member walks it otherwise");
        assert_ne!(a[..8], b[..8], "and starts on other units");
    }

    /// **What a pass wants first is walked first by every member**, and in an
    /// order of each member's own among itself.
    #[test]
    fn the_units_wanted_first_lead_for_every_member() {
        let keys: Vec<String> = (0..64).map(|i| format!("v4:candle/f{i}.rs@{i}")).collect();
        let first = |i: usize| i.is_multiple_of(8);
        let a = order_for(&keys, 0x8939_59be_acad_c372, first);
        let b = order_for(&keys, 0xa0ac_8817_8cb2_b57d, first);
        for o in [&a, &b] {
            assert!(o[..8].iter().all(|&i| first(i)), "{o:?}");
            assert!(o[8..].iter().all(|&i| !first(i)), "{o:?}");
        }
        assert_ne!(a[..8], b[..8], "the first ones in each member's own order");
    }

    /// **A reserved machine leaves every unit, and says so**: it asks no seat
    /// for it, and the reason is the reservation, not another member's lease.
    #[test]
    fn a_reserved_machine_leaves_every_unit() {
        let reserved = Reservation::new();
        reserved.observe(Some("rekordbox is open".into()), Instant::now());
        let free = Holdoff::new();
        let now = Instant::now();
        assert!(matches!(
            share_on(calibration_key("m"), &reserved, &free, now),
            Share::Left(Left::Reserved)
        ));
        assert!(matches!(
            share_on(lease_key("k"), &reserved, &free, now),
            Share::Left(Left::Reserved)
        ));
        assert_eq!(Left::Reserved.why(), "this machine is reserved");
    }

    /// **A member with ingest off, or cooling down after a failure, leaves
    /// every unit** and asks no seat for it; once the cooldown runs out it
    /// reads again.
    #[test]
    fn a_held_off_member_leaves_every_unit() {
        let unreserved = Reservation::new();
        let now = Instant::now();
        let off = Holdoff::new();
        off.set_enabled(false);
        assert!(matches!(
            share_on(lease_key("k"), &unreserved, &off, now),
            Share::Left(Left::HeldOff)
        ));
        assert!(matches!(
            share_on(face_key("k"), &unreserved, &off, now),
            Share::Left(Left::HeldOff)
        ));
        let cooling = Holdoff::new();
        let end = cooling.cool_down(now);
        assert!(matches!(
            share_on(calibration_key("m"), &unreserved, &cooling, now),
            Share::Left(Left::HeldOff)
        ));
        assert!(matches!(
            share_on(lease_key("k"), &unreserved, &cooling, end),
            Share::Mine(_)
        ));
    }

    #[test]
    fn lease_key_names_the_unit() {
        assert_eq!(
            lease_key("candle/zend/src/lib.rs@abc"),
            b"ingest/candle/zend/src/lib.rs@abc".to_vec()
        );
    }

    #[test]
    fn calibration_key_names_the_marker_apart_from_the_reading() {
        assert_eq!(
            calibration_key("code_reading:candle/zend/src/lib.rs@abc"),
            b"calibrate/code_reading:candle/zend/src/lib.rs@abc".to_vec()
        );
        assert_ne!(calibration_key("x@1"), lease_key("x@1"));
        assert!(is_unit_lease(&calibration_key("x@1")));
        assert!(is_unit_lease(&lease_key("x@1")));
        assert!(!is_unit_lease(b"upgrade/zend"));
    }

    /// **A calibration run is leased by its run marker**, apart from the
    /// calibration it was drafted in.
    #[test]
    fn run_key_names_the_run_apart_from_its_calibration() {
        assert_eq!(
            run_key("experience|1|6|0|code_reading|ab|v8:a.rs@01#1-40"),
            b"experience/experience|1|6|0|code_reading|ab|v8:a.rs@01#1-40".to_vec()
        );
        assert_ne!(run_key("x"), calibration_key("x"));
        assert!(is_unit_lease(&run_key("x")));
    }

    /// **The reading adapter's pass is leased by its trunk**, apart from every
    /// unit's, and is one of this module's leases.
    #[test]
    fn reading_adapter_key_names_the_trunk() {
        assert_eq!(
            reading_adapter_key("0fa0"),
            b"reading_adapter/0fa0".to_vec()
        );
        assert!(is_unit_lease(&reading_adapter_key("0fa0")));
    }

    /// **A group's exclusion learner is leased by the group's name**, apart
    /// from every unit's.
    #[test]
    fn exclusion_key_names_the_group() {
        assert_eq!(
            exclusion_key("code_reading"),
            b"exclusion/code_reading".to_vec()
        );
        assert_ne!(exclusion_key("x"), calibration_key("x"));
        assert!(is_unit_lease(&exclusion_key("code_reading")));
    }

    #[test]
    fn one_member_reads_a_unit_both_found() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let a = Fake::pair(1, Arc::clone(&held));
        let b = Fake::pair(2, Arc::clone(&held));
        let key = lease_key("candle/src/main.rs@111");
        let mine = claim(a, key.clone());
        let Share::Mine(guard) = mine else {
            panic!("the first member should read the unit");
        };
        assert!(!guard.recheck());
        assert!(matches!(claim(b, key), Share::Left(Left::Held)));
        drop(guard);
        assert!(held.lock().unwrap().is_empty());
    }

    /// **One member calibrates a unit every member's pass found**, and the
    /// unit's reading lease is a different lease: calibrating it does not keep
    /// another member from reading a new version of the file.
    #[test]
    fn one_member_calibrates_a_unit_both_passes_found() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let a = Fake::pair(1, Arc::clone(&held));
        let b = Fake::pair(2, Arc::clone(&held));
        let marker = "code_reading:candle/candle-conversation/src/substrate.rs@333";
        let Share::Mine(calibrating) = claim(
            Arc::clone(&a) as Arc<dyn LeaseSeat>,
            calibration_key(marker),
        ) else {
            panic!("the first pass calibrates the unit");
        };
        assert!(matches!(
            claim(
                Arc::clone(&b) as Arc<dyn LeaseSeat>,
                calibration_key(marker)
            ),
            Share::Left(Left::Held)
        ));
        assert!(matches!(
            claim(Arc::clone(&b) as Arc<dyn LeaseSeat>, lease_key(marker)),
            Share::Mine(_)
        ));
        drop(calibrating);
        *b.applied.lock().unwrap() = 7;
        let Share::Mine(next) = claim(b, calibration_key(marker)) else {
            panic!("a calibration handed back is free");
        };
        assert!(
            next.recheck(),
            "the next holder looks for the calibration first"
        );
    }

    /// **One member runs a worker's turns**: the member that reaches the lease
    /// second leaves them, whichever way it came, and the next holder waits for
    /// the turns the last one wrote.
    #[test]
    fn one_member_runs_a_worker_two_found_cut_off() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let boot = Fake::pair(1, Arc::clone(&held));
        let sweep = Fake::pair(2, Arc::clone(&held));
        let key = worker_key("mcp:owner:thread/task");
        assert_eq!(key, b"worker/mcp:owner:thread/task".to_vec());
        assert!(is_unit_lease(&key));
        let Share::Mine(running) = claim(Arc::clone(&boot) as Arc<dyn LeaseSeat>, key.clone())
        else {
            panic!("the boot scan reached it first");
        };
        assert!(matches!(
            claim(Arc::clone(&sweep) as Arc<dyn LeaseSeat>, key.clone()),
            Share::Left(Left::Held)
        ));
        drop(running);
        *sweep.applied.lock().unwrap() = 7;
        let Share::Mine(next) = claim(sweep, key) else {
            panic!("its turns are free once the holder is done");
        };
        assert!(next.recheck(), "and the holder's writes were waited on");
    }

    #[test]
    fn a_handed_back_unit_is_taken_after_its_writes_apply() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let a = Fake::pair(1, Arc::clone(&held));
        let b = Fake::pair(2, held);
        let key = lease_key("repo/dir@222");
        let Share::Mine(guard) = claim(Arc::clone(&a) as Arc<dyn LeaseSeat>, key.clone()) else {
            panic!("first holder");
        };
        drop(guard);
        *b.applied.lock().unwrap() = 7;
        let Share::Mine(next) = claim(b, key) else {
            panic!("the unit is free");
        };
        assert!(next.recheck());
    }

    #[test]
    fn a_member_that_cannot_propose_reads_locally() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let a = Fake::pair(1, held);
        let quiet = Arc::new(Fake {
            id: 1,
            allow: false,
            held: Arc::clone(&a.held),
            applied: Mutex::new(0),
            tx: a.tx.clone(),
        });
        let Share::Mine(guard) = claim(quiet, lease_key("local-only")) else {
            panic!("a cut-off member still reads");
        };
        assert!(!guard.recheck());
        assert!(a.held.lock().unwrap().is_empty());
    }

    /// **A member that cannot propose leaves a worker's turns alone**, where it
    /// would read a unit: its copy of the record may only be behind, and the
    /// worker may be running on the member that holds the lease.
    #[test]
    fn a_member_that_cannot_propose_leaves_a_worker_alone() {
        let held = Arc::new(Mutex::new(HashMap::new()));
        let a = Fake::pair(1, held);
        let rejoining = Arc::new(Fake {
            id: 2,
            allow: false,
            held: Arc::clone(&a.held),
            applied: Mutex::new(0),
            tx: a.tx.clone(),
        });
        let key = worker_key("mcp:owner:thread/task");
        assert!(matches!(
            claim_worker(rejoining, key.clone()),
            Share::Left(Left::Held)
        ));
        let Share::Mine(_running) = claim_worker(a, key) else {
            panic!("a member that can propose takes it");
        };
    }

    #[test]
    fn no_cluster_reads_every_unit() {
        let Share::Mine(guard) = share("unclustered") else {
            panic!("without a seat every unit is read here");
        };
        assert!(!guard.recheck());
        assert_eq!(member(), 0, "a member of no cluster orders by 0");
    }
}
