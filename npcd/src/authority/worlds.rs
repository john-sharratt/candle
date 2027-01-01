//! What this member knows of the worlds it hosts beyond the worlds themselves
//! (`docs/replicated_substrate.md` §9): its role in each, each world's records
//! as it last wrote or applied them, how far it has pulsed each world's events,
//! the handover it waits on, and which characters it runs.
//!
//! A daemon with no cluster is the authority of every world and runs every
//! character; nothing here is consulted beyond that.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use cluster::member::AppMember;
use npc_map::world::Tick;

use super::npc_lease::NpcLease;
use super::role::{Role, Roles};
use super::told::Told;
use super::written::{held_of, Written};

/// Which characters are part-way through a turn, and which are held for a
/// hand-back.
///
/// **One lock, because a turn and a hand-back each read what the other
/// writes.** A turn begins only if its character is not held, and a hand-back
/// is sent only if no turn is in progress; with the sets under separate locks
/// a turn could pass its check, a hand-back pass its own, and the character
/// run here after it was handed to another member.
#[derive(Default)]
struct Turns {
    /// Characters held for a hand-back, which take no turn meanwhile.
    handing: HashSet<u64>,
    /// Characters part-way through a turn, and how many: the mind's and each
    /// of its conversations' (`docs/npc_conversations.md` §9). A hand-back
    /// waits for every one of them to end.
    turning: HashMap<u64, usize>,
    /// Held characters whose hand-back has been sent: in flight, or to be sent
    /// again once an instant has passed.
    returning: HashMap<u64, Sending>,
}

/// Where a held character's hand-back stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sending {
    /// Sent, and not yet answered.
    InFlight,
    /// Not taken, or not answered in time: sent again from this instant on.
    RetryAt(Instant),
}

/// How long a hand-back not taken waits before it is sent again. A refusal
/// comes back at once, and a resend every beat would send one request and log
/// one warning per character twice a second for as long as the authority kept
/// refusing.
pub const HAND_BACK_RETRY: Duration = Duration::from_secs(5);

pub struct Standing {
    clustered: AtomicBool,
    /// Whether this member runs characters (`characters:` in its config). One
    /// that does not runs none, is never a world's authority, and hands back
    /// any lease still naming it (`docs/replicated_substrate.md` §9.5).
    characters: AtomicBool,
    /// Whether this member, running no characters, still hosts worlds
    /// (`host_worlds:` in its config): their authority while no member that
    /// runs characters is ready to be (`world_lease::asker`).
    host_worlds: AtomicBool,
    /// See [`Self::set_characters_of`].
    characters_of: OnceLock<BTreeSet<String>>,
    roles: Roles,
    /// When each world took its role, in wall-clock milliseconds.
    since: Mutex<BTreeMap<String, u64>>,
    /// Each world's records as this member last wrote them, as its authority,
    /// or applied them, following it, with their leases parsed. Held only for
    /// an `Arc` insert and the held set's store.
    written: Mutex<BTreeMap<String, Arc<Written>>>,
    /// The substrate's custom-object version each world was last read at.
    followed: Mutex<BTreeMap<String, u64>>,
    /// The last tick of each world's events sent as a pulse.
    pulsed: Mutex<BTreeMap<String, Tick>>,
    /// The handover each world waits on: the member that released its lease,
    /// and through which of its own `oseq`s it wrote.
    waiting: Mutex<BTreeMap<String, (u64, u64)>>,
    /// The member another holds each world's lease by, as this member was
    /// last told on asking for it.
    busy: Mutex<BTreeMap<String, u64>>,
    /// Characters handed back to the authority, by world, to lend on.
    handed: Mutex<BTreeMap<String, BTreeMap<u64, NpcLease>>>,
    /// Deliveries for characters that run elsewhere, gathered over a beat.
    told: Mutex<BTreeMap<String, Vec<Told>>>,
    /// The characters this member runs, computed from `written` and stored
    /// while its lock is held, so [`Self::runs`] — lock-free — never disagrees
    /// with it.
    held: ArcSwap<BTreeSet<u64>>,
    /// Which characters are mid-turn and which are held for a hand-back, under
    /// one lock — see [`Turns`].
    turns: Mutex<Turns>,
    /// Characters lent here that wait for their last holder's writes before
    /// they wake, since when (`docs/cooperative_admission.md` §4.6).
    arriving: Mutex<HashMap<u64, Instant>>,
    /// Writes on their way to a world's authority, each sent once until it
    /// has answered.
    sending: Mutex<HashSet<String>>,
    /// Worlds taken in this boot from the objects kept before world records:
    /// all of them, and those whose records are not written yet.
    legacy: Mutex<(BTreeSet<String>, BTreeSet<String>)>,
    /// The ids each world had before it was renamed, from the worlds' files
    /// (`docs/world_rename.md` §2).
    formers: Mutex<BTreeMap<String, Vec<String>>>,
    /// Worlds taken in this boot from a former id, with it, whose records are
    /// not written yet — the former is retired once they are.
    renamed: Mutex<BTreeMap<String, String>>,
    member: OnceLock<Arc<AppMember>>,
}

impl Standing {
    /// A daemon hosting no world yet: the authority of every world it will
    /// host when `clustered` is false, a replica of each until its lease says
    /// otherwise when it is true.
    pub fn new(clustered: bool) -> Self {
        let standing = Self {
            clustered: AtomicBool::new(false),
            characters: AtomicBool::new(true),
            host_worlds: AtomicBool::new(false),
            characters_of: OnceLock::new(),
            roles: Roles::new(Role::Authority { epoch: 0 }),
            since: Mutex::new(BTreeMap::new()),
            written: Mutex::new(BTreeMap::new()),
            followed: Mutex::new(BTreeMap::new()),
            pulsed: Mutex::new(BTreeMap::new()),
            waiting: Mutex::new(BTreeMap::new()),
            busy: Mutex::new(BTreeMap::new()),
            handed: Mutex::new(BTreeMap::new()),
            told: Mutex::new(BTreeMap::new()),
            held: ArcSwap::from_pointee(BTreeSet::new()),
            turns: Mutex::new(Turns::default()),
            arriving: Mutex::new(HashMap::new()),
            sending: Mutex::new(HashSet::new()),
            legacy: Mutex::new((BTreeSet::new(), BTreeSet::new())),
            formers: Mutex::new(BTreeMap::new()),
            renamed: Mutex::new(BTreeMap::new()),
            member: OnceLock::new(),
        };
        if clustered {
            standing.set_clustered();
        }
        standing
    }

    pub fn clustered(&self) -> bool {
        self.clustered.load(Ordering::Relaxed)
    }

    /// This daemon is a member of a cluster: every world it hosts is followed
    /// until its lease says otherwise. Set before any world is hosted.
    pub fn set_clustered(&self) {
        self.clustered.store(true, Ordering::Relaxed);
        self.roles.set_default(Role::Replica);
    }

    pub fn characters(&self) -> bool {
        self.characters.load(Ordering::Relaxed)
    }

    /// Whether this member runs characters. Set before any world is hosted.
    pub fn set_characters(&self, characters: bool) {
        self.characters.store(characters, Ordering::Relaxed);
    }

    /// Whether this member, when it runs no characters, still hosts worlds.
    /// Set before any world is hosted.
    pub fn set_host_worlds(&self, host_worlds: bool) {
        self.host_worlds.store(host_worlds, Ordering::Relaxed);
    }

    /// The worlds whose characters this member runs though it runs no others'.
    /// Set before any world is hosted.
    pub fn set_characters_of(&self, worlds: &[String]) {
        let _ = self.characters_of.set(worlds.iter().cloned().collect());
    }

    /// Whether `world`'s characters are this member's own to run: it runs no
    /// others, and is `world`'s authority. It then lends them to itself.
    ///
    /// **Only as the authority.** The group counts this member as one that
    /// takes no lease, so an authority elsewhere moves its characters without
    /// waiting for it (`npc_lease::take_back`): none may run here by then.
    pub fn keeps_cast_of(&self, world: &str) -> bool {
        !self.characters()
            && self.characters_of.get().is_some_and(|w| w.contains(world))
            && self.role(world).is_authority()
    }

    /// Whether this member runs those of `world`'s characters that are lent to
    /// it.
    pub fn runs_cast_of(&self, world: &str) -> bool {
        self.characters() || self.keeps_cast_of(world)
    }

    /// Whether this member may be a world's authority: it runs characters, or
    /// hosts worlds without them.
    pub fn hosts_worlds(&self) -> bool {
        self.characters() || self.host_worlds.load(Ordering::Relaxed)
    }

    /// Whether this member hosts worlds and runs no characters: it asks for a
    /// world only while no member that runs characters is ready to
    /// (`world_lease::asker`).
    pub fn stands_in(&self) -> bool {
        !self.characters() && self.host_worlds.load(Ordering::Relaxed)
    }

    /// The cluster this member joined.
    pub fn set_member(&self, member: Arc<AppMember>) {
        let _ = self.member.set(member);
    }

    pub fn member(&self) -> Option<&Arc<AppMember>> {
        self.member.get()
    }

    /// This member's node, once it has joined.
    pub fn node(&self) -> Option<u64> {
        self.member.get().map(|m| m.node())
    }

    pub fn role(&self, world: &str) -> Role {
        self.roles.get(world)
    }

    /// Give `world` `role` as of `now_ms`; the role it had.
    pub fn set_role(&self, world: &str, role: Role, now_ms: u64) -> Role {
        let was = self.roles.set(world, role);
        if was.name() != role.name() {
            // Which characters run here may hang on it.
            self.recompute_held();
            self.since.lock().unwrap().insert(world.to_string(), now_ms);
        }
        was
    }

    pub fn since(&self, world: &str) -> u64 {
        self.since.lock().unwrap().get(world).copied().unwrap_or(0)
    }

    /// Whether this member writes `world`: it runs it, as its authority or cut
    /// off from it.
    pub fn writes(&self, world: &str) -> bool {
        !matches!(self.role(world), Role::Replica)
    }

    /// `world`'s records as last written or applied, shared — empty for a
    /// world with none.
    pub fn written(&self, world: &str) -> Arc<Written> {
        self.written
            .lock()
            .unwrap()
            .get(world)
            .cloned()
            .unwrap_or_default()
    }

    /// `world`'s records are now `written`: the characters this member runs
    /// are recomputed from every world's leases, in the same hold.
    pub fn set_written(&self, world: &str, written: Written) {
        let mut all = self.written.lock().unwrap();
        all.insert(world.to_string(), Arc::new(written));
        self.store_held(&all);
    }

    /// Recompute the characters this member runs from `all`, under its lock.
    /// The node is read here too, so a write racing [`Self::set_member`]
    /// cannot store a set computed without it.
    fn store_held(&self, all: &BTreeMap<String, Arc<Written>>) {
        let Some(me) = self.node() else {
            return;
        };
        self.held.store(Arc::new(self.runnable(all, me)));
    }

    /// The characters lent to `me` in `all` that it runs.
    fn runnable(&self, all: &BTreeMap<String, Arc<Written>>, me: u64) -> BTreeSet<u64> {
        let run = all.iter().filter(|(world, _)| self.runs_cast_of(world));
        held_of(run.map(|(_, written)| written.as_ref()), me)
    }

    /// The substrate's version `world` was last read at.
    pub fn followed(&self, world: &str) -> Option<u64> {
        self.followed.lock().unwrap().get(world).copied()
    }

    pub fn set_followed(&self, world: &str, version: u64) {
        self.followed
            .lock()
            .unwrap()
            .insert(world.to_string(), version);
    }

    pub fn pulsed(&self, world: &str) -> Tick {
        self.pulsed.lock().unwrap().get(world).copied().unwrap_or(0)
    }

    pub fn set_pulsed(&self, world: &str, tick: Tick) {
        self.pulsed.lock().unwrap().insert(world.to_string(), tick);
    }

    pub fn waiting(&self, world: &str) -> Option<(u64, u64)> {
        self.waiting.lock().unwrap().get(world).copied()
    }

    pub fn set_waiting(&self, world: &str, on: Option<(u64, u64)>) {
        let mut waiting = self.waiting.lock().unwrap();
        match on {
            Some(on) => waiting.insert(world.to_string(), on),
            None => waiting.remove(world),
        };
    }

    /// The member holding `world`'s lease, as this member was last told.
    pub fn busy(&self, world: &str) -> Option<u64> {
        self.busy.lock().unwrap().get(world).copied()
    }

    pub fn set_busy(&self, world: &str, holder: Option<u64>) {
        let mut busy = self.busy.lock().unwrap();
        match holder {
            Some(h) => busy.insert(world.to_string(), h),
            None => busy.remove(world),
        };
    }

    /// A character handed back, for the authority's next beat to lend on.
    pub fn handed_back(&self, world: &str, npc: u64, lease: NpcLease) {
        self.handed
            .lock()
            .unwrap()
            .entry(world.to_string())
            .or_default()
            .insert(npc, lease);
    }

    /// The characters handed back since the last beat.
    pub fn take_handed(&self, world: &str) -> BTreeMap<u64, NpcLease> {
        self.handed
            .lock()
            .unwrap()
            .remove(world)
            .unwrap_or_default()
    }

    /// Something for a character that runs elsewhere, to go with this beat's
    /// pulse.
    pub fn tell(&self, world: &str, told: Told) {
        self.told
            .lock()
            .unwrap()
            .entry(world.to_string())
            .or_default()
            .push(told);
    }

    pub fn take_told(&self, world: &str) -> Vec<Told> {
        self.told.lock().unwrap().remove(world).unwrap_or_default()
    }

    /// Every world's leases as last written or applied, and which name this
    /// member: the characters it runs — for the moment it joins and learns
    /// its node. Every [`Self::set_written`] recomputes them itself.
    pub fn recompute_held(&self) {
        let all = self.written.lock().unwrap();
        self.store_held(&all);
    }

    /// Whether this member runs character `npc`. A daemon with no cluster
    /// runs them all; one that runs no characters, none but those of the worlds
    /// it keeps the cast of ([`Self::keeps_cast_of`]).
    pub fn runs(&self, npc: u64) -> bool {
        match self.clustered() {
            true => self.held.load().contains(&npc),
            false => self.characters(),
        }
    }

    pub fn end_handing(&self, npc: u64) {
        let mut turns = self.turns.lock().unwrap();
        turns.handing.remove(&npc);
        turns.returning.remove(&npc);
    }

    /// Hold `npc`, running here and asked to move, for its hand-back; `true`
    /// when it is to be handed back now.
    ///
    /// Held at once, so it begins no further turn, and handed back once the
    /// turn in progress is over — once. Holding it first is what lets a
    /// character whose inbox never empties be found between turns at all: it
    /// would otherwise begin its next turn the moment one ended. One sent and
    /// not taken is sent again only once its retry is due at `now`.
    pub fn hand_back_due(&self, npc: u64, now: Instant) -> bool {
        let mut turns = self.turns.lock().unwrap();
        turns.handing.insert(npc);
        if turns.turning.contains_key(&npc) {
            return false;
        }
        let due = match turns.returning.get(&npc) {
            None => true,
            Some(Sending::InFlight) => false,
            Some(Sending::RetryAt(at)) => now >= *at,
        };
        if due {
            turns.returning.insert(npc, Sending::InFlight);
        }
        due
    }

    /// A hand-back of `npc` that was not taken, or not answered in time, at
    /// `now`: it stays held, and is sent again [`HAND_BACK_RETRY`] later. The
    /// hold ends when the lease moves it ([`Self::end_handing`] once it is put
    /// down) or stops asking it to move — never here, because the authority may
    /// have taken a hand-back whose answer was lost, and a turn begun now would
    /// run a character another member already runs.
    pub fn retry_hand_back(&self, npc: u64, now: Instant) {
        self.turns
            .lock()
            .unwrap()
            .returning
            .insert(npc, Sending::RetryAt(now + HAND_BACK_RETRY));
    }

    pub fn handing(&self, npc: u64) -> bool {
        self.turns.lock().unwrap().handing.contains(&npc)
    }

    /// `npc`, lent here, waits at `now` for its last holder's writes; the
    /// first look starts its wait.
    pub fn arriving(&self, npc: u64, now: Instant) {
        self.arriving.lock().unwrap().entry(npc).or_insert(now);
    }

    /// `npc` woke here at `now`: how long it waited for its last holder's
    /// writes, `None` when it waited for none.
    pub fn arrived(&self, npc: u64, now: Instant) -> Option<Duration> {
        self.arriving
            .lock()
            .unwrap()
            .remove(&npc)
            .map(|since| now.duration_since(since))
    }

    /// A turn of `npc`'s began — its mind's or a conversation's; `false` if it
    /// is being handed back and must take none.
    pub fn begin_turn(&self, npc: u64) -> bool {
        let mut turns = self.turns.lock().unwrap();
        if turns.handing.contains(&npc) {
            return false;
        }
        *turns.turning.entry(npc).or_insert(0) += 1;
        true
    }

    /// One of `npc`'s turns ended.
    pub fn end_turn(&self, npc: u64) {
        let mut turns = self.turns.lock().unwrap();
        if let Some(n) = turns.turning.get_mut(&npc) {
            *n -= 1;
            if *n == 0 {
                turns.turning.remove(&npc);
            }
        }
    }

    pub fn turning(&self, npc: u64) -> bool {
        self.turns.lock().unwrap().turning.contains_key(&npc)
    }

    /// Mark the write `key` as on its way; `false` if it already is.
    pub fn begin_sending(&self, key: &str) -> bool {
        self.sending.lock().unwrap().insert(key.to_string())
    }

    pub fn end_sending(&self, key: &str) {
        self.sending.lock().unwrap().remove(key);
    }

    /// Every world given a role, with it.
    pub fn roles(&self) -> BTreeMap<String, Role> {
        self.roles.all()
    }

    /// `world` was taken in from the objects kept before world records.
    pub fn mark_legacy(&self, world: &str) {
        let mut legacy = self.legacy.lock().unwrap();
        legacy.0.insert(world.to_string());
        legacy.1.insert(world.to_string());
    }

    /// Whether `world` was taken in from the old objects this boot: its
    /// characters' places come from their own records, once.
    pub fn from_legacy(&self, world: &str) -> bool {
        self.legacy.lock().unwrap().0.contains(world)
    }

    /// `world`'s records are written: when it was taken in from the old
    /// objects and this is the first time, whether it was the last such world
    /// to be written — the command table's one key goes with the last.
    pub fn legacy_written(&self, world: &str) -> Option<bool> {
        let mut legacy = self.legacy.lock().unwrap();
        legacy.1.remove(world).then(|| legacy.1.is_empty())
    }

    /// The worlds' former ids, as their files name them now.
    pub fn set_formers(&self, formers: BTreeMap<String, Vec<String>>) {
        *self.formers.lock().unwrap() = formers;
    }

    /// The ids world `world` had before it was renamed.
    pub fn formerly_of(&self, world: &str) -> Vec<String> {
        self.formers
            .lock()
            .unwrap()
            .get(world)
            .cloned()
            .unwrap_or_default()
    }

    /// Whether `world` is a former id of a world renamed: never hosted, never
    /// ceased (`docs/world_rename.md` §2–§3).
    pub fn is_former(&self, world: &str) -> bool {
        self.formers
            .lock()
            .unwrap()
            .values()
            .flatten()
            .any(|old| old == world)
    }

    /// `world` was taken in from its former id `old`.
    pub fn mark_renamed(&self, world: &str, old: &str) {
        self.renamed
            .lock()
            .unwrap()
            .insert(world.to_string(), old.to_string());
    }

    /// `world`'s records are written: the former id it was taken in from, the
    /// first time, to be retired.
    pub fn renamed_written(&self, world: &str) -> Option<String> {
        self.renamed.lock().unwrap().remove(world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authority::npc_lease::lend_to_itself;

    /// A daemon with no cluster runs every world and every character; a
    /// member follows each world until its lease says otherwise.
    #[test]
    fn standalone_runs_everything_and_a_member_follows() {
        let alone = Standing::new(false);
        assert!(alone.writes("w1"));
        assert!(alone.runs(42));
        let member = Standing::new(true);
        assert!(!member.writes("w1"));
        assert!(!member.runs(42));
        member.set_role("w1", Role::Disconnected, 5);
        assert!(member.writes("w1"));
        assert_eq!(member.since("w1"), 5);
    }

    /// **A member that runs no characters runs none**, whatever it would run
    /// otherwise.
    #[test]
    fn a_member_without_characters_runs_none() {
        let w = Standing::new(false);
        assert!(w.characters() && w.runs(42));
        w.set_characters(false);
        assert!(!w.runs(42));
    }

    /// **A member that runs no characters hosts worlds only when told to**, and
    /// then stands in for the members that do; one that runs characters hosts
    /// worlds and never stands in.
    #[test]
    fn a_member_hosts_worlds_with_characters_or_when_told() {
        let w = Standing::new(false);
        assert!(w.hosts_worlds() && !w.stands_in());
        w.set_characters(false);
        assert!(!w.hosts_worlds() && !w.stands_in());
        w.set_host_worlds(true);
        assert!(w.hosts_worlds() && w.stands_in());
        assert!(!w.runs(42), "hosting worlds runs no character");
    }

    /// **A member that runs the characters of named worlds alone runs those lent to
    /// it there while it is the world's authority**, and no other world's, whatever
    /// a lease says.
    #[test]
    fn named_worlds_cast_runs_only_under_its_own_authority() {
        let w = Standing::new(true);
        w.set_characters(false);
        w.set_host_worlds(true);
        w.set_characters_of(&["w1".to_string()]);
        let lent = |npc: u64| {
            let leases = lend_to_itself(&[npc], &BTreeMap::new(), 9, &BTreeSet::new(), 1_000);
            Arc::new(Written {
                leases,
                ..Written::default()
            })
        };
        let all = BTreeMap::from([("w1".to_string(), lent(1)), ("w2".to_string(), lent(2))]);
        assert!(w.runnable(&all, 9).is_empty(), "no world is its own yet");
        for world in ["w1", "w2"] {
            w.set_role(world, Role::Authority { epoch: 3 }, 5);
        }
        assert_eq!(w.runnable(&all, 9), BTreeSet::from([1]));
        assert!(w.keeps_cast_of("w1") && !w.keeps_cast_of("w2"));
        assert!(w.stands_in(), "it hosts worlds as before");
        w.set_role("w1", Role::Replica, 6);
        assert!(
            w.runnable(&all, 9).is_empty(),
            "another member lends them now"
        );
    }

    /// The old objects go once each converted world has written its records,
    /// the shared one with the last of them.
    #[test]
    fn a_converted_world_is_retired_once_and_the_last_takes_the_shared_key() {
        let w = Standing::new(false);
        w.mark_legacy("a");
        w.mark_legacy("b");
        assert!(w.from_legacy("a"));
        assert_eq!(w.legacy_written("a"), Some(false));
        assert_eq!(w.legacy_written("a"), None, "once");
        assert_eq!(w.legacy_written("b"), Some(true));
        assert!(w.from_legacy("a"), "still read for its characters' places");
    }

    /// **A world renamed knows its former ids, and its former is retired once
    /// it has written**: the former is never a world of its own; it is handed
    /// back for retiring once, after the first write.
    #[test]
    fn a_renamed_world_retires_its_former_once() {
        let w = Standing::new(false);
        w.set_formers(BTreeMap::from([(
            "moon".to_string(),
            vec!["life".to_string()],
        )]));
        assert_eq!(w.formerly_of("moon"), ["life"]);
        assert!(w.is_former("life"));
        assert!(!w.is_former("moon"));
        w.mark_renamed("moon", "life");
        assert_eq!(w.renamed_written("moon").as_deref(), Some("life"));
        assert_eq!(w.renamed_written("moon"), None, "once");
    }

    /// **A hand-back waits for every turn a character has running** — its
    /// mind's and its conversations' — not for the first to end.
    #[test]
    fn a_hand_back_waits_for_every_running_turn() {
        let w = Standing::new(true);
        assert!(w.begin_turn(1));
        assert!(w.begin_turn(1));
        w.end_turn(1);
        assert!(w.turning(1));
        assert!(!w.hand_back_due(1, Instant::now()));
        w.end_turn(1);
        assert!(!w.turning(1));
        assert!(w.hand_back_due(1, Instant::now()));
        w.end_turn(1);
        assert!(!w.turning(1), "an extra end does not go below none");
    }

    /// A character being handed back takes no turn; one mid-turn is known
    /// to be.
    #[test]
    fn a_character_handed_back_takes_no_turn() {
        let w = Standing::new(true);
        assert!(w.begin_turn(1));
        assert!(w.turning(1));
        w.end_turn(1);
        assert!(w.hand_back_due(1, Instant::now()));
        assert!(w.handing(1));
        assert!(!w.begin_turn(1));
        w.end_handing(1);
        assert!(w.begin_turn(1));
    }

    /// **A character asked to move mid-turn is held, and handed back when the
    /// turn ends, once.** Held at once, it begins no further turn. A hand-back
    /// not taken, or not answered, keeps it held and is sent again; only the
    /// hold's end lets it take a turn.
    #[test]
    fn a_character_asked_to_move_mid_turn_is_held_then_handed_back_once() {
        let w = Standing::new(true);
        let t0 = Instant::now();
        assert!(w.begin_turn(1));
        assert!(!w.hand_back_due(1, t0), "not while its turn is in progress");
        w.end_turn(1);
        assert!(!w.begin_turn(1), "held: it begins no further turn");
        assert!(w.hand_back_due(1, t0), "its turn over, it is handed back");
        assert!(!w.hand_back_due(1, t0), "once, while it is in flight");
        w.retry_hand_back(1, t0);
        assert!(!w.begin_turn(1), "still held while the move is unsettled");
        let soon = t0 + HAND_BACK_RETRY - Duration::from_millis(1);
        assert!(!w.hand_back_due(1, soon), "not sent again before its retry");
        assert!(
            w.hand_back_due(1, t0 + HAND_BACK_RETRY),
            "and sent again then"
        );
        assert!(!w.hand_back_due(1, t0 + HAND_BACK_RETRY), "once more");
        w.end_handing(1);
        assert!(w.begin_turn(1), "the hold ended, it goes on");
    }
}
