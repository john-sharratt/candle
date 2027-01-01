//! NPC leases (`docs/replicated_substrate.md` §9.3): each character runs on one
//! machine, the holder of its lease, which the world's authority lends as a
//! state record, `world/<wid>/npclease/<nid> = { holder, expires_ms, next }`.
//!
//! - It lends by weighted rendezvous over the npcd members (§9.5), from the
//!   start, so losing any one member loses only its share of the cast.
//! - A character that names a machine to run on is lent there while that
//!   machine can take it, whatever rendezvous names ([`preferred`]).
//! - It renews a lease while the holder is in the group.
//! - **A lease is held until it expires *and* its holder comes back.** A
//!   holder that drops out keeps its characters: they are not lent again until
//!   it rejoins, so a character never runs in two places and its memory never
//!   gains two pasts.
//! - When rendezvous names a new holder for a character whose holder is still
//!   here, the lease names it as `next`; the holder hands the character back
//!   at its next turn boundary, and the authority then lends it to `next`,
//!   naming what the old holder wrote — its turns, its journal — for the new
//!   one to have applied before the character wakes there.
//! - A holder in the group that takes no lease runs none of its characters, so
//!   the authority moves each asked to move itself, as that holder's
//!   hand-back would ([`take_back`]).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use cluster::consensus::rendezvous::{owner, Weighted};
use cluster::frame::{MemberInfo, MemberState, Plan};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::world_state::Records;

/// How long a lent lease runs.
pub const NPC_TTL_MS: u64 = 60_000;

/// The record names of a world's NPC leases begin so.
pub const LEASES: &str = "npclease/";

/// One character's lease, as its record holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpcLease {
    /// The member that runs the character, its node in hex; empty when an
    /// admin freed the lease.
    pub holder: String,
    pub expires_ms: u64,
    /// The member rendezvous names now, waiting for the holder to hand the
    /// character back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    /// The writes of every member that handed the character back, one per
    /// origin, its latest, in origin order: the holder applies them all before
    /// it runs the character (`docs/static_placement.md` §5.3). A hand-back
    /// adds to what the lease already waits for and never replaces it: the
    /// member handing back may never have run the character, or may have
    /// applied its last holder's writes without the next holder having them
    /// yet. Empty for a character never handed back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub waits: Vec<After>,
}

impl NpcLease {
    /// Whether a member that has applied each origin's records through
    /// `applied(origin)` holds everything the character's holders wrote: it
    /// may run the character.
    pub fn ready(&self, applied: impl Fn(u64) -> u64) -> bool {
        self.waits.iter().all(|a| applied(a.origin) >= a.through)
    }
}

/// A member's own records, through an `oseq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct After {
    pub origin: u64,
    pub through: u64,
}

/// Every character's lease in a world's `records`.
pub fn leases_of(records: &Records) -> BTreeMap<u64, NpcLease> {
    records
        .iter()
        .filter_map(|(name, v)| {
            let nid = name.strip_prefix(LEASES)?.parse::<u64>().ok()?;
            Some((nid, serde_json::from_value(v.clone()).ok()?))
        })
        .collect()
}

/// `records` with their leases replaced by `leases`.
pub fn with_leases(records: &mut Records, leases: &BTreeMap<u64, NpcLease>) {
    records.retain(|name, _| !name.starts_with(LEASES));
    for (nid, lease) in leases {
        let value: Value = serde_json::to_value(lease).expect("a lease always encodes");
        records.insert(lease_entity(*nid), value);
    }
}

/// The characters whose lease names `node` as holder.
pub fn held_by(leases: &BTreeMap<u64, NpcLease>, node: u64) -> BTreeSet<u64> {
    let me = hex(node);
    leases
        .iter()
        .filter(|(_, l)| l.holder == me)
        .map(|(nid, _)| *nid)
        .collect()
}

pub fn hex(node: u64) -> String {
    format!("{node:016x}")
}

pub fn node_of(hex: &str) -> Option<u64> {
    u64::from_str_radix(hex, 16).ok()
}

/// The record name of `nid`'s lease under its world.
pub fn lease_entity(nid: u64) -> String {
    format!("{LEASES}{nid}")
}

/// The member rendezvous lends `nid` to among `members`.
pub fn lent_to(nid: u64, members: &[Weighted]) -> Option<u64> {
    owner(nid.to_string().as_bytes(), members)
}

/// `ready` weighted as the gateway's plan lends characters
/// (`docs/cooperative_admission.md` §4.4): each member by the weight the plan
/// names for it, and nothing for one it does not name — a member the plan has
/// not yet seen is not yet fit to host. With no plan, as they stand: the power
/// each was admitted at, as worlds are weighed.
pub fn by_plan(ready: Vec<Weighted>, plan: Option<&Plan>) -> Vec<Weighted> {
    let Some(plan) = plan else {
        return ready;
    };
    ready
        .into_iter()
        .map(|m| Weighted {
            node: m.node,
            weight: f64::from(plan.weight_of(m.node).unwrap_or(0)),
        })
        .collect()
}

/// Which member each character that names a machine is lent to, of those in
/// `machines`: the member of that host name, whatever its case, that is ready
/// and takes leases. A character whose machine is not among them now is left
/// out, and rendezvous names where it goes.
///
/// **By the group's weight, not the plan's.** The plan weighs a member nothing
/// while its card is busy, and a character told to run there is not moved off
/// for that: it would change machines every time somebody held a conversation.
pub fn preferred<'a>(
    machines: impl IntoIterator<Item = (u64, &'a str)>,
    group: &[MemberInfo],
) -> BTreeMap<u64, u64> {
    machines
        .into_iter()
        .filter_map(|(nid, machine)| {
            let member = group.iter().find(|m| {
                m.state == MemberState::Ready
                    && m.weight > 0
                    && m.host.eq_ignore_ascii_case(machine)
            })?;
            Some((nid, member.node))
        })
        .collect()
}

/// A lease `lend` changed: a character lent for the first time, moved, or
/// asked to move at its next turn boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moved {
    pub nid: u64,
    /// Its holder before, empty for one never lent.
    pub from: String,
    pub holder: String,
    /// The member it is to move to once its holder hands it back.
    pub next: Option<String>,
}

/// Every lease in `lent` whose holder or next holder differs from `current`.
pub fn moves(current: &BTreeMap<u64, NpcLease>, lent: &BTreeMap<u64, NpcLease>) -> Vec<Moved> {
    lent.iter()
        .filter_map(|(nid, l)| {
            let before = current.get(nid);
            let same = before.is_some_and(|b| b.holder == l.holder && b.next == l.next);
            (!same).then(|| Moved {
                nid: *nid,
                from: before.map(|b| b.holder.clone()).unwrap_or_default(),
                holder: l.holder.clone(),
                next: l.next.clone(),
            })
        })
        .collect()
}

/// The leases the authority holds the cast to now: for each character of the
/// world in `cast`, its lease from `current` renewed, moved or lent; a
/// character no longer in the cast has none. `preferred` names the member a
/// character is to run on, before rendezvous ([`preferred`]), and `joined` are
/// the members in the group now.
///
/// **A move, once asked, completes** (`docs/static_placement.md` §5.5): a
/// lease's `next` stands until the holder hands the character back, whatever
/// rendezvous names meanwhile — the holder again, or a third member — and is
/// withdrawn only when `next` itself can no longer host (gone from the group,
/// or weighed nothing). On 2026-11-02 a member flipping in and out of lag set
/// and cleared Umbra's `next` every minute or two, and it ran nowhere.
pub fn lend(
    cast: &[u64],
    current: &BTreeMap<u64, NpcLease>,
    members: &[Weighted],
    preferred: &BTreeMap<u64, u64>,
    joined: &BTreeSet<u64>,
    now_ms: u64,
) -> BTreeMap<u64, NpcLease> {
    let mut out = BTreeMap::new();
    for &nid in cast {
        let own = preferred.get(&nid).copied();
        let Some(want) = own.or_else(|| lent_to(nid, members)) else {
            if let Some(l) = current.get(&nid) {
                out.insert(nid, l.clone());
            }
            continue;
        };
        let lease = match current.get(&nid) {
            // Never lent, or freed by an admin: lend it.
            None => fresh(want, now_ms),
            Some(l) if l.holder.is_empty() => fresh(want, now_ms),
            Some(l) => {
                let holder = node_of(&l.holder);
                // A move already asked stands while its next holder can host.
                let asked = l
                    .next
                    .as_deref()
                    .and_then(node_of)
                    .filter(|n| joined.contains(n) && (own == Some(*n) || hosts(members, *n)));
                match holder {
                    // Away: held as it stands, not renewed, not lent again.
                    Some(h) if !joined.contains(&h) => l.clone(),
                    // Here, and where rendezvous wants it, with no move asked
                    // that can still be made: renewed while it has less than
                    // half its term left, and a move whose next holder can no
                    // longer host is withdrawn.
                    Some(h) if h == want && asked.is_none() => {
                        if l.expires_ms.saturating_sub(now_ms) < NPC_TTL_MS / 2 || l.next.is_some()
                        {
                            NpcLease {
                                waits: l.waits.clone(),
                                ..fresh(want, now_ms)
                            }
                        } else {
                            l.clone()
                        }
                    }
                    // Here, and moving — to the next holder already asked, or
                    // to where rendezvous wants it now: renewed, with the next
                    // holder named, until the holder hands it back.
                    Some(_) => NpcLease {
                        holder: l.holder.clone(),
                        expires_ms: if l.expires_ms.saturating_sub(now_ms) < NPC_TTL_MS / 2 {
                            now_ms + NPC_TTL_MS
                        } else {
                            l.expires_ms
                        },
                        next: Some(hex(asked.unwrap_or(want))),
                        waits: l.waits.clone(),
                    },
                    None => fresh(want, now_ms),
                }
            }
        };
        out.insert(nid, lease);
    }
    out
}

/// The leases of a world whose cast its authority, `me`, runs itself and lends to
/// nobody (`Standing::keeps_cast_of`): [`lend`] with no other member to lend to. A
/// character held by a member that is away waits for it as ever, and one held by
/// another that is here comes once it is handed back.
pub fn lend_to_itself(
    cast: &[u64],
    current: &BTreeMap<u64, NpcLease>,
    me: u64,
    joined: &BTreeSet<u64>,
    now_ms: u64,
) -> BTreeMap<u64, NpcLease> {
    let alone = [Weighted {
        node: me,
        weight: 1.0,
    }];
    lend(cast, current, &alone, &BTreeMap::new(), joined, now_ms)
}

/// Keep each character in `suspended` where it is: its lease's move, if one
/// is asked, is withdrawn, and it is renewed where it runs as `lend` renews
/// it. A suspended character takes no turn, so it holds the member nothing to
/// move it for — and every move is a hand-back and a wake on the next member,
/// which must hold it as still as this one does.
pub fn hold_still(leases: &mut BTreeMap<u64, NpcLease>, suspended: &HashSet<u64>) {
    for (nid, lease) in leases.iter_mut() {
        if suspended.contains(nid) {
            lease.next = None;
        }
    }
}

/// Whether `node` is among `members` with a weight: one the plan lends to.
fn hosts(members: &[Weighted], node: u64) -> bool {
    members.iter().any(|m| m.node == node && m.weight > 0.0)
}

fn fresh(holder: u64, now_ms: u64) -> NpcLease {
    NpcLease {
        holder: hex(holder),
        expires_ms: now_ms + NPC_TTL_MS,
        next: None,
        waits: Vec::new(),
    }
}

/// The holder `from` handed `nid` back, its own writes reaching `through`: the
/// lease goes to its `next`, who waits for them **and for everything the lease
/// already waited for** — each origin's latest. A holder that applied its last
/// holder's writes but never woke the character, or one that never caught up
/// at all, says nothing of those writes by its own, so they stay owed; the
/// next holder wakes the character only once it holds every one. The list
/// holds at most one entry per member. `None` when `from` is not its holder or
/// no move was asked.
pub fn hand_back(current: &NpcLease, from: u64, through: u64, now_ms: u64) -> Option<NpcLease> {
    if node_of(&current.holder) != Some(from) {
        return None;
    }
    let next = node_of(current.next.as_deref()?)?;
    let mut latest: BTreeMap<u64, u64> = BTreeMap::new();
    for a in current.waits.iter().chain([&After {
        origin: from,
        through,
    }]) {
        let at = latest.entry(a.origin).or_default();
        *at = (*at).max(a.through);
    }
    Some(NpcLease {
        waits: latest
            .into_iter()
            .map(|(origin, through)| After { origin, through })
            .collect(),
        ..fresh(next, now_ms)
    })
}

/// Move each lease in `leases` that is asked to move and whose holder is in
/// the group but takes no lease — `takes_none` names each such member with its
/// own high water — to its `next`, as that holder's hand-back would, waiting
/// for everything it wrote. Returns the characters moved.
///
/// **A member that takes no lease runs no character**: whatever its leases
/// say, it puts each down (`Runtime::reconcile_cast`), so there is no turn to
/// wait for and nothing running to be run twice. Waiting on its own hand-back
/// waited on its copy of the world's records showing it the move, and nothing
/// ran the character for as long as it did not: on 2026-11-11 BlackWorld,
/// configured `characters: false`, held six characters WhiteWorld's authority
/// had asked to move, Zen among them, and handed none back. A holder that takes
/// leases is left to hand back at its turn boundary, and one away keeps its
/// characters until it returns (`lend`).
pub fn take_back(
    leases: &mut BTreeMap<u64, NpcLease>,
    takes_none: &BTreeMap<u64, u64>,
    now_ms: u64,
) -> Vec<u64> {
    let mut moved = Vec::new();
    for (nid, lease) in leases.iter_mut() {
        let Some(holder) = node_of(&lease.holder) else {
            continue;
        };
        let Some(&through) = takes_none.get(&holder) else {
            continue;
        };
        if let Some(handed) = hand_back(lease, holder, through, now_ms) {
            *lease = handed;
            moved.push(*nid);
        }
    }
    moved
}

/// An admin's release: the lease names nobody, and the authority lends it
/// again on its next beat.
pub fn released() -> NpcLease {
    NpcLease {
        holder: String::new(),
        expires_ms: 0,
        next: None,
        waits: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use cluster::frame::BuildId;

    use super::*;

    fn w(origin: u64, through: u64) -> After {
        After { origin, through }
    }

    fn members(nodes: &[u64]) -> Vec<Weighted> {
        nodes
            .iter()
            .map(|&node| Weighted { node, weight: 1.0 })
            .collect()
    }

    fn joined(nodes: &[u64]) -> BTreeSet<u64> {
        nodes.iter().copied().collect()
    }

    const NOW: u64 = 1_000_000;

    /// A cast is lent across the members by rendezvous, every character to
    /// exactly one, from the start.
    #[test]
    fn a_cast_is_spread_by_rendezvous() {
        let cast: Vec<u64> = (1..=40).collect();
        let ms = members(&[1, 2, 3]);
        let leases = lend(
            &cast,
            &BTreeMap::new(),
            &ms,
            &BTreeMap::new(),
            &joined(&[1, 2, 3]),
            NOW,
        );
        assert_eq!(leases.len(), 40);
        let holders: BTreeSet<&str> = leases.values().map(|l| l.holder.as_str()).collect();
        assert_eq!(holders.len(), 3, "every member holds some");
        for (nid, l) in &leases {
            assert_eq!(node_of(&l.holder), lent_to(*nid, &ms));
            assert_eq!(l.expires_ms, NOW + NPC_TTL_MS);
        }
    }

    /// **An authority that keeps a cast lends all of it to itself**: one held by
    /// another member here is asked back, one held by a member away waits, and its
    /// own are never moved, though the group counts it as taking no lease.
    #[test]
    fn a_kept_cast_is_lent_to_its_authority_alone() {
        let (me, other, away) = (1, 2, 3);
        let current = BTreeMap::from([(8, fresh(other, NOW)), (9, fresh(away, NOW))]);
        let here = joined(&[me, other]);
        let mut lent = lend_to_itself(&[7, 8, 9], &current, me, &here, NOW);
        assert_eq!(lent[&7].holder, hex(me));
        assert_eq!(lent[&8].holder, hex(other));
        assert_eq!(lent[&8].next, Some(hex(me)));
        assert_eq!(lent[&9], current[&9]);
        let takes_none = BTreeMap::from([(me, 40)]);
        assert!(take_back(&mut lent, &takes_none, NOW).is_empty());
        let back = hand_back(&lent[&8], other, 5, NOW).unwrap();
        assert_eq!(back.holder, hex(me));
    }

    /// Renewed only past half its term; a lease of a member that dropped out
    /// is held as it stands — not renewed, not lent elsewhere.
    #[test]
    fn a_lease_is_renewed_while_its_holder_is_here_and_kept_while_away() {
        let ms = members(&[1, 2]);
        let nid = (1..).find(|n| lent_to(*n, &ms) == Some(1)).unwrap();
        let first = lend(
            &[nid],
            &BTreeMap::new(),
            &ms,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW,
        );
        let early = lend(
            &[nid],
            &first,
            &ms,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 10_000,
        );
        assert_eq!(early, first, "plenty of term left");
        let late = lend(
            &[nid],
            &first,
            &ms,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 40_000,
        );
        assert_eq!(late[&nid].expires_ms, NOW + 40_000 + NPC_TTL_MS);

        // Member 1 drops out; rendezvous over the rest would name 2, but the
        // lease waits for 1.
        let away = lend(
            &[nid],
            &first,
            &members(&[2]),
            &BTreeMap::new(),
            &joined(&[2]),
            NOW + 90_000,
        );
        assert_eq!(away, first);
    }

    /// Rendezvous moving a character marks the lease with its next holder;
    /// the holder handing it back moves it; anyone else cannot.
    #[test]
    fn a_move_waits_for_the_holder_to_hand_back() {
        let before = members(&[1]);
        let after = members(&[1, 2]);
        let nid = (1..).find(|n| lent_to(*n, &after) == Some(2)).unwrap();
        let held = lend(
            &[nid],
            &BTreeMap::new(),
            &before,
            &BTreeMap::new(),
            &joined(&[1]),
            NOW,
        );
        assert_eq!(held[&nid].holder, hex(1));
        let moving = lend(
            &[nid],
            &held,
            &after,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 1_000,
        );
        assert_eq!(moving[&nid].holder, hex(1), "still running where it is");
        assert_eq!(moving[&nid].next.as_deref(), Some(hex(2).as_str()));
        assert_eq!(hand_back(&moving[&nid], 2, 9, NOW), None, "not its holder");
        let moved = hand_back(&moving[&nid], 1, 40, NOW + 2_000).unwrap();
        assert_eq!(moved.holder, hex(2));
        assert_eq!(moved.next, None);
        assert_eq!(
            moved.waits,
            vec![w(1, 40)],
            "the new holder waits for what the old one wrote"
        );
        // Renewed by its new holder, it still names what to wait for.
        let mut current = BTreeMap::new();
        current.insert(nid, moved.clone());
        let renewed = lend(
            &[nid],
            &current,
            &after,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 50_000,
        );
        assert_eq!(renewed[&nid].waits, moved.waits);
    }

    /// **A hand-back adds to what the lease waits for, never replaces it.** A
    /// hands N to B naming its writes through 900. B has applied them, but has
    /// not woken N, when a move to C is asked; B hands N back with its own
    /// writes through 55. C must wait for both: B's 55 and A's 900. Moved on
    /// again by C, through 70, D waits for all three origins — and a later
    /// hand-back from an origin already named keeps only its latest.
    #[test]
    fn a_hand_back_keeps_every_earlier_wait() {
        let (a, b, c, d) = (1, 2, 3, 4);
        let at_b = NpcLease {
            holder: hex(b),
            expires_ms: NOW + NPC_TTL_MS,
            next: Some(hex(c)),
            waits: vec![w(a, 900)],
        };
        let at_c = hand_back(&at_b, b, 55, NOW).unwrap();
        assert_eq!(at_c.holder, hex(c));
        assert_eq!(
            at_c.waits,
            vec![w(a, 900), w(b, 55)],
            "B's own writes, and A's 900 still owed"
        );
        let applied_b_only = |o: u64| if o == b { 55 } else { 0 };
        assert!(!at_c.ready(applied_b_only), "C has B's writes, not A's");
        let applied_both = |o: u64| if o == a { 900 } else { 55 };
        assert!(at_c.ready(applied_both));

        let at_d = hand_back(
            &NpcLease {
                next: Some(hex(d)),
                ..at_c.clone()
            },
            c,
            70,
            NOW,
        )
        .unwrap();
        assert_eq!(at_d.waits, vec![w(a, 900), w(b, 55), w(c, 70)]);

        // D hands it on to A, and B is named again, through 80, by a lease
        // that carried it twice: one wait per origin, its latest.
        let back_to_a = hand_back(
            &NpcLease {
                next: Some(hex(a)),
                waits: [at_d.waits.clone(), vec![w(b, 80)]].concat(),
                ..at_d.clone()
            },
            d,
            10,
            NOW,
        )
        .unwrap();
        assert_eq!(
            back_to_a.waits,
            vec![w(a, 900), w(b, 80), w(c, 70), w(d, 10)]
        );
    }

    /// **A suspended character is not moved**: the move rendezvous asks for it
    /// is withdrawn, its holder kept, and a character not suspended moves as
    /// asked.
    #[test]
    fn a_suspended_character_is_held_where_it_is() {
        let before = members(&[1]);
        let after = members(&[1, 2]);
        let moving: Vec<u64> = (1..)
            .filter(|n| lent_to(*n, &after) == Some(2))
            .take(2)
            .collect();
        let held = lend(
            &moving,
            &BTreeMap::new(),
            &before,
            &BTreeMap::new(),
            &joined(&[1]),
            NOW,
        );
        let mut lent = lend(
            &moving,
            &held,
            &after,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 1_000,
        );
        hold_still(&mut lent, &HashSet::from([moving[0]]));
        assert_eq!(lent[&moving[0]].holder, hex(1));
        assert_eq!(lent[&moving[0]].next, None, "suspended: kept where it is");
        assert_eq!(lent[&moving[1]].next.as_deref(), Some(hex(2).as_str()));
    }

    /// **A move, once asked, completes** (`docs/static_placement.md` §5.5):
    /// rendezvous naming the holder again, or a third member, leaves the next
    /// holder asked; only a next holder that can no longer host — gone from the
    /// group, or weighed nothing — withdraws the move, and the holder keeps the
    /// character.
    #[test]
    fn a_move_asked_stands_until_its_next_holder_cannot_host() {
        let both = members(&[1, 2]);
        let nid = (1..).find(|n| lent_to(*n, &both) == Some(2)).unwrap();
        let held = lend(
            &[nid],
            &BTreeMap::new(),
            &members(&[1]),
            &BTreeMap::new(),
            &joined(&[1]),
            NOW,
        );
        let moving = lend(
            &[nid],
            &held,
            &both,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 1_000,
        );
        assert_eq!(moving[&nid].next.as_deref(), Some(hex(2).as_str()));

        // The plan flips back to the holder: the move stands.
        let back = (1..)
            .map(|w| {
                vec![
                    Weighted {
                        node: 1,
                        weight: f64::from(w),
                    },
                    Weighted {
                        node: 2,
                        weight: 1.0,
                    },
                ]
            })
            .find(|ms| lent_to(nid, ms) == Some(1))
            .unwrap();
        let still = lend(
            &[nid],
            &moving,
            &back,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 2_000,
        );
        assert_eq!(still[&nid].holder, hex(1));
        assert_eq!(
            still[&nid].next.as_deref(),
            Some(hex(2).as_str()),
            "the holder named again: the move stands"
        );

        // A third member named: the move asked still stands.
        let three = members(&[1, 2, 3]);
        let third = lend(
            &[nid],
            &moving,
            &three,
            &BTreeMap::new(),
            &joined(&[1, 2, 3]),
            NOW + 3_000,
        );
        assert_eq!(third[&nid].next.as_deref(), Some(hex(2).as_str()));

        // The next holder weighed nothing: withdrawn, renewed where it is.
        let unweighed = vec![
            Weighted {
                node: 1,
                weight: 1.0,
            },
            Weighted {
                node: 2,
                weight: 0.0,
            },
        ];
        let withdrawn = lend(
            &[nid],
            &moving,
            &unweighed,
            &BTreeMap::new(),
            &joined(&[1, 2]),
            NOW + 4_000,
        );
        assert_eq!(withdrawn[&nid].holder, hex(1));
        assert_eq!(withdrawn[&nid].next, None, "its next holder cannot host");

        // The next holder gone from the group: withdrawn too.
        let gone = lend(
            &[nid],
            &moving,
            &members(&[1]),
            &BTreeMap::new(),
            &joined(&[1]),
            NOW + 5_000,
        );
        assert_eq!(gone[&nid].next, None);
    }

    fn member(node: u64, host: &str, weight: u32, state: MemberState) -> MemberInfo {
        MemberInfo {
            node,
            host: host.to_string(),
            app: "npcd".to_string(),
            build: BuildId {
                count: 1,
                hash: String::new(),
                local: String::new(),
            },
            weight,
            state,
            high_water: 0,
        }
    }

    /// **A machine's name finds the member that can take the character**: in
    /// any case, ready, and taking leases. Any other leaves the character to
    /// rendezvous.
    #[test]
    fn a_machine_s_name_finds_the_member_that_can_take_the_character() {
        let group = [
            member(1, "BlackWorld", 734, MemberState::Ready),
            member(2, "WhiteWorld", 245, MemberState::Loading),
            member(3, "AlienWorld", 0, MemberState::Ready),
        ];
        let named = [
            (7, "blackworld"),
            (8, "WhiteWorld"),
            (9, "AlienWorld"),
            (10, "Elsewhere"),
        ];
        assert_eq!(
            preferred(named, &group),
            BTreeMap::from([(7, 1)]),
            "one loading, one taking no lease and one unknown are left out"
        );
    }

    /// **A character runs on the machine it names**, whatever rendezvous says:
    /// lent there at first, moved there when held elsewhere, and kept there
    /// while the plan weighs that member nothing. With that machine unable to
    /// take it, rendezvous names where it goes, and it returns after.
    #[test]
    fn a_character_runs_on_the_machine_it_names() {
        let both = members(&[1, 2]);
        let here = joined(&[1, 2]);
        let nid = (1..).find(|n| lent_to(*n, &both) == Some(2)).unwrap();
        let on_1 = BTreeMap::from([(nid, 1)]);
        let none = BTreeMap::new();

        let first = lend(&[nid], &BTreeMap::new(), &both, &on_1, &here, NOW);
        assert_eq!(first[&nid].holder, hex(1));

        // Its card is busy: the plan weighs it nothing, and nothing moves.
        let busy = vec![
            Weighted {
                node: 1,
                weight: 0.0,
            },
            Weighted {
                node: 2,
                weight: 1.0,
            },
        ];
        let kept = lend(&[nid], &first, &busy, &on_1, &here, NOW + 1_000);
        assert_eq!(kept, first);

        // Its machine cannot take it: it is asked to go where rendezvous says.
        let away = lend(&[nid], &first, &members(&[2]), &none, &here, NOW + 2_000);
        assert_eq!(away[&nid].next.as_deref(), Some(hex(2).as_str()));
        let moved = hand_back(&away[&nid], 1, 9, NOW + 3_000).unwrap();
        let at_2 = BTreeMap::from([(nid, moved)]);

        // Its machine is back: it is asked to return, and the move stands
        // though the plan weighs that machine nothing.
        let back = lend(&[nid], &at_2, &both, &on_1, &here, NOW + 4_000);
        assert_eq!(back[&nid].holder, hex(2), "until it is handed back");
        assert_eq!(back[&nid].next.as_deref(), Some(hex(1).as_str()));
        let still = lend(&[nid], &back, &busy, &on_1, &here, NOW + 5_000);
        assert_eq!(still[&nid].next.as_deref(), Some(hex(1).as_str()));
    }

    /// **Characters are lent by the plan's weights** (§4.4 of
    /// `docs/cooperative_admission.md`): a member the plan gives nothing, or
    /// does not name, is lent nothing, so its share moves to the others; with
    /// no plan, by the admitted powers.
    #[test]
    fn characters_are_lent_by_the_plan() {
        let ready = vec![
            Weighted {
                node: 1,
                weight: 300.0,
            },
            Weighted {
                node: 2,
                weight: 140.0,
            },
            Weighted {
                node: 3,
                weight: 50.0,
            },
        ];
        assert_eq!(by_plan(ready.clone(), None), ready, "no plan yet");
        let plan = Plan {
            epoch: 4,
            weights: vec![(1, 0), (2, 140)],
        };
        let lent = by_plan(ready, Some(&plan));
        assert_eq!(
            lent.iter().map(|w| (w.node, w.weight)).collect::<Vec<_>>(),
            vec![(1, 0.0), (2, 140.0), (3, 0.0)]
        );
        let cast: Vec<u64> = (1..=40).collect();
        let leases = lend(
            &cast,
            &BTreeMap::new(),
            &lent,
            &BTreeMap::new(),
            &joined(&[1, 2, 3]),
            NOW,
        );
        assert!(
            leases.values().all(|l| node_of(&l.holder) == Some(2)),
            "only the member the plan lends by holds any"
        );
    }

    /// **What `lend` changed is listed**: a character lent for the first time,
    /// one asked to move at its next boundary, and nothing for a lease renewed
    /// in place.
    #[test]
    fn what_lend_changed_is_listed() {
        let mut current = BTreeMap::new();
        current.insert(7, fresh(1, NOW));
        current.insert(8, fresh(1, NOW));
        let mut lent = current.clone();
        lent.insert(
            8,
            NpcLease {
                next: Some(hex(2)),
                ..fresh(1, NOW + 40_000)
            },
        );
        lent.insert(9, fresh(2, NOW));
        lent.insert(7, fresh(1, NOW + 40_000));
        assert_eq!(
            moves(&current, &lent),
            vec![
                Moved {
                    nid: 8,
                    from: hex(1),
                    holder: hex(1),
                    next: Some(hex(2)),
                },
                Moved {
                    nid: 9,
                    from: String::new(),
                    holder: hex(2),
                    next: None,
                },
            ]
        );
    }

    /// **A lease held by a member that takes no lease is moved without its
    /// hand-back.** Member 1 takes none and has written through 40; member 3
    /// takes leases. Asked to move to 2, 1's character goes there at once,
    /// waiting for 1's writes and every wait the lease already named; 3's
    /// waits for 3's own hand-back; 1's character with no move asked — held
    /// still, or with nowhere to go — stays; a member away is not named.
    #[test]
    fn a_lease_held_by_a_member_that_takes_none_moves_without_its_hand_back() {
        let asked = |holder: u64| NpcLease {
            holder: hex(holder),
            expires_ms: NOW + NPC_TTL_MS,
            next: Some(hex(2)),
            waits: vec![w(5, 9)],
        };
        let mut leases = BTreeMap::new();
        leases.insert(7, asked(1));
        leases.insert(8, asked(3));
        leases.insert(9, fresh(1, NOW));
        let before = leases.clone();
        let takes_none = BTreeMap::from([(1, 40)]);

        let moved = take_back(&mut leases, &takes_none, NOW + 1_000);
        assert_eq!(moved, vec![7]);
        assert_eq!(
            leases[&7],
            NpcLease {
                holder: hex(2),
                expires_ms: NOW + 1_000 + NPC_TTL_MS,
                next: None,
                waits: vec![w(1, 40), w(5, 9)],
            }
        );
        assert_eq!(leases[&8], before[&8], "a leaseholder hands back itself");
        assert_eq!(leases[&9], before[&9], "no move asked");
        assert!(
            take_back(&mut leases.clone(), &BTreeMap::new(), NOW).is_empty(),
            "no member that takes none in the group"
        );
    }

    /// An admin's release is lent again at once; a character gone from the
    /// cast has no lease.
    #[test]
    fn a_released_lease_is_lent_again_and_a_gone_character_has_none() {
        let ms = members(&[1, 2]);
        let mut current = BTreeMap::new();
        current.insert(7, released());
        current.insert(8, released());
        let leases = lend(&[7], &current, &ms, &BTreeMap::new(), &joined(&[1, 2]), NOW);
        assert_eq!(node_of(&leases[&7].holder), lent_to(7, &ms));
        assert!(!leases.contains_key(&8));
    }

    #[test]
    fn a_lease_record_is_its_holder_term_and_next() {
        let l = NpcLease {
            holder: hex(1),
            expires_ms: 5,
            next: None,
            waits: Vec::new(),
        };
        assert_eq!(
            serde_json::to_value(&l).unwrap(),
            serde_json::json!({"holder": "0000000000000001", "expires_ms": 5})
        );
        let waiting = NpcLease {
            next: Some(hex(2)),
            waits: vec![w(1, 9), w(3, 4)],
            ..l
        };
        let wire = serde_json::json!({"holder": "0000000000000001", "expires_ms": 5,
            "next": "0000000000000002",
            "waits": [{"origin": 1, "through": 9}, {"origin": 3, "through": 4}]});
        assert_eq!(serde_json::to_value(&waiting).unwrap(), wire);
        assert_eq!(serde_json::from_value::<NpcLease>(wire).unwrap(), waiting);
        assert_eq!(lease_entity(42), "npclease/42");
    }

    /// A world's records carry its leases; reading them back, replacing them
    /// and asking which a member holds.
    #[test]
    fn leases_live_in_the_world_s_records() {
        let mut records = Records::new();
        records.insert("sim/meta".into(), serde_json::json!({}));
        let mut leases = BTreeMap::new();
        leases.insert(7, fresh(1, NOW));
        leases.insert(8, fresh(2, NOW));
        with_leases(&mut records, &leases);
        assert_eq!(leases_of(&records), leases);
        assert_eq!(held_by(&leases, 1), BTreeSet::from([7]));
        leases.remove(&8);
        with_leases(&mut records, &leases);
        assert!(!records.contains_key("npclease/8"));
        assert!(
            records.contains_key("sim/meta"),
            "the world's own records stay"
        );
    }
}
