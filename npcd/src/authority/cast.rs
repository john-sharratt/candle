//! The characters this member runs, kept to its NPC leases
//! (`docs/replicated_substrate.md` §9.3): each one lent here is woken — once
//! what its last holder wrote has been applied — each lent elsewhere is put
//! down, and each whose lease names a next holder is handed back at its next
//! turn boundary.
//!
//! Every member hosts every world and embodies every character in it, so each
//! world's copy here has every body; what differs is which minds think here.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::time::timeout;

use cluster::consensus::rendezvous::Weighted;
use cluster::frame::MemberState;

use super::npc_lease::{by_plan, hex, preferred};
use super::ops::{OpReply, WorldOp};
use crate::engine::environment;
use crate::engine::event::{EventKind, Salience};
use crate::engine::runtime::Runtime;
use crate::engine::tick::Pace;
use crate::world_state::place_of;

/// How long a hand-back waits for the world's authority to answer before it is
/// sent again. A request to a gateway carries no deadline of its own, and one
/// whose answer never comes would otherwise hold its character for good.
const HAND_BACK_DEADLINE: Duration = Duration::from_secs(30);

impl Runtime {
    /// The npcd members ready now, weighted as rendezvous weighs them, and
    /// every member in the group (§9.5).
    pub(crate) fn npcd_members(&self) -> (Vec<Weighted>, BTreeSet<u64>) {
        let Some(member) = self.standing.member() else {
            return (Vec::new(), BTreeSet::new());
        };
        let group = member.group();
        let ready = group
            .iter()
            .filter(|m| m.state == MemberState::Ready)
            .map(|m| Weighted {
                node: m.node,
                weight: m.weight as f64,
            })
            .collect();
        let joined = group.iter().map(|m| m.node).collect();
        (ready, joined)
    }

    /// The npcd members in the group that take no lease, each with its own
    /// high water: listed at weight 0 in `MEMBERS`, which a leaseholder never
    /// is (§9.5). The group's weight, not the plan's — the plan weighs a
    /// leaseholder 0 while its card is busy, and that member still runs the
    /// characters it holds.
    pub(crate) fn lease_free_members(&self) -> BTreeMap<u64, u64> {
        let Some(member) = self.standing.member() else {
            return BTreeMap::new();
        };
        member
            .group()
            .into_iter()
            .filter(|m| m.weight == 0)
            .map(|m| (m.node, m.high_water))
            .collect()
    }

    /// The npcd members characters are lent among: [`Self::npcd_members`]
    /// weighted by the gateway's plan (`docs/cooperative_admission.md` §4.4),
    /// or as they stand before any plan. Worlds keep the admitted powers.
    pub(crate) fn lending_members(&self) -> (Vec<Weighted>, BTreeSet<u64>) {
        let (ready, joined) = self.npcd_members();
        let plan = self.standing.member().and_then(|m| m.plan());
        (by_plan(ready, plan.as_ref()), joined)
    }

    /// The member each character that names a machine is to run on now
    /// (§9.5): only those whose machine is ready to take it.
    pub(crate) fn preferred_members(&self) -> BTreeMap<u64, u64> {
        let (Some(member), Some(npcs)) = (self.standing.member(), self.npcs()) else {
            return BTreeMap::new();
        };
        preferred(npcs.view().machines(), &member.group())
    }

    /// Take in characters created, changed or deleted on other members. The
    /// cast replicates as records; every member embodies every character of
    /// the worlds it hosts, in its own copy of the world, so each world's
    /// authority can lend it and each member can see it. A character suspended
    /// or resumed elsewhere is held or let go here as its record arrives.
    pub(crate) async fn follow_cast(self: &Arc<Self>) {
        let Some(npcs) = self.npcs() else {
            return;
        };
        let changed = npcs.refresh();
        // Every pass, not only one that took records in: the scheduler's copy
        // of the cast's suspensions is brought to the records whatever left it
        // behind, and a pass in agreement changes nothing.
        self.follow_suspended();
        let cast = npcs.view();
        for npc in changed {
            let living = cast.is_living(npc);
            if !living {
                if self.bodies.bound(npc).is_some() {
                    self.forget_character(npc);
                }
                continue;
            }
            if self.bodies.bound(npc).is_some() {
                continue;
            }
            let Some(p) = self.persona_of_async(npc).await else {
                continue;
            };
            let remembered = place_of(
                &self.standing.written(&p.world_id).records,
                &Runtime::body_id(npc),
            );
            match self.embody_in_world(
                npc,
                &p.world_id,
                p.kind(),
                &p.name,
                remembered.as_deref(),
                0,
            ) {
                Ok(true) => {
                    tracing::info!(npc, world = %p.world_id, "a character made elsewhere is embodied here")
                }
                Ok(false) => {}
                Err(e) => tracing::error!(npc, "no body in `{}` — {e:#}", p.world_id),
            }
        }
    }

    /// Wake each of `world`'s characters lent here and put down each lent
    /// elsewhere; hand back each the authority means to move, between its
    /// turns. Run at the world's own beat.
    pub(crate) fn reconcile_cast(self: &Arc<Self>, world: &str) {
        if !self.standing.clustered() {
            return;
        }
        let Some(me) = self.standing.node() else {
            return;
        };
        let me = hex(me);
        let applied = |origin: u64| {
            self.standing
                .member()
                .and_then(|m| m.replicator().map(|r| r.applied_through(origin)))
                .unwrap_or(0)
        };
        let written = self.standing.written(world);
        let leases = &written.leases;
        for (npc, _) in self.bodies.in_world(world) {
            let lease = leases.get(&npc);
            let mine = lease.is_some_and(|l| l.holder == me);
            let awake = self.scheduler.pace_of(npc).is_some();
            let handing = self.standing.handing(npc);
            if !self.standing.runs_cast_of(world) {
                // **A member that runs no characters here runs none**, whatever
                // its leases say. One still naming it — lent before it was
                // told so — is handed back once the authority names where
                // it goes next; until then it is held and not run.
                if awake {
                    self.put_down(npc);
                }
                let next = lease.is_some_and(|l| l.next.is_some());
                if mine && next {
                    if self.standing.hand_back_due(npc, Instant::now()) {
                        self.hand_back(world, npc);
                    }
                } else if handing {
                    self.standing.end_handing(npc);
                }
                continue;
            }
            let moving = lease.is_some_and(|l| l.next.is_some());
            match (mine, awake) {
                // **Held here, not running, and asked to move: handed back
                // now**, with no turn to wait for. Woken first, it waited on
                // its last holder's writes before it could move on; never
                // woken, it was never handed back, and ran nowhere. The
                // hand-back keeps every wait the lease names, so the next
                // holder still waits for what this one never took in.
                (true, false) if moving => {
                    if self.standing.hand_back_due(npc, Instant::now()) {
                        self.hand_back(world, npc);
                    }
                }
                (true, false) if !handing => {
                    let ready = lease.is_none_or(|l| l.ready(applied));
                    let now = Instant::now();
                    if ready {
                        if let Some(waited) = self.standing.arrived(npc, now) {
                            tracing::info!(
                                target: "npcd::authority::lease",
                                npc,
                                waited_ms = waited.as_millis() as u64,
                                "arrived"
                            );
                        }
                        self.wake_character(npc);
                    } else {
                        self.standing.arriving(npc, now);
                    }
                }
                // Asked to move: held from its next turn and handed back
                // once the turn in progress is over — see
                // `Standing::hand_back_due`. No longer asked, it is let go
                // on.
                (true, true) if moving => {
                    if self.standing.hand_back_due(npc, Instant::now()) {
                        self.hand_back(world, npc);
                    }
                }
                (true, _) if handing => self.standing.end_handing(npc),
                // Lent elsewhere: put down before any hold on it is let
                // go, so it takes no turn here in between.
                (false, true) => {
                    self.put_down(npc);
                    if handing {
                        self.standing.end_handing(npc);
                    }
                }
                (false, false) if handing => self.standing.end_handing(npc),
                _ => {}
            }
        }
    }

    /// Bring a character lent here into the scheduler, grounded in its body,
    /// back in the register it was last in, and set it thinking.
    pub(crate) fn wake_character(self: &Arc<Self>, npc: u64) {
        let world_ms = self.world_ms(npc);
        self.scheduler.wake(npc, 0, world_ms);
        self.scheduler.set_pace(npc, Pace::WORKING, 0);
        if let Some((hosted, body)) = self.body_of(npc) {
            // Grounded afresh, whatever this member last showed the body: its
            // context here was let go when it was lent away.
            hosted.forget(&body);
            environment::push_one(&hosted, &self.scheduler, npc, &body, &|id| {
                self.world_ms(id)
            });
        }
        self.spawn_character(npc);
        tracing::info!(npc, "character lent here: running it");
        let (Some(npcs), Some(handle)) = (self.npcs(), self.spawner()) else {
            return;
        };
        let rt = Arc::clone(self);
        handle.spawn(async move {
            let mood = npcs.view().mood_of(npc).map(String::from);
            if let Some(mood) = mood {
                rt.scheduler.deliver(
                    npc,
                    world_ms,
                    Salience::IDLE,
                    EventKind::Description {
                        text: format!(
                            "What you were feeling, when you last stopped to notice, was {mood}."
                        ),
                    },
                );
            }
        });
    }

    /// Stop running a character here: its lease names another member. Its
    /// conversation is let go with it, so the turns the next holder writes are
    /// what this member rejoins if the character comes back — see `Minds::let_go`.
    pub(crate) fn put_down(&self, npc: u64) {
        self.scheduler.retire(npc);
        self.stop_character(npc);
        // Its conversations' turns and its forks too, before it is released:
        // a timeline is written from one member only (§9). A fork cancelled
        // here is merged by whichever member opens the trunk next.
        self.talks.forget(npc);
        self.forks.forget(npc);
        if let Some(minds) = self.minds.read().unwrap().clone() {
            minds.let_go(npc);
        }
        tracing::info!(npc, "character lent elsewhere: no longer running it here");
    }

    /// Hand `npc` back to `world`'s authority, with how far this member's
    /// writes reach, and put it down once the authority has it.
    fn hand_back(self: &Arc<Self>, world: &str, npc: u64) {
        let Some(handle) = self.spawner() else {
            self.standing.end_handing(npc);
            return;
        };
        let through = self
            .standing
            .member()
            .and_then(|m| m.replicator().map(|r| r.own_through()))
            .unwrap_or(0);
        let rt = Arc::clone(self);
        let world = world.to_string();
        handle.spawn(async move {
            let sent = timeout(
                HAND_BACK_DEADLINE,
                rt.world_write(&world, WorldOp::HandBack { npc, through }),
            )
            .await;
            // Anything but a hand-back taken leaves the character held and
            // sends it again once its retry is due: the hold itself ends only when
            // the lease moves it or stops asking it to — see
            // `Standing::retry_hand_back`.
            match sent {
                Ok(Ok(OpReply::Done { ok: true })) => rt.put_down(npc),
                Ok(Ok(other)) => {
                    tracing::warn!(npc, "a hand-back was not taken: {other:?}");
                    rt.standing.retry_hand_back(npc, Instant::now());
                }
                Ok(Err(e)) => {
                    tracing::warn!(npc, "a hand-back did not reach the world: {e:#}");
                    rt.standing.retry_hand_back(npc, Instant::now());
                }
                Err(_) => {
                    tracing::warn!(npc, "a hand-back was not answered in time");
                    rt.standing.retry_hand_back(npc, Instant::now());
                }
            }
        });
    }
}
