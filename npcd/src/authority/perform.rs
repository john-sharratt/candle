//! World writes made where they belong (`docs/replicated_substrate.md` §9.3):
//! in place when this daemon runs the world — its authority, or cut off from
//! it — and otherwise sent to the authority as `POST /v1/world/:wid/op`, which
//! makes them through [`Runtime::make`], the same path.

use std::mem;
use std::sync::Arc;

use axum::http::Method;
use host::cluster::up::request_up;
use journals::experience::ExperienceKind;
use std::collections::BTreeMap;

use npc_map::mutate::MapEdit;
use npc_map::part::PartLink;
use npc_map::world::Where;

use crate::world::Hosted;

use super::forward::{act_of, call_line};
use super::npc_lease::{hand_back, released};
use super::ops::{ActSource, Decided, OpReply, Voiced, WorldOp};
use crate::api::now_ms;
use crate::bridge;
use crate::discord::server::apply::channel_message;
use crate::discord::server::guild::became_the_worlds;
use crate::discord::voice::apply::{call_ended, call_heard, call_opened};
use crate::discord::world::apply::mirrored_message;
use crate::effector::reshape::reshape_here;
use crate::engine::act::Act;
use crate::engine::event::{EventKind, Salience};
use crate::engine::experience;
use crate::engine::experience::concern::Change;
use crate::engine::experience::line::first_sentence;
use crate::engine::loopguard::NUDGE;
use crate::engine::mission::{Mission, Origin as LodgedBy, StepOutcome};
use crate::engine::runtime::{Recorded, Runtime, REFUSED};
use crate::engine::talk::orders::posts_work;
use crate::engine::{beyond, body, build, terminal, tools, zen_task};
use crate::house;

/// An act made, for the feed and the character, and whether it moved the
/// character's mission.
#[derive(Debug, Clone)]
pub struct Performed {
    pub recorded: Recorded,
    pub moved: bool,
}

/// What the world opens a character's turn with.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Opening {
    /// What its arrival signed off of its mission, and what comes next.
    pub arrival: Option<String>,
    /// The mission compass, when it has changed since last told.
    pub compass: Option<String>,
    /// What the table it stands at hands it, every turn it stands there.
    pub summons: Option<String>,
}

impl Runtime {
    /// Make `op` in `world` and say what came of it, wherever the world runs.
    pub async fn world_write(&self, world: &str, op: WorldOp) -> anyhow::Result<OpReply> {
        if self.standing.writes(world) {
            return self.make(world, op, self.standing.node()).await;
        }
        let member = self.standing.member().ok_or_else(|| {
            anyhow::anyhow!("world `{world}` is run elsewhere and no cluster is joined")
        })?;
        let (status, body) = request_up(
            member,
            Method::POST,
            &format!("/v1/world/{world}/op"),
            serde_json::to_vec(&op)?,
        )
        .await?;
        if status != 200 {
            anyhow::bail!(
                "world `{world}`'s authority answered {status}: {}",
                String::from_utf8_lossy(&body)
            );
        }
        Ok(serde_json::from_slice(&body)?)
    }

    /// [`Self::world_write`] for a beat that cannot wait on it: sent, and a
    /// failure logged.
    pub(crate) fn send_op(self: &Arc<Self>, world: &str, op: WorldOp) {
        let Some(handle) = self.spawner() else {
            return;
        };
        let rt = Arc::clone(self);
        let world = world.to_string();
        handle.spawn(async move {
            if let Err(e) = rt.world_write(&world, op).await {
                tracing::warn!("world `{world}`: a write did not reach its authority: {e:#}");
            }
        });
    }

    /// Make `op` in `world`, which this daemon runs; `from` is the member it
    /// came from.
    pub async fn make(
        &self,
        world: &str,
        op: WorldOp,
        from: Option<u64>,
    ) -> anyhow::Result<OpReply> {
        Ok(match op {
            // In this order: the compass reads where the mission stands once
            // the arrival has signed its steps off, and before the table hands
            // over the next.
            WorldOp::Begin { npc } => {
                let arrival = self.mark_arrival(npc);
                let compass = self.compass_news(npc);
                let summons = self.at_table_report(npc);
                OpReply::Began {
                    arrival,
                    compass,
                    summons,
                }
            }
            WorldOp::Act {
                npc,
                call,
                decided,
                pinned_at,
                said,
                source,
            } => {
                // The call line was decoded on another member, whose `Within`
                // never crosses the wire, so the catalog read with is the whole
                // one — the list the sender's grammar was drawn from, and the
                // one `specs_within` is the room-narrowed fallback of. What it
                // decides here is only where a function block's values end.
                // A conversation's call for a character that takes orders was
                // decoded against the ordered mission acts.
                let ordered = matches!(source, ActSource::Talk { .. })
                    && self
                        .body_of(npc)
                        .is_some_and(|(h, b)| !h.sim(|s| s.missions.is_unordered(&b)));
                let catalog = match ordered {
                    true => tools::specs_ordered(),
                    false => tools::specs(),
                };
                let act = act_of(&call, &catalog).map_err(|why| anyhow::anyhow!("{why}"))?;
                let decided = decided.and_then(|d| Some((Where::parse(&d.at)?, d.company)));
                // A conversation's or a fork's act was decided away from the
                // mind's own turn: it restores no decision, and reads none of
                // the body's.
                let body = match source {
                    ActSource::Mind => self.body_of(npc),
                    ActSource::Talk { .. } | ActSource::Fork { .. } => None,
                };
                if let (Some((hosted, body)), Some((at, company))) = (&body, decided) {
                    hosted.restore_decision(body, at, company);
                }
                let pinned = pinned_at.as_deref().and_then(Where::parse);
                let done = self
                    .perform_here(npc, &act, pinned.as_ref(), said.as_ref(), &source)
                    .await;
                if let Some((hosted, body)) = &body {
                    hosted.end_decision(body);
                }
                let r = done.recorded;
                OpReply::Performed {
                    feed: r.feed,
                    answer: r.answer,
                    landed: r.landed,
                    departing: r.departing,
                    moved: done.moved,
                }
            }
            WorldOp::Message {
                npc,
                from,
                text,
                origin,
            } => OpReply::Sent {
                sent: self.message_npc(npc, &from, &text, origin),
            },
            WorldOp::EnterBeside { npc, visitor, name } => OpReply::Placed {
                at: self
                    .enter_world_beside(npc, &visitor, &name)
                    .map(|at| at.to_string()),
            },
            WorldOp::Leave { visitor } => OpReply::Done {
                ok: self.leave_world(&visitor),
            },
            WorldOp::Place { visitor, at } => {
                let ok = match (self.hosted.get(world), Where::parse(&at)) {
                    (Some(hosted), Some(at)) => hosted.with(|w| w.place(&visitor, at).is_ok()),
                    _ => false,
                };
                OpReply::Done { ok }
            }
            WorldOp::Lodge {
                npc,
                mission,
                start,
            } => self.lodge_mission(npc, *mission, start),
            WorldOp::Step {
                npc,
                done,
                outcome,
                add,
            } => {
                let (ticked, added) =
                    self.step_mission(npc, done.as_deref(), outcome, add.as_deref());
                OpReply::Stepped { ticked, added }
            }
            WorldOp::Cancel { npc } => OpReply::Done {
                ok: self.cancel_mission(npc, self.world_ms(npc)),
            },
            WorldOp::Report {
                npc,
                outcome,
                notes,
            } => OpReply::Done {
                ok: self.body_of(npc).is_some_and(|(hosted, body)| {
                    hosted.with_sim(|s| s.missions.report(&body, outcome, &notes, None).is_some())
                }),
            },
            WorldOp::Authorize {
                npc,
                step,
                by,
                name,
            } => OpReply::Done {
                ok: self.authorize_step(npc, &step, &by, &name),
            },
            WorldOp::Reshape { npc, edit } => reshape_here(self, world, &edit, npc).await,
            WorldOp::ReadThrough { npc, thread, seq } => OpReply::Done {
                ok: self.body_of(npc).is_some_and(|(hosted, body)| {
                    hosted.with_sim(|s| s.threads.read_through(&body, &thread, seq))
                }),
            },
            WorldOp::Channel { from, text, origin } => OpReply::Heard {
                by: self.say_on_channel_from(world, &from, &text, origin),
            },
            WorldOp::Mirrored {
                thread,
                from,
                text,
                origin,
                to,
            } => OpReply::Done {
                ok: self.hosted.get(world).is_some_and(|hosted| {
                    mirrored_message(&hosted, &thread, &from, &text, origin, to.as_deref())
                }),
            },
            WorldOp::Guild { guild } => OpReply::Done {
                ok: self.hosted.get(world).is_some_and(|hosted| {
                    let taken = guild.as_ref().map(|g| g.guild_id);
                    hosted.with_mirror(|m| m.set_guild(guild));
                    if let Some(guild_id) = taken {
                        became_the_worlds(&hosted, guild_id);
                    }
                    true
                }),
            },
            WorldOp::ChannelMessage {
                npc,
                channel,
                from,
                text,
                origin,
                to,
            } => OpReply::Done {
                ok: self.hosted.get(world).is_some_and(|hosted| {
                    channel_message(&hosted, npc, channel, &from, &text, origin, to.as_deref())
                }),
            },
            WorldOp::CallOpened {
                guild,
                channel,
                name,
                character,
            } => OpReply::Done {
                ok: self.hosted.get(world).is_some_and(|hosted| {
                    call_opened(&hosted, guild, channel, &name, &character);
                    true
                }),
            },
            WorldOp::CallLine {
                guild,
                channel,
                from,
                text,
                to,
            } => OpReply::Done {
                ok: self
                    .hosted
                    .get(world)
                    .is_some_and(|hosted| call_heard(&hosted, guild, channel, &from, &text, &to)),
            },
            WorldOp::CallEnded { guild, channel } => OpReply::Done {
                ok: self
                    .hosted
                    .get(world)
                    .is_some_and(|hosted| call_ended(&hosted, guild, channel)),
            },
            WorldOp::Notice { npc, text } => {
                self.tell(
                    npc,
                    self.world_ms(npc),
                    Salience::URGENT,
                    EventKind::Description { text },
                );
                OpReply::Done { ok: true }
            }
            WorldOp::Posting { at, on, by, text } => OpReply::Posted {
                lines: self.post_in_world(world, &at, &on, &by, &text),
            },
            WorldOp::AmendDevice {
                address,
                notes,
                creds,
            } => {
                let ok = self
                    .hosted
                    .get(world)
                    .is_some_and(|hosted| amend_device(&hosted, &address, notes, creds));
                OpReply::Done { ok }
            }
            // **Leases are the authority's alone to change** (§9.3): a member
            // running the world cut off answers neither, and the character
            // stays where it is until the world's authority takes it.
            WorldOp::HandBack { .. } | WorldOp::Release { .. }
                if !self.standing.role(world).is_authority() =>
            {
                OpReply::Done { ok: false }
            }
            WorldOp::HandBack { npc, through } => {
                let lease = from.and_then(|from| {
                    let current = self.standing.written(world);
                    hand_back(current.leases.get(&npc)?, from, through, now_ms())
                });
                let ok = lease.is_some();
                if let Some(lease) = lease {
                    self.standing.handed_back(world, npc, lease);
                }
                OpReply::Done { ok }
            }
            WorldOp::Release { npc } => {
                self.standing.handed_back(world, npc, released());
                tracing::warn!(npc, "an admin freed this character's lease");
                OpReply::Done { ok: true }
            }
        })
    }

    /// Make one act of a character's turn in the world it stands in, and
    /// say what came of it — the feed's line, the character's, and whether its
    /// mission moved. The world may run elsewhere: then the act goes to its
    /// authority with the decision it was made in, and a world that does not
    /// answer is told to the character as a refusal.
    pub async fn perform(&self, npc: u64, act: &Act, pinned: Option<&Where>) -> Performed {
        self.perform_said(npc, act, pinned, None, &ActSource::Mind)
            .await
    }

    /// [`Self::perform`], where `said` is the line the lease holder voiced
    /// for a phone act, and `source` whether the act is the mind's or one of
    /// its conversations' (`docs/npc_conversations.md` §7.1, §8): a
    /// conversation's act takes no decision state and stamps none of the
    /// character's cooldowns.
    ///
    /// **A refused act is logged with the world's reason.** The character
    /// reads the refusal; nothing else did, so a Maker that composed its piece
    /// three times and never got it committed left no trace of why. It is
    /// logged with what was tried, too: a Maker that edited one story six times
    /// by an anchor it no longer had left the reason six times and never the
    /// edit it was trying to make.
    ///
    /// **An act the world took is logged too**, with the feed's line for it
    /// and what the character was told came of it. A mind that takes a turn
    /// every half minute and says nothing to anybody is otherwise a mind
    /// whose turns cannot be told apart from no turns at all.
    pub async fn perform_said(
        &self,
        npc: u64,
        act: &Act,
        pinned: Option<&Where>,
        said: Option<&Voiced>,
        source: &ActSource,
    ) -> Performed {
        let performed = self.perform_routed(npc, act, pinned, said, source).await;
        match performed.recorded.landed {
            true => tracing::info!(
                target: "npcd::engine::acted",
                npc,
                act = act.tool,
                source = ?source,
                feed = %performed.recorded.feed,
                answer = %performed.recorded.answer,
                "an act was made"
            ),
            false => tracing::info!(
                target: "npcd::engine::refused",
                npc,
                act = act.tool,
                source = ?source,
                answer = %performed.recorded.answer,
                tried = %act.summary(),
                "an act was refused"
            ),
        }
        performed
    }

    /// [`Self::perform_said`], unlogged: performed here when this member
    /// writes the world, sent to its authority otherwise.
    async fn perform_routed(
        &self,
        npc: u64,
        act: &Act,
        pinned: Option<&Where>,
        said: Option<&Voiced>,
        source: &ActSource,
    ) -> Performed {
        // Made where the character runs, whoever writes its world: the program it
        // plays in is asked over HTTP.
        if let Some(recorded) = self.workspace_act(npc, act, source).await {
            return Performed {
                recorded,
                moved: false,
            };
        }
        let Some((hosted, body)) = self.body_of(npc) else {
            return self.perform_here(npc, act, pinned, said, source).await;
        };
        let world = hosted.id().to_string();
        // An act that happens inside a head touches no world, wherever the
        // world runs.
        let of_the_world = body::is_of_the_body(act.tool)
            || body::is_device(act.tool)
            || body::composes(act.tool)
            || body::is_of_the_house(act.tool);
        if self.standing.writes(&world) || !of_the_world {
            return self.perform_here(npc, act, pinned, said, source).await;
        }
        let decided = match source {
            ActSource::Mind => {
                hosted
                    .read(|w| w.deliberation(&body))
                    .map(|(at, company)| Decided {
                        at: at.to_string(),
                        company,
                    })
            }
            ActSource::Talk { .. } | ActSource::Fork { .. } => None,
        };
        let op = WorldOp::Act {
            npc,
            call: call_line(act),
            decided,
            pinned_at: pinned.map(|at| at.to_string()),
            said: said.cloned(),
            source: source.clone(),
        };
        match self.world_write(&world, op).await {
            Ok(OpReply::Performed {
                feed,
                answer,
                landed,
                departing,
                moved,
            }) => {
                if landed && *source == ActSource::Mind {
                    self.cooldowns.took_act(npc, act);
                }
                Performed {
                    recorded: Recorded {
                        feed,
                        answer,
                        landed,
                        departing,
                    },
                    moved,
                }
            }
            Ok(other) => self.unanswered(act, &format!("the world answered {other:?}")),
            Err(e) => self.unanswered(act, &format!("{e:#}")),
        }
    }

    /// Hand on what the acts just performed for `npc` meant to tell somebody
    /// privately: each to the character's conversation with that party,
    /// wherever the character is held (`docs/npc_conversations.md` §10).
    fn hand_on_purposes(&self, npc: u64) {
        let Some((hosted, _)) = self.body_of(npc) else {
            return;
        };
        let purposes = hosted.with_sim(|s| mem::take(&mut s.purposes));
        let at_ms = self.world_ms(npc);
        for p in purposes {
            self.tell(
                npc,
                at_ms,
                Salience::URGENT,
                EventKind::Purpose {
                    party: p.to,
                    intent: p.intent,
                },
            );
        }
    }

    /// A post whose words could not be decoded: refused, and the character
    /// told to say it again.
    pub(crate) fn unvoiced(&self, act: &Act, why: &str) -> Performed {
        tracing::warn!(tool = act.tool, "a post's words were not decoded: {why}");
        Performed {
            recorded: Recorded {
                feed: format!("{} {REFUSED} the words did not come", act.summary()),
                answer: "Nothing was sent: the words did not come. Say it again.".to_string(),
                landed: false,
                departing: false,
            },
            moved: false,
        }
    }

    /// What a landed act that is not a body's own — a device, the house, a
    /// bridge, building — writes in the journals (`docs/npc_conversations.md`
    /// §5.1, §5.1.1): the character's `did` line when it changed the world,
    /// the world's line for the house's mode, and the room's for a device
    /// worked or a part built there, which concerns whoever's standing
    /// mission is for it.
    fn landed_elsewhere(&self, npc: u64, act: &Act, recorded: &Recorded) {
        if !experience::notable(act.tool) {
            return;
        }
        let Some((hosted, body)) = self.body_of(npc) else {
            return;
        };
        let did = recorded
            .answer
            .lines()
            .next()
            .unwrap_or_default()
            .to_string();
        self.journals
            .note(hosted.id(), &body, ExperienceKind::Did, &did, None);
        let name = hosted
            .sim(|s| s.roster_name(&body).map(str::to_string))
            .unwrap_or_else(|| body.clone());
        if house::is_mine(act.tool) {
            let mode = act.args.get("mode").and_then(|v| v.as_str()).unwrap_or("");
            let line = format!("{name} set the house to {} mode.", mode.trim());
            self.changed(&hosted, Change::World { line });
        } else if terminal::is_mine(act.tool)
            || beyond::is_mine(act.tool)
            || hosted.sim(|s| s.missions.is_unordered(&body))
        {
            // What a mind with no body does through a terminal, and what any
            // character reaches beyond the world, happened in no room: nobody
            // standing where it is saw it.
        } else if body::is_device(act.tool) || bridge::is_mine(act.tool) || build::is_mine(act.tool)
        {
            let place = hosted.standpoint_of(&body);
            let line = format!("In {place}, {name}: {did}");
            self.changed(
                &hosted,
                Change::Room {
                    place,
                    by: Some(body),
                    line,
                },
            );
        }
    }

    /// A post that would say again what the character just said on that
    /// thread: refused with the loop guard's nudge, never posted
    /// (`docs/npc_conversations.md` §11.3).
    pub(crate) fn repeated(&self, act: &Act) -> Performed {
        Performed {
            recorded: Recorded {
                feed: format!("{} {REFUSED} said already", act.summary()),
                answer: format!("Nothing was sent. {NUDGE}"),
                landed: false,
                departing: false,
            },
            moved: false,
        }
    }

    fn unanswered(&self, act: &Act, why: &str) -> Performed {
        tracing::warn!(tool = act.tool, "an act did not reach its world: {why}");
        Performed {
            recorded: Recorded {
                feed: format!("{} {REFUSED} the world did not answer", act.summary()),
                answer: "Nothing happened: the world did not answer. Try again in a moment."
                    .to_string(),
                landed: false,
                departing: false,
            },
            moved: false,
        }
    }

    /// One act made in a world this daemon runs.
    pub(crate) async fn perform_here(
        &self,
        npc: u64,
        act: &Act,
        pinned: Option<&Where>,
        said: Option<&Voiced>,
        source: &ActSource,
    ) -> Performed {
        // A post made for somebody — by a conversation, or by a fork working
        // their request — is checked against their standing where it lands, as
        // a conversation's mission acts are (`engine::talk::orders`).
        if let Some(party) = source.party() {
            if let Some(why) = posts_work(act)
                .then(|| self.talk_post_refused(npc, party))
                .flatten()
            {
                return Performed {
                    recorded: Recorded {
                        feed: format!("{} {REFUSED} {why}", act.summary()),
                        answer: why,
                        landed: false,
                        departing: false,
                    },
                    moved: false,
                };
            }
        }
        // A mind tells the one who asked only once something it did has come
        // back toward it (`engine::talk::told_first`), and posts on a channel
        // only while something asks it to (`engine::talk::unasked_post`).
        let refused = self
            .told_before_looking(npc, act, source)
            .or_else(|| self.posted_unasked(npc, act, source));
        if let Some(why) = refused {
            return Performed {
                recorded: Recorded {
                    feed: format!("{} {REFUSED} {why}", act.summary()),
                    answer: why,
                    landed: false,
                    departing: false,
                },
                moved: false,
            };
        }
        let before = self.mission_mark(npc);
        let bodily = !(body::is_device(act.tool)
            || body::composes(act.tool)
            || bridge::is_mine(act.tool)
            || terminal::is_mine(act.tool)
            || house::is_mine(act.tool)
            || build::is_mine(act.tool)
            || zen_task::is_mine(act.tool)
            || beyond::is_mine(act.tool));
        // A mind with no body works real things through its terminal: its
        // own acts, and the house's device acts on what it is connected to.
        let through_a_terminal =
            terminal::is_mine(act.tool) || (bridge::is_mine(act.tool) && self.is_bodiless(npc));
        // A post made for somebody, their standing checked above, names them,
        // so the report comes back to them.
        let asked = source.party().filter(|_| posts_work(act));
        let recorded = if body::is_device(act.tool) {
            self.enact_device(npc, act, pinned, asked).await
        } else if body::composes(act.tool) {
            self.compose(npc, act).await
        } else if through_a_terminal {
            self.terminal_act(npc, act, source).await
        } else if bridge::is_mine(act.tool) {
            self.bridge_act(npc, act).await
        } else if house::is_mine(act.tool) {
            self.house_act(npc, act).await
        } else if build::is_mine(act.tool) {
            self.build_act(npc, act).await
        } else if zen_task::is_mine(act.tool) {
            self.zen_task_act(npc, act).await
        } else if beyond::is_mine(act.tool) {
            self.beyond_act(npc, act, source).await
        } else {
            self.record_act_said(npc, act, said, source)
        };
        // A body's act writes its own experience as it is recorded; the
        // others are written here, with whom else they concern.
        if recorded.landed && !bodily {
            self.landed_elsewhere(npc, act, &recorded);
        }
        // What the act meant to tell somebody privately goes to the
        // character's conversation with them, wherever the character is held.
        self.hand_on_purposes(npc);
        let moved = self.mission_mark(npc) != before;
        // A machine that refused is refused in front of the room, so a
        // colleague can see what went wrong rather than hear what it was taken
        // for.
        if !recorded.landed {
            self.show_refusal(npc, act, &recorded.answer);
        }
        Performed { recorded, moved }
    }

    /// What a character's turn opens with from the world: what its arrival
    /// signed off, the mission compass's news, and what the table it stands at
    /// hands it.
    pub async fn begin_turn(&self, npc: u64) -> Opening {
        let Some((hosted, _)) = self.body_of(npc) else {
            return Opening::default();
        };
        match self.world_write(hosted.id(), WorldOp::Begin { npc }).await {
            Ok(OpReply::Began {
                arrival,
                compass,
                summons,
            }) => Opening {
                arrival,
                compass,
                summons,
            },
            Ok(other) => {
                tracing::warn!(npc, "a turn's opening came back as {other:?}");
                Opening::default()
            }
            Err(e) => {
                tracing::warn!(npc, "a turn's opening did not reach its world: {e:#}");
                Opening::default()
            }
        }
    }

    /// Lodge a mission for a character, or put it in its hands at once when
    /// `start`, with the standing task to rouse it with when carried at once.
    ///
    /// **Refused for a character that takes no orders**
    /// ([`crate::sim::missions::Missions::set_unordered`]) — read under the same
    /// hold of the world that would lodge it, so a mark landing between the two
    /// cannot let one through.
    pub(crate) fn lodge_mission(&self, npc: u64, mission: Mission, start: bool) -> OpReply {
        let Some((hosted, character)) = self.body_of(npc) else {
            return OpReply::Lodged {
                now_text: None,
                refused: false,
            };
        };
        let brief = first_sentence(&mission.prompt);
        let in_workspace = self.has_workspace(hosted.id());
        // One that the character set itself is no news to it.
        let own = matches!(&mission.origin, LodgedBy::Lodged { by } if *by == character);
        let lodged = hosted.with_sim(|sim| {
            if sim.missions.is_unordered(&character) {
                return None;
            }
            Some(if start {
                sim.missions.assign(&character, mission);
                sim.missions
                    .active(&character)
                    .filter(|_| !own)
                    .map(|m| match in_workspace {
                        true => m.workspace_standing_text(),
                        false => m.standing_text(),
                    })
            } else {
                sim.missions.lodge(&character, mission);
                None
            })
        });
        let Some(now_text) = lodged else {
            tracing::warn!(
                npc,
                "a mission for a character that takes no orders was refused"
            );
            return OpReply::Lodged {
                now_text: None,
                refused: true,
            };
        };
        if let Some(text) = &now_text {
            self.tell(
                npc,
                self.world_ms(npc),
                Salience::URGENT,
                EventKind::Nudge { text: text.clone() },
            );
        }
        let line = match (own, start) {
            (true, _) => format!("You set yourself a mission: {brief}"),
            (false, true) => format!("You were given a mission: {brief}"),
            (false, false) => format!("A mission was lodged for you: {brief}"),
        };
        self.changed(
            &hosted,
            Change::Mission {
                body: character,
                line,
            },
        );
        OpReply::Lodged {
            now_text,
            refused: false,
        }
    }

    /// Tick off `done` on a character's open mission, and add `add`.
    pub(crate) fn step_mission(
        &self,
        npc: u64,
        done: Option<&str>,
        outcome: Option<StepOutcome>,
        add: Option<&str>,
    ) -> (Option<bool>, Option<bool>) {
        let Some((hosted, character)) = self.body_of(npc) else {
            return (None, None);
        };
        hosted.with_sim(|sim| {
            let ticked = done.map(|step| {
                let outcome = outcome.unwrap_or(StepOutcome::Achieved);
                sim.missions.check_off(&character, step, outcome)
            });
            let added = add.map(|step| sim.missions.add_todo(&character, step));
            (ticked, added)
        })
    }
}

/// Set `notes` (replacing when given) and merge `creds` onto the device part
/// standing for the thing at `address`, and keep the change. `false` when no
/// part here stands for that address.
fn amend_device(
    hosted: &Hosted,
    address: &str,
    notes: Option<String>,
    creds: BTreeMap<String, String>,
) -> bool {
    let found = hosted.read(|w| {
        let map = w.map();
        map.areas()
            .flat_map(|a| a.nodes.iter())
            .flat_map(|n| map.parts_at(n))
            .find_map(|(p, _)| {
                let link = p.link.as_ref()?;
                (link.address == address).then(|| (p.id.clone(), link.clone()))
            })
    });
    let Some((id, mut link)) = found else {
        return false;
    };
    amend_link(&mut link, notes, creds);
    hosted
        .build(&[MapEdit::LinkPart { part: id, link }], None)
        .is_ok()
}

/// Set `notes` on a link when given (replacing), and merge `creds` in.
fn amend_link(link: &mut PartLink, notes: Option<String>, creds: BTreeMap<String, String>) {
    if notes.is_some() {
        link.notes = notes;
    }
    link.creds.extend(creds);
}

#[cfg(test)]
mod amend_tests {
    use super::*;

    #[test]
    fn notes_replace_and_creds_merge() {
        let mut link = PartLink {
            profile: "webos".into(),
            address: "192.168.0.48".into(),
            hardware: String::new(),
            creds: BTreeMap::from([("key".into(), "OLD".into())]),
            notes: None,
        };
        amend_link(
            &mut link,
            Some("HDMI1 = Chromecast".into()),
            BTreeMap::from([("key".into(), "NEW".into()), ("cert".into(), "C".into())]),
        );
        assert_eq!(link.notes.as_deref(), Some("HDMI1 = Chromecast"));
        assert_eq!(link.creds.get("key").unwrap(), "NEW"); // merge overwrites
        assert_eq!(link.creds.get("cert").unwrap(), "C");
        // No notes given leaves the existing note, and empty creds change nothing.
        amend_link(&mut link, None, BTreeMap::new());
        assert_eq!(link.notes.as_deref(), Some("HDMI1 = Chromecast"));
        assert_eq!(link.creds.len(), 2);
    }
}
