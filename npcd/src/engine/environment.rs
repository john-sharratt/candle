//! Carrying the world to the minds standing in it.
//!
//! Everything either side of this exists: a world that knows who is where, and
//! a scheduler that knows whose turn it is. This is the only thing between
//! them, and it is the one piece of the design with no precedent in the tree.
//!
//! # Placed, not selected
//!
//! What a mind is handed here is **environment-placed**: written into its window
//! at a fixed position, never scored, never competing for budget. That is a
//! third residency class beside the immutable prefix (never scored, never
//! changes) and the gathered substrate (scored, accumulates).
//!
//! It has to be. A percept is not a memory to retrieve — a character that
//! failed to notice the room it is standing in because something scored higher
//! would be broken, not selective.
//!
//! # Pushed, in one pass, after the world moves
//!
//! Perception is prefill and action is decode. Pushing every body's delta in
//! one sweep is what makes the first half true: sixteen minds are told what
//! changed in one pass over one lock, off the decode path entirely. Pulling
//! instead — each mind computing its own situation inside its own turn — would
//! serialise the cheap half behind the expensive one.
//!
//! And most of that sweep is free. A percept is a pure function, so an
//! unchanged situation renders byte-identically and is not sent at all: a body
//! nothing happened to costs nothing, which is what pays for a mind that never
//! blocks.
//!
//! # Two halves, and only one of them supersedes
//!
//! A delta carries a **situation** and a run of **changes**. The situation is
//! the whole of what is true where the body stands, so a second one replaces
//! the first — two in a window is a stale reading of a room the character has
//! left, sitting where attention weights it highest. The changes accumulate,
//! because a thing that happened stays happened.

use std::collections::HashMap;

use npc_map::delta::Delta;
use npc_map::world::{Happening, World};

use crate::engine::at_work;
use crate::engine::event::{EventKind, Salience, TalkLine};
use crate::engine::people;
use crate::engine::perceived::{digest, situation, Perceived};
use crate::engine::reach;
use crate::engine::tick::Scheduler;
use crate::engine::tools;
use crate::engine::whereabouts;
use crate::engine::whole;
use crate::sim::phone;
use crate::sim::unread::Due;
use crate::world::binding::Bindings;
use crate::world::Hosted;

/// A character's world time in milliseconds, by id.
pub type WorldTimeOf<'a> = dyn Fn(u64) -> u64 + 'a;

/// Which mind each body of a world is, by body id: read once per moment from
/// the bindings — one range of them — and handed to each pass of the moment,
/// in place of a lookup per delta. A bind made mid-moment is seen at the next.
pub type Minds = HashMap<String, u64>;

/// `hosted`'s bodies with a mind, from `bindings`.
fn minds_of(hosted: &Hosted, bindings: &Bindings) -> Minds {
    bindings
        .in_world(hosted.id())
        .into_iter()
        .map(|(npc, body)| (body, npc))
        .collect()
}

/// Who a sweep hands things to here, and how it tells a character that runs
/// on another member (`docs/replicated_substrate.md` §9.3).
///
/// A world's authority runs the world for every character in it, but each
/// character thinks on the member holding its lease. What the map shows a body
/// its own member perceives, from its own copy of the world; what reaches a
/// character only through this world — a message off a handset — goes to it
/// through `elsewhere`.
pub struct Reach<'a> {
    pub here: &'a dyn Fn(u64) -> bool,
    pub elsewhere: &'a dyn Fn(u64, u64, Salience, EventKind),
}

fn everyone(_: u64) -> bool {
    true
}

fn nobody_else(_: u64, _: u64, _: Salience, _: EventKind) {}

impl Reach<'static> {
    /// Every character runs here: a daemon with no cluster.
    pub fn everyone() -> Self {
        Reach {
            here: &everyone,
            elsewhere: &nobody_else,
        }
    }
}

/// A delta as the events a mind receives — the situation, then what happened.
///
/// The order is both how it reads and how it caches: the situation leads, so an
/// unchanged one that *is* re-sent still matches the tokens above it, and the
/// volatile half is appended after that boundary rather than through it.
pub fn carried(world: &World, sim: &crate::sim::Sim, delta: &Delta) -> Vec<Perceived> {
    let mut out = Vec::new();
    if let Some(here) = &delta.percept {
        // What is within reach goes *in* the situation rather than beside it.
        // Both are functions of where the body stands, so they change together
        // and go stale together — and one band holding both is what guarantees
        // a character never reads the tools of a room it has left.
        let mut text = here.trim_end().to_string();
        if let Some(reach) = reach::line(world, sim, &delta.who) {
            text.push_str("\n\n");
            text.push_str(&reach);
        }
        // What company makes possible, offered here rather than in the prompt
        // because who is standing next to you changes every tick and the prompt
        // is written once. Absent when alone, so a character with nobody to
        // address is never shown a way to address somebody.
        if let Some(near) = company_line(world, &delta.who) {
            text.push_str("\n\n");
            text.push_str(&near);
        }
        // **What somebody is still waiting on from you.** Part of the situation
        // rather than an event, and that is the whole of the fix: a question
        // arrived once, as one line among the weather, and was gone by the next
        // turn. Standing here it is in front of the character every turn until
        // the two of them speak.
        if let Some(owed) = awaiting_line(world, sim, &delta.who) {
            text.push_str("\n\n");
            text.push_str(&owed);
        }
        if let Some(floor) = arrival_line(world, delta) {
            text.push_str("\n\n");
            text.push_str(&floor);
        }
        out.push(situation(text));
    }
    // A Maker at work at its desk is not handed the building's atmosphere —
    // it wrote the vault's tape and plastic into its stories (`at_work`).
    out.extend(digest(
        world,
        &at_work::heard(world, sim, &delta.who, &delta.events),
    ));
    out
}

/// Who else is on the floor a body has just arrived on, as a line it reads.
///
/// **On arrival only.** The situation is re-sent whenever it changes, so a live
/// roster in it would change every time anybody on the floor moved and push a
/// fresh situation at every body standing on it. Arriving is the moment a
/// character decides where to go next, so it is told then, once; the next
/// situation, sent for some other reason, carries none of it. The room it
/// arrived in is left out — who is standing there is [`company_line`]'s. See
/// [`whereabouts`] for why a character is told this at all.
fn arrival_line(world: &World, delta: &Delta) -> Option<String> {
    let arrived = delta
        .events
        .iter()
        .any(|w| w.mine() && matches!(w.what, Happening::GotThere { .. }));
    if !arrived {
        return None;
    }
    let here = world.actor(&delta.who)?.at.clone();
    whereabouts::line(world, &delta.who, &[&here])
}

/// Who is waiting on an answer from this character, as a line it reads.
///
/// **A question is the one obligation nothing wrote down.** A promise outlives
/// the meeting because the ledger holds it; a question existed for exactly the
/// turn it was delivered in — one line of perception between a sagging jacket
/// and a humming conduit — and by the next turn there was nothing saying
/// anybody was still waiting.
///
/// The consequence was measurable and total: three `ask`s delivered and
/// perceived correctly, zero replies. One character was asked directly twice in
/// forty ticks and reflected both times. They will start a conversation and
/// never return one.
///
/// Named as an obligation rather than as news, and in the second person,
/// because that is what it is. Nothing when nobody is waiting — the same
/// discipline as [`company_line`]: a character shown a way to answer somebody
/// while nobody has asked anything will answer nobody at length.
fn awaiting_line(world: &World, sim: &crate::sim::Sim, body: &str) -> Option<String> {
    let waiting = sim.ledger.awaiting_from(body);
    if waiting.is_empty() {
        return None;
    }
    // **By the name the world writes down, or not at all.**
    //
    // The ledger keeps body ids and a character has never heard of one: being
    // told that `m2` is waiting is being told nothing it could act on, and
    // `tell` would refuse the id straight back because nobody answers to it.
    //
    // An asker the world cannot resolve is one that is no longer in it, so the
    // line is dropped rather than falling back to the id. That fallback was
    // here and was the very thing the comment above it warned against — it
    // would have put an unanswerable name in front of a character every turn,
    // which is the defect this whole obligation exists to avoid.
    let named: Vec<String> = waiting
        .iter()
        .filter_map(|(who, what)| {
            let name = world.actor(who).map(|a| a.name.clone())?;
            Some(format!("\n- {name}, who asked {what}"))
        })
        .collect();
    if named.is_empty() {
        return None;
    }
    let mut s = String::from("Waiting on an answer from you:");
    s.push_str(&named.join(""));
    s.push_str(
        "\n\nAnswer them: `message` them, or speak to them if they are a person here. A \
         question you leave standing is one they asked into silence.",
    );
    Some(s)
}

/// What a body can do because somebody else is in the room, as a line it reads.
///
/// Nothing when alone — and that emptiness is the mechanism, not an omission.
/// A character shown a way to address people while there is nobody to address
/// will address somebody, because a model handed a field fills it in.
///
/// It lists what is offered: room speech only when a person is among them
/// (`docs/npc_conversations.md` §12), so a character in company that is all
/// characters is not told to talk aloud to them.
fn company_line(world: &World, body: &str) -> Option<String> {
    let here = world.actor(body)?.at.clone();
    let present: Vec<_> = world
        .actors_at(&here)
        .into_iter()
        .filter(|a| a.id != body)
        .collect();
    if present.is_empty() {
        return None;
    }
    let others: Vec<String> = present.iter().map(|a| a.name.clone()).collect();
    let people = present.iter().filter(|a| people::is_person(&a.id)).count();
    let heard = people::hear_a_shout(world, &here);
    let tools: Vec<&str> = tools::nearby(others.len(), people, heard)
        .into_iter()
        .map(|t| t.name)
        .collect();
    if tools.is_empty() {
        return None;
    }
    Some(format!(
        "Because {} {} here with you, you can also use: {}. Name them exactly as written.",
        npc_map::text::list(&others),
        if others.len() == 1 { "is" } else { "are" },
        tools.join(", "),
    ))
}

/// Whether the world is carried to `body`'s mind at all.
///
/// **A mind that takes no orders has no body to perceive with**
/// (`docs/zen_everywhere.md` §4): it keeps a seat in the world's record, and
/// nothing that stirs where the seat is reaches it, nor any room's situation.
/// It is the world, and sees the whole of it instead ([`whole::view`]); what
/// happens reaches it by other roads — work taken up, a hand come to rest, a
/// mission's outcome, a message, a person's conversation. Its seat is swept
/// like a body with no mind, so its cursor never falls behind.
fn perceives(hosted: &Hosted, body: &str) -> bool {
    !hosted.sim(|s| s.missions.is_unordered(body))
}

/// Hand one mind what its body has to be told, and say whether there was any.
///
/// The delta is spent whether or not the mind exists in the scheduler: a
/// character retired between the sweep being planned and run must not leave its
/// body's cursor behind to replay the same minute for ever.
///
/// What arrives is stamped with the character's world time, `time(npc_id)`, and
/// never with the map's own step counter: the stamp is what a journal dates the
/// turn by and what the news gate compares against the world clock.
pub fn push_one(
    hosted: &Hosted,
    sched: &Scheduler,
    npc_id: u64,
    body: &str,
    time: &WorldTimeOf,
) -> bool {
    let delta = hosted.delta(body);
    if delta.is_empty() || !perceives(hosted, body) {
        return false;
    }
    let events = hosted.read_both(|w, s| carried(w, s, &delta));
    let at_ms = time(npc_id);
    for Perceived { kind, salience } in events {
        sched.deliver(npc_id, at_ms, salience, kind);
    }
    true
}

/// Hand every mind in a world that runs here what its body has to be told.
///
/// Returns how many minds got something. Bodies with no mind are swept anyway —
/// their cursor has to advance, or the day they are finally bound to one they
/// would be told a week of news at once — and so are the bodies of characters
/// that run on another member, which perceive from that member's own copy of
/// the world. Neither has a percept composed: the first delta after a body
/// starts being perceived here grounds it afresh.
pub fn push(
    hosted: &Hosted,
    bindings: &Bindings,
    sched: &Scheduler,
    time: &WorldTimeOf,
    reach: &Reach,
) -> usize {
    push_minds(hosted, &minds_of(hosted, bindings), sched, time, reach)
}

/// [`push`] with the moment's body → mind map already read.
fn push_minds(
    hosted: &Hosted,
    minds: &Minds,
    sched: &Scheduler,
    time: &WorldTimeOf,
    reach: &Reach,
) -> usize {
    // A mind with no body sees the whole world rather than a room of it: one
    // situation, carried when it has changed since it was last carried.
    let mut told = 0;
    for (body, &npc_id) in minds.iter().filter(|(_, &npc_id)| (reach.here)(npc_id)) {
        let Some(seen) = hosted.read_both(|w, s| whole::view(w, s, body)) else {
            continue;
        };
        if sched.carry_whole(npc_id, time(npc_id), seen) {
            told += 1;
        }
    }
    // The bodies perceived here, read before the world's lock: one with no mind,
    // whose character runs on another member, or whose mind has no body to
    // perceive with ([`perceives`]) is swept without a percept being composed
    // for it.
    let perceived: Minds = minds
        .iter()
        .filter(|(body, &npc_id)| (reach.here)(npc_id) && perceives(hosted, body))
        .map(|(body, &npc_id)| (body.clone(), npc_id))
        .collect();
    let deltas = hosted.sweep_for(|body| perceived.contains_key(body));
    for delta in &deltas {
        let Some(&npc_id) = perceived.get(&delta.who) else {
            continue;
        };
        let events = hosted.read_both(|w, s| carried(w, s, delta));
        if events.is_empty() {
            continue;
        }
        let at_ms = time(npc_id);
        for Perceived { kind, salience } in events {
            sched.deliver(npc_id, at_ms, salience, kind);
        }
        told += 1;
    }
    told
}

/// One moment of world time, and everything that follows from it.
///
/// Journeys advance first, then the building has its say, and perception is
/// taken after both. The order is the whole of it:
///
/// * A body that moved this moment has to be told where it ended up rather than
///   where it set out from.
/// * A stirring written *after* the sweep is read a moment late by everybody in
///   the room, and never at all by the body that walked out during it.
///
/// **And the building's say belongs here, not in the metronome's closure.**
/// Idle ticks are gone — a mind thinks when something reaches it and not
/// otherwise — so in a room where nobody is talking, [`Hosted::stir`] is the
/// only thing that will ever wake anybody. A route that advanced the world
/// without it would be a route on which characters are inert, and every test
/// advances the world directly.
pub fn advance(
    hosted: &Hosted,
    bindings: &Bindings,
    sched: &Scheduler,
    time: &WorldTimeOf,
) -> Moment {
    advance_for(hosted, bindings, sched, time, &Reach::everyone(), true)
}

/// [`advance`], for a world whose characters do not all run here: what is
/// for one that runs elsewhere goes through `reach`. With `speaks` false
/// neither the building nor its tower has a say, and no room is fitted with one:
/// a world that is another program's (`docs/world_workspace.md`) has things of
/// its own happen in it.
pub fn advance_for(
    hosted: &Hosted,
    bindings: &Bindings,
    sched: &Scheduler,
    time: &WorldTimeOf,
    reach: &Reach,
    speaks: bool,
) -> Moment {
    let moved = hosted.tick();
    let (stirred, sounded) = match speaks {
        true => (hosted.stir(), hosted.watch_tower()),
        false => (0, 0),
    };
    let minds = minds_of(hosted, bindings);
    let told = push_minds(hosted, &minds, sched, time, reach);
    let messaged = deliver_messages(hosted, &minds, sched, time, reach);
    Moment {
        moved,
        stirred,
        sounded,
        told,
        messaged,
    }
}

/// A moment of a world this member follows rather than runs: nothing moves
/// here — the world's authority moves it, and its state and its events arrive
/// from there — so the moment is only perception, for the characters that
/// run here. Messages reach them from the authority, which holds the threads.
pub fn perceive(
    hosted: &Hosted,
    bindings: &Bindings,
    sched: &Scheduler,
    time: &WorldTimeOf,
    reach: &Reach,
) -> Moment {
    Moment {
        told: push(hosted, bindings, sched, time, reach),
        ..Moment::default()
    }
}

/// Hand every mind the messages that arrived for it on its handset.
///
/// **The phone's half of the sweep, and it needs its own because a phone is not
/// a room.** What a body perceives comes off the map, which knows who was
/// standing where and keeps a cursor per reader. A message reaches somebody who
/// may be on the other side of the world, so the map has nothing to say about
/// it — without this pass a message was written into a thread that nothing ever
/// read, and the sender was told "they will see it when they next look" while
/// the recipient was never told there was anything to look at.
///
/// Delivered here rather than at the moment of sending for the reason the whole
/// module is built on: one batched pass per moment, no path where perception
/// arrives outside the sweep. It also means the act stays a pure world change
/// and does not need the scheduler.
///
/// A character that runs on another member is told through `reach`, since its
/// member's copy of the world is only a copy and marks nothing delivered.
///
/// Returns how many minds were handed something.
fn deliver_messages(
    hosted: &Hosted,
    minds: &Minds,
    sched: &Scheduler,
    time: &WorldTimeOf,
    reach: &Reach,
) -> usize {
    // Every body on a thread is there by its id; the bindings key on it too.
    let bodies: Vec<String> = hosted.read(|w| w.actors().map(|a| a.id.clone()).collect());
    if bodies.is_empty() {
        return 0;
    }
    let mut told = 0;
    for body in bodies {
        let Some(&npc_id) = minds.get(&body) else {
            continue;
        };
        let at_ms = time(npc_id);
        // Taken and marked under one acquisition, so a line cannot be handed
        // out twice by two moments overlapping. The reminder of what still
        // waits unread is judged under the same hold (`sim::unread`).
        let (waiting, talk, due, unread) = hosted.with_sim(|s| {
            let waiting: Vec<(String, phone::Kind, Vec<phone::Message>, Vec<String>)> = s
                .threads
                .undelivered_for(&body)
                .into_iter()
                .map(|(thread, kind, lines)| {
                    let names = lines
                        .iter()
                        .map(|m| s.threads.name_of(&m.from).unwrap_or(&m.from).to_string())
                        .collect();
                    (thread, kind, lines, names)
                })
                .collect();
            if !waiting.is_empty() {
                s.threads.mark_delivered_for(&body);
            }
            // A direct thread's lines are its conversation's, handed over as
            // they are: the words, by whom, with the account they came from.
            let talk: Vec<(String, Vec<TalkLine>)> = s
                .threads
                .take_direct_for(&body)
                .into_iter()
                .map(|(thread, lines)| {
                    let lines = lines
                        .into_iter()
                        .map(|m| TalkLine {
                            name: s.threads.name_of(&m.from).unwrap_or(&m.from).to_string(),
                            seq: m.seq,
                            from: m.from,
                            text: m.text,
                            account: m.account,
                            at_ms: m.at_ms,
                        })
                        .collect();
                    (thread, lines)
                })
                .collect();
            // The unread count comes with the reminder: the same per-thread
            // counts, summed, so the threads are not walked again for it.
            let (due, unread) = s
                .threads
                .unread_due(&body, phone::now_ms(), !waiting.is_empty());
            (waiting, talk, due, unread)
        });
        if let Some(due) = due {
            remind(npc_id, at_ms, due, sched, reach);
            told += 1;
        }
        for (thread, lines) in talk {
            // **Characters message; only people are conversed with.** A line
            // from a person opens a turn of the conversation with them, which
            // answers. A line from another character is something that
            // happened, told to the mind, which answers it or does not: two
            // conversations answering each other never end — Zen and a Drone
            // traded the same two lines every forty minutes for a day, four
            // decodes a round.
            let from_a_character = lines.iter().all(|l| minds.contains_key(&l.from));
            let (kind, salience) = match from_a_character {
                true => (
                    EventKind::Description {
                        text: lines
                            .iter()
                            .map(|l| format!("{}, on your phone: {}", l.name, l.text.trim()))
                            .collect::<Vec<_>>()
                            .join("\n"),
                    },
                    Salience::NORMAL,
                ),
                false => {
                    tracing::info!(
                        npc = npc_id,
                        thread = %thread,
                        lines = lines.len(),
                        "lines land for the character's conversation"
                    );
                    (EventKind::Talk { thread, lines }, Salience::URGENT)
                }
            };
            match (reach.here)(npc_id) {
                true => {
                    sched.deliver(npc_id, at_ms, salience, kind);
                }
                false => (reach.elsewhere)(npc_id, at_ms, salience, kind),
            }
            told += 1;
        }
        if waiting.is_empty() {
            continue;
        }
        // **A notice, not the message.** The words stay on the phone until the
        // character `read`s them, which is what marks them read — handing
        // them over here left them counted unread for ever by a character
        // that had answered them. One notice per thread: who wrote there last,
        // and how much now waits in all.
        for (thread, kind, messages, names) in waiting {
            // **A group does not get a character's attention unless it is
            // said to it by name** (`Message::to`): the rest of a group of six
            // would otherwise preempt whatever it was doing six times over a
            // conversation it is only one of the audience for.
            let to_me = messages
                .iter()
                .any(|m| m.to.as_deref() == Some(body.as_str()));
            let salience = match (kind, to_me) {
                (phone::Kind::Direct, _) | (phone::Kind::Group, true) => Salience::URGENT,
                (phone::Kind::Group, false) => Salience::NORMAL,
            };
            let (Some(last), Some(from)) = (messages.last(), names.last()) else {
                continue;
            };
            tracing::info!(
                npc = npc_id,
                thread = %thread,
                seq = last.seq,
                urgent = salience == Salience::URGENT,
                "a message is noticed on the character's phone"
            );
            let kind = EventKind::Message {
                thread: thread.clone(),
                from: from.clone(),
                unread,
            };
            match (reach.here)(npc_id) {
                true => {
                    sched.deliver(npc_id, at_ms, salience, kind);
                }
                false => (reach.elsewhere)(npc_id, at_ms, salience, kind),
            }
        }
        told += 1;
    }
    told
}

/// Remind a character what waits unread on its handset: as urgently as a
/// direct message when any of it was said to the character, as group talk
/// otherwise.
fn remind(npc_id: u64, at_ms: u64, due: Due, sched: &Scheduler, reach: &Reach) {
    let salience = match due.to_me {
        true => Salience::URGENT,
        false => Salience::NORMAL,
    };
    let waiting: usize = due.threads.iter().map(|(_, n)| n).sum();
    tracing::info!(
        npc = npc_id,
        unread = waiting,
        threads = due.threads.len(),
        urgent = due.to_me,
        "the character is reminded what waits unread"
    );
    let kind = EventKind::Unread {
        threads: due.threads,
    };
    match (reach.here)(npc_id) {
        true => {
            sched.deliver(npc_id, at_ms, salience, kind);
        }
        false => (reach.elsewhere)(npc_id, at_ms, salience, kind),
    }
}

/// What one moment of world time came to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Moment {
    /// Bodies that covered a leg.
    pub moved: usize,
    /// Rooms in which the building did something. Nearly always none: a room
    /// waits minutes between looks and a moment is half a second.
    pub stirred: usize,
    /// Lines the tower's clock said to the crew — a contact sighted, a hit
    /// taken. Counted apart from `stirred` because they come off the tower's
    /// state and not off the building's own doings.
    pub sounded: usize,
    /// Minds that were told something.
    pub told: usize,
    /// Minds handed something off a handset. Counted apart from `told` because
    /// the two travel by different routes — one off the map, one off the
    /// threads — and a moment where the room was silent and the phones were not
    /// is a real and different thing.
    pub messaged: usize,
}

impl Moment {
    /// Nothing moved and nobody was told. What most moments are, and what makes
    /// a large cast affordable.
    pub fn is_quiet(&self) -> bool {
        self.moved == 0 && self.told == 0
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::engine::event::EventKind;
    use crate::sim::phone::{Said, Who, ALL_MESSAGES};
    use crate::sim::seed::issue_handset;
    use crate::sim::upkeep::CONTACT_EVERY;
    use npc_map::world::Where;

    fn vault() -> Hosted {
        Hosted::load(
            "creators-vault",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../npc-map/maps"),
        )
        .expect("the shipped vault must load")
    }

    fn at(node: &str) -> Where {
        Where::new("vault-casting", node)
    }

    /// A world with `n` Makers in the green room, each bound to a mind, all
    /// caught up and grounded.
    fn crew(n: usize) -> (Hosted, Bindings, Scheduler) {
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(256);
        for i in 1..=n {
            let body = format!("m{i}");
            let npc_id = 100 + i as u64;
            h.with(|w| {
                w.enter(&body, format!("Maker-{i:02}"), at("green-room"))
                    .unwrap()
            });
            b.bind(npc_id, h.id(), &body).unwrap();
            s.wake(npc_id, 0, 0);
        }
        push(&h, &b, &s, &|_| 0, &Reach::everyone());
        (h, b, s)
    }

    /// What one mind is holding in its window.
    fn window(s: &Scheduler, npc_id: u64) -> Vec<String> {
        s.window_of(npc_id, |win| {
            win.turns().map(|t| t.text.clone()).collect::<Vec<_>>()
        })
        .unwrap_or_default()
    }

    /// Run every mind that is due, and give back what each read.
    fn run(s: &Scheduler, at_ms: u64) -> Vec<(u64, Vec<String>)> {
        s.due_now(at_ms)
            .into_iter()
            .filter_map(|id| {
                s.tick(id, at_ms, at_ms, |_, _| Vec::new())
                    .map(|r| (id, r.perceived))
            })
            .collect()
    }

    /// What a mind is holding after it has taken its turn.
    ///
    /// Pushing fills an inbox; a window fills when the mind is scheduled and
    /// drains it. The two are deliberately separate — perception is cheap and
    /// arrives whenever, thinking is expensive and happens on a tick — so a
    /// test that reads a window without letting the mind run is reading the
    /// wrong side of that line.
    fn read_window(s: &Scheduler, npc_id: u64) -> Vec<String> {
        run(s, 10_000_000);
        window(s, npc_id)
    }

    /// **What a body perceives is dated by the world's clock, not the map's step
    /// counter.** A turn stamped with the counter read as a minute past the
    /// epoch in every journal.
    #[test]
    fn perceived_events_are_stamped_with_the_characters_world_time() {
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(64);
        h.with(|w| w.enter("m1", "Maker-01", at("band-one")).unwrap());
        b.bind(1, h.id(), "m1").unwrap();
        s.wake(1, 0, 0);

        push(&h, &b, &s, &|id| 7_000_000 + id, &Reach::everyone());
        run(&s, 10_000_000);
        let stamps: Vec<u64> = s
            .window_of(1, |win| win.turns().map(|t| t.at_ms).collect())
            .unwrap();
        assert!(!stamps.is_empty());
        assert!(stamps.iter().all(|&at| at == 7_000_001), "{stamps:?}");
    }

    #[test]
    fn a_body_is_grounded_the_first_time_and_left_alone_after() {
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(64);
        h.with(|w| w.enter("m1", "Maker-01", at("band-one")).unwrap());
        b.bind(1, h.id(), "m1").unwrap();
        s.wake(1, 0, 0);

        assert_eq!(push(&h, &b, &s, &|_| 0, &Reach::everyone()), 1);
        assert!(read_window(&s, 1).iter().any(|t| t.starts_with("You are")));
        for _ in 0..10 {
            assert_eq!(
                push(&h, &b, &s, &|_| 0, &Reach::everyone()),
                0,
                "an idle body cost something"
            );
        }
    }

    #[test]
    fn a_body_with_no_mind_still_has_its_cursor_advanced() {
        // Otherwise the day it is bound to one, it is told a week at once.
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(64);
        h.with(|w| {
            w.enter("extra", "An Extra", at("green-room")).unwrap();
            w.enter("m1", "Maker-01", at("green-room")).unwrap();
        });
        b.bind(1, h.id(), "m1").unwrap();
        s.wake(1, 0, 0);

        push(&h, &b, &s, &|_| 0, &Reach::everyone());
        h.with(|w| w.say("m1", "something").unwrap());
        assert_eq!(
            push(&h, &b, &s, &|_| 0, &Reach::everyone()),
            0,
            "only the extra could have heard it"
        );
        // The extra's cursor moved with everyone else's, so binding it now
        // would start it at the present rather than at the beginning. Its
        // percept is composed afresh when asked, since nothing was shown it.
        assert!(h.peek("extra").events.is_empty(), "{:?}", h.peek("extra"));
    }

    /// **Only a body perceived here has a percept composed**: with m1's
    /// character running elsewhere, a push tells m2 alone, and m1's cursor
    /// still moves past what was said.
    #[test]
    fn a_push_composes_only_for_bodies_perceived_here() {
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(64);
        h.with(|w| {
            for (id, name) in [("m1", "Maker-01"), ("m2", "Maker-02"), ("m3", "Maker-03")] {
                w.enter(id, name, at("green-room")).unwrap();
            }
        });
        b.bind(1, h.id(), "m1").unwrap();
        b.bind(2, h.id(), "m2").unwrap();
        s.wake(1, 0, 0);
        s.wake(2, 0, 0);
        let only_two = |npc: u64| npc == 2;
        let reach = Reach {
            here: &only_two,
            elsewhere: &nobody_else,
        };
        push(&h, &b, &s, &|_| 0, &reach);
        h.with(|w| w.say("m3", "something").unwrap());
        assert_eq!(push(&h, &b, &s, &|_| 0, &reach), 1);
        assert!(h.peek("m1").events.is_empty(), "m1's cursor moved");
        assert!(
            h.peek("m1").percept.is_some(),
            "m1 was never shown a percept here"
        );
    }

    #[test]
    fn the_situation_arrives_before_what_happened_in_it() {
        let (h, b, s) = crew(2);
        h.with(|w| {
            w.say("m1", "the redoubt burned twice").unwrap();
            w.set_off("m1", at("band-one")).unwrap();
        });
        h.tick();
        push(&h, &b, &s, &|_| 0, &Reach::everyone());

        let turns = read_window(&s, 102);
        let here = turns.iter().position(|t| t.starts_with("You are"));
        let news = turns.iter().position(|t| t.contains("redoubt"));
        assert!(here.is_some() && news.is_some(), "{turns:?}");
        assert!(here < news, "{turns:?}");
    }

    #[test]
    fn a_mind_is_only_ever_standing_in_one_place() {
        let (h, b, s) = crew(1);
        for room in ["band-one", "relations", "watch", "core"] {
            h.with(|w| w.set_off("m1", at(room)).unwrap());
            h.tick();
            push(&h, &b, &s, &|_| 0, &Reach::everyone());
        }
        let standing: Vec<String> = read_window(&s, 101)
            .into_iter()
            .filter(|t| t.starts_with("You are"))
            .collect();
        assert_eq!(standing.len(), 1, "{standing:?}");
        assert!(standing[0].contains("lift"), "{standing:?}");
    }

    #[test]
    fn a_moment_that_moves_nobody_and_tells_nobody_is_quiet() {
        // The building's first look is minutes away, so the moment after a crew
        // walks in is genuinely still. That is the common case and is what makes
        // a large cast affordable.
        let (h, b, s) = crew(3);
        let m = advance(&h, &b, &s, &|_| 0);
        assert_eq!(
            m,
            Moment {
                moved: 0,
                stirred: 0,
                sounded: 0,
                told: 0,
                messaged: 0
            }
        );
        assert!(m.is_quiet());
    }

    /// **A contact reaches a mind standing in the tower, end to end**: the clock
    /// runs on the daemon's own moment, the klaxon is stirred, and the sweep
    /// carries it to the mind.
    #[test]
    fn a_contact_sighted_by_the_clock_reaches_a_mind_in_the_tower() {
        let h = Hosted::load(
            "battle-cities",
            concat!(env!("CARGO_MANIFEST_DIR"), "/../npc-map/maps"),
        )
        .expect("the shipped battle-cities must load");
        h.with(|w| {
            w.enter("c1", "Vael", Where::new("tower-redoubt", "foundry"))
                .unwrap()
        });
        h.with_sim(|s| s.tower.as_mut().unwrap().advance(CONTACT_EVERY));

        let m = advance(&h, &Bindings::new(), &Scheduler::new(64), &|_| 0);
        assert!(m.sounded > 0, "{m:?}");
        assert!(
            h.sim(|s| s
                .tower_decisions()
                .iter()
                .any(|d| d.what.contains("contact"))),
            "the contact was not put to the crew as a decision"
        );
    }

    /// **The whole point of the building, end to end.**
    ///
    /// Idle ticks are gone, so a Maker standing alone in a room has nothing to
    /// think about and never will unless the room gives it something. This is
    /// that path: the building says a thing, the sweep carries it, and the mind
    /// reads it and is woken to act on it.
    #[test]
    fn what_the_building_does_reaches_a_mind_standing_in_the_room() {
        let (h, b, s) = crew(1);
        run(&s, 0);
        h.with(|w| {
            w.stir(
                &at("green-room"),
                "The lights in the ceiling flicker and steady.",
                npc_map::salience::Weight::Note,
            )
            .unwrap()
        });

        assert_eq!(
            push(&h, &b, &s, &|_| 0, &Reach::everyone()),
            1,
            "nobody was told"
        );
        let woken = run(&s, 1);
        assert!(
            woken.iter().any(|(id, _)| *id == 101),
            "the room spoke and nothing woke to hear it"
        );
        let read = woken
            .iter()
            .find(|(id, _)| *id == 101)
            .map(|(_, lines)| lines.join(" "))
            .expect("ticked");
        assert!(read.contains("flicker and steady"), "{read}");
    }

    #[test]
    fn a_journey_advances_before_perception_is_taken() {
        // The ordering that matters: a body told where it set out from would be
        // acting on a room it has already left.
        let (h, b, s) = crew(1);
        h.with(|w| w.set_off("m1", at("band-one")).unwrap());

        let m = advance(&h, &b, &s, &|_| 0);
        assert_eq!(m.moved, 1);
        assert_eq!(m.told, 1);

        let here = read_window(&s, 101)
            .into_iter()
            .rfind(|t| t.starts_with("You are"))
            .expect("grounded");
        assert!(here.contains("band one"), "{here}");
    }

    /// **Both hear it; only the one asked is woken.**
    ///
    /// The mind spoken to has been asked something and takes a turn. The
    /// bystander has only been told what happened to somebody else: it keeps
    /// the line and reads it with whatever next wakes it, but takes no turn on
    /// it. Were it woken, every listener would answer every line and a talk
    /// between two would become one between the whole room.
    #[test]
    fn being_addressed_wakes_and_overhearing_waits_to_be_read() {
        let (h, b, s) = crew(3);
        run(&s, 0);
        h.with(|w| w.tell("m1", "m2", "get out of here").unwrap());
        push(&h, &b, &s, &|_| 0, &Reach::everyone());

        let woken = run(&s, 1);
        let ids: Vec<u64> = woken.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&102), "the addressed mind was not woken");
        assert!(!ids.contains(&103), "the bystander took a turn on it");
        let told = woken
            .iter()
            .find(|(who, _)| *who == 102)
            .map(|(_, lines)| lines.join(" "))
            .expect("ticked");
        assert!(told.contains("to you"), "{told}");

        // Not lost: the next thing that wakes the bystander finds it there,
        // read as something watched happen to somebody else.
        s.deliver(
            103,
            2,
            Salience::NORMAL,
            EventKind::Description {
                text: "The lights flicker.".into(),
            },
        );
        let later = run(&s, 2);
        let read = later
            .iter()
            .find(|(who, _)| *who == 103)
            .map(|(_, lines)| lines.join(" "))
            .expect("the bystander was woken by the description");
        assert!(read.contains("get out of here"), "{read}");
        assert!(!read.contains("to you"), "{read}");
    }

    #[test]
    fn a_mind_in_another_room_is_told_nothing_that_was_said() {
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(64);
        h.with(|w| {
            w.enter("m1", "Maker-01", at("green-room")).unwrap();
            w.enter("out", "Maker-09", at("ring-south")).unwrap();
        });
        b.bind(1, h.id(), "m1").unwrap();
        b.bind(9, h.id(), "out").unwrap();
        s.wake(1, 0, 0);
        s.wake(9, 0, 0);
        push(&h, &b, &s, &|_| 0, &Reach::everyone());

        h.with(|w| w.say("m1", "the redoubt burned twice").unwrap());
        push(&h, &b, &s, &|_| 0, &Reach::everyone());
        assert!(
            !window(&s, 9).iter().any(|t| t.contains("redoubt")),
            "it carried through a wall: {:?}",
            window(&s, 9)
        );
    }

    #[test]
    fn only_the_minds_something_happened_to_are_told_anything() {
        // The cost of a moment is the number of minds it touched, not the
        // population — which is what makes a large cast affordable at all.
        let h = vault();
        let b = Bindings::new();
        let s = Scheduler::new(256);
        let rooms = ["band-one", "band-two", "green-room", "watch"];
        for i in 1..=16u64 {
            let body = format!("m{i:02}");
            h.with(|w| {
                w.enter(&body, format!("Maker-{i:02}"), at(rooms[i as usize % 4]))
                    .unwrap()
            });
            b.bind(i, h.id(), &body).unwrap();
            s.wake(i, 0, 0);
        }
        push(&h, &b, &s, &|_| 0, &Reach::everyone());

        h.with(|w| w.say("m01", "somebody should look at the redoubt").unwrap());
        let told = push(&h, &b, &s, &|_| 0, &Reach::everyone());
        assert!(told > 0, "nobody heard it");
        assert!(told < 8, "one utterance reached {told} of 16 minds");
    }

    #[test]
    fn a_mind_is_only_told_things_once() {
        let (h, b, s) = crew(2);
        h.with(|w| w.say("m1", "once").unwrap());
        assert_eq!(push(&h, &b, &s, &|_| 0, &Reach::everyone()), 1);
        assert_eq!(
            push(&h, &b, &s, &|_| 0, &Reach::everyone()),
            0,
            "told again"
        );
        assert_eq!(
            read_window(&s, 102)
                .iter()
                .filter(|t| t.contains("once"))
                .count(),
            1
        );
    }

    #[test]
    fn one_body_can_be_pushed_on_its_own_without_disturbing_the_others() {
        // What a tool act needs: the character that just moved is told at once,
        // rather than waiting for the world's next moment.
        let (h, b, s) = crew(3);
        h.with(|w| w.say("m1", "for the room").unwrap());

        assert!(push_one(&h, &s, 102, "m2", &|_| 0));
        assert!(read_window(&s, 102)
            .iter()
            .any(|t| t.contains("for the room")));
        assert!(
            !window(&s, 103).iter().any(|t| t.contains("for the room")),
            "the third mind was told too"
        );
        // And the rest of the sweep still finds it waiting.
        assert_eq!(push(&h, &b, &s, &|_| 0, &Reach::everyone()), 1);
    }

    /// **A person's direct line is handed to the character's conversation as
    /// the line itself, through the reach when it runs elsewhere** — a `Talk`,
    /// never a notice for the mind. Its own member's copy of the world shows
    /// it the room; only this world holds its threads.
    #[test]
    fn a_direct_line_goes_to_the_conversation_through_the_reach() {
        let (h, b, s) = crew(2);
        run(&s, 0);
        h.with_sim(|sim| {
            issue_handset(sim, "m1", "Maker-01");
            issue_handset(sim, "m2", "Maker-02");
            let id = sim
                .threads
                .reach(&Who::new("u_john", "John"), &Who::new("m2", "Maker-02"));
            sim.threads
                .send_on(&id, "u_john", Said::words("Come up when you can."))
                .unwrap();
        });
        h.with(|w| w.say("m1", "for the room").unwrap());
        let elsewhere = Mutex::new(Vec::new());
        let tell = |npc: u64, _: u64, salience: Salience, kind: EventKind| {
            elsewhere.lock().unwrap().push((npc, salience, kind));
        };
        let reach = Reach {
            here: &|npc| npc != 102,
            elsewhere: &tell,
        };
        advance_for(&h, &b, &s, &|_| 0, &reach, true);
        assert_eq!(s.inbox_depth(102), Some(0), "nothing reached it here");
        let told = elsewhere.into_inner().unwrap();
        assert_eq!(told.len(), 1, "{told:?}");
        let (npc, salience, kind) = &told[0];
        assert_eq!((*npc, *salience), (102, Salience::URGENT));
        let EventKind::Talk { thread, lines } = kind else {
            panic!("a direct line is a Talk: {kind:?}");
        };
        assert!(thread.starts_with("dm:"), "{thread}");
        assert_eq!(
            lines
                .iter()
                .map(|l| (l.seq, l.from.as_str(), l.name.as_str(), l.text.as_str()))
                .collect::<Vec<_>>(),
            [(1, "u_john", "John", "Come up when you can.")]
        );
        assert_eq!(
            h.sim(|sim| sim.unread_on_phone_for("m2")),
            Vec::<String>::new(),
            "a direct line is never the mind's to read"
        );
    }

    /// **Characters message; only people are conversed with.** A direct line
    /// from another character is told to the mind as something that happened
    /// — the words, by whom — and opens no turn of a conversation: two
    /// conversations answering each other never end.
    #[test]
    fn a_characters_direct_line_is_told_to_the_mind() {
        let (h, b, s) = crew(2);
        run(&s, 0);
        h.with_sim(|sim| {
            issue_handset(sim, "m1", "Maker-01");
            issue_handset(sim, "m2", "Maker-02");
            let id = sim
                .threads
                .reach(&Who::new("m1", "Maker-01"), &Who::new("m2", "Maker-02"));
            sim.threads
                .send_on(&id, "m1", Said::words("Come up when you can."))
                .unwrap();
        });
        let elsewhere = Mutex::new(Vec::new());
        let tell = |npc: u64, _: u64, salience: Salience, kind: EventKind| {
            elsewhere.lock().unwrap().push((npc, salience, kind));
        };
        let reach = Reach {
            here: &|npc| npc != 102,
            elsewhere: &tell,
        };
        advance_for(&h, &b, &s, &|_| 0, &reach, true);
        let told = elsewhere.into_inner().unwrap();
        assert_eq!(
            told,
            [(
                102,
                Salience::NORMAL,
                EventKind::Description {
                    text: "Maker-01, on your phone: Come up when you can.".into()
                }
            )]
        );
    }

    /// **What a notice names, `read` is offered**, and reading it is what
    /// ends it: noticed, the group is readable by the name the notice gave;
    /// read, nothing on the phone is offered and nothing waits.
    #[test]
    fn a_noticed_group_line_is_readable_until_it_is_read() {
        let (h, b, s) = crew(2);
        run(&s, 0);
        h.with_sim(|sim| {
            issue_handset(sim, "m1", "Maker-01");
            issue_handset(sim, "m2", "Maker-02");
            let id = sim.threads.open_group(
                "the bench",
                &[Who::new("m1", "Maker-01"), Who::new("m2", "Maker-02")],
            );
            sim.threads
                .send_on(&id, "m1", Said::words("Come up."))
                .unwrap();
        });
        advance(&h, &b, &s, &|_| 0);
        assert_eq!(
            h.sim(|sim| sim.unread_on_phone_for("m2")),
            [ALL_MESSAGES, "the bench"]
        );
        h.with_sim(|sim| sim.threads.read("m2", "the bench").unwrap());
        assert!(h.sim(|sim| sim.unread_on_phone_for("m2")).is_empty());
        assert_eq!(h.sim(|sim| sim.threads.waiting_for("m2")), 0);
    }

    /// **A group line said to one member is urgent for that member alone**;
    /// the rest of the group stays ordinary. Each is told once for the
    /// thread, with what waits — never the words, which wait to be read.
    #[test]
    fn a_group_line_said_to_one_member_is_urgent_for_that_member() {
        let (h, b, s) = crew(3);
        run(&s, 0);
        h.with_sim(|sim| {
            issue_handset(sim, "m1", "Maker-01");
            issue_handset(sim, "m2", "Maker-02");
            issue_handset(sim, "m3", "Maker-03");
            let id = sim.threads.open_group(
                "the bench",
                &[
                    Who::new("m1", "Maker-01"),
                    Who::new("m2", "Maker-02"),
                    Who::new("m3", "Maker-03"),
                ],
            );
            let mut said_to = Said::words("Maker-02, come up");
            said_to.to = Some("m2".into());
            sim.threads.send_on(&id, "m1", said_to).unwrap();
            sim.threads
                .send_on(&id, "m1", Said::words("anyone?"))
                .unwrap();
        });
        let elsewhere = Mutex::new(Vec::new());
        let tell = |npc: u64, _: u64, salience: Salience, kind: EventKind| {
            if let EventKind::Message { from, unread, .. } = kind {
                elsewhere
                    .lock()
                    .unwrap()
                    .push((npc, from, unread, salience));
            }
        };
        let reach = Reach {
            here: &|_| false,
            elsewhere: &tell,
        };
        advance_for(&h, &b, &s, &|_| 0, &reach, true);
        let mut told = elsewhere.into_inner().unwrap();
        told.sort_by_key(|t| t.0);
        assert_eq!(
            told,
            [
                (102, "Maker-01".to_string(), 2, Salience::URGENT),
                (103, "Maker-01".to_string(), 2, Salience::NORMAL),
            ]
        );
        assert_eq!(
            h.sim(|s| s.threads.waiting_for("m2")),
            2,
            "noticed is not read"
        );
    }

    #[test]
    fn pushing_a_body_with_nothing_to_say_reports_it_rather_than_delivering() {
        let (h, _b, s) = crew(1);
        assert!(!push_one(&h, &s, 101, "m1", &|_| 0));
    }

    #[test]
    fn a_delta_for_a_retired_mind_is_spent_rather_than_left_to_replay() {
        // The mind is gone from the scheduler but the body is still in the
        // world. If the cursor did not move, every later sweep would rebuild
        // the same delta for ever.
        let (h, b, s) = crew(2);
        s.retire(102);
        h.with(|w| w.say("m1", "into the void").unwrap());

        push(&h, &b, &s, &|_| 0, &Reach::everyone());
        assert!(h.peek("m2").is_empty(), "the cursor was left behind");
    }

    #[test]
    fn nothing_a_mind_reads_carries_the_shape_of_the_machinery() {
        let (h, b, s) = crew(3);
        h.with(|w| {
            w.tell("m1", "m2", "you have the redoubt").unwrap();
            w.set_off("m3", at("band-one")).unwrap();
        });
        advance(&h, &b, &s, &|_| 0);

        for npc_id in [101, 102, 103] {
            for line in window(&s, npc_id) {
                for leak in [
                    "vault-casting",
                    "green-room",
                    "Happening",
                    "Witnessed",
                    "Some(",
                    "npc_id",
                    "{",
                    "}",
                ] {
                    assert!(!line.contains(leak), "leaked {leak:?}: {line}");
                }
            }
        }
    }

    #[test]
    fn only_the_situation_claims_a_band() {
        // Read straight off the delta: this is about what `carried` produces,
        // not about anything downstream of it.
        let (h, _b, _s) = crew(2);
        h.with(|w| {
            w.say("m1", "the redoubt burned twice").unwrap();
            w.set_off("m1", at("band-one")).unwrap();
        });
        h.tick();

        let delta = h.peek("m2");
        let events = h.with_both(|w, s| carried(w, s, &delta));
        assert!(events.len() > 1, "nothing to tell apart");
        for e in &events {
            match e.kind {
                EventKind::Situation { .. } => assert!(e.kind.replaces().is_some()),
                _ => assert!(e.kind.replaces().is_none(), "{:?} superseded", e.kind),
            }
        }
    }
}
