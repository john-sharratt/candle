//! The world's state that is not its shape.
//!
//! `npc_map` says where everybody is and what they are holding. This says
//! everything else a tool needs in order to do something: what a body carries,
//! what machines stand in a room, what can be dug out of the ground, what is
//! shooting, what the tower can afford, and the small durable things — promises,
//! orders, verdicts — that let a mission outlive a conversation.
//!
//! # No spatial simulation
//!
//! There is no geometry here, no distance, no line of sight, no facing. A room
//! is a string and two bodies in one are simply in it. That is deliberate: the
//! map already carries the only spatial fact the catalogue asks about — *is it
//! here* — and everything finer would be a model nothing reads, which is the
//! same defect as a parameter formula code cannot branch on.
//!
//! # A world instantiates only what it is
//!
//! The vault has terminals, orders and verdicts and no hostiles, no seams and no
//! tower. Battle Cities has all of it. Nothing declares that: **an absent facet
//! is an empty live set**, and the catalogue already drops a tool whose required
//! argument has nothing to choose from.
//!
//! So `engage` is not "disabled in the vault" — it is unreachable there, because
//! nothing in the vault can be engaged. One rule, no configuration, and no way
//! for a capability list to disagree with what the world actually holds.
//!
//! # Determinism
//!
//! Every collection here is ordered, every seed is explicit, and nothing reads a
//! clock or a random source. Two runs of the same seed produce byte-identical
//! state, which is what makes the tool tests able to assert a live set rather
//! than assert that one is plausible.

pub mod agenda;
pub mod bench;
pub mod built;
pub mod decisions;
pub mod device;
pub mod directed;
pub mod field;
pub mod findings;
pub mod house;
pub mod item;
pub mod kept_steps;
pub mod ledger;
pub mod light_show;
pub mod missing;
pub mod mission_threads;
pub mod missions;
pub mod operation_names;
pub mod operations;
pub mod orders;
pub mod phone;
pub mod posting;
pub mod purpose;
pub mod reading;
pub mod record;
pub mod seed;
pub mod shelf;
pub mod terminals;
pub mod tower;
pub mod unread;
pub mod upkeep;

use std::collections::{BTreeMap, BTreeSet};
use std::iter;

use serde::{Deserialize, Serialize};

use crate::engine::mission::bank::Duty;
use crate::engine::mission_acts::REPORT_DONE;
use bench::Benches;
use device::Devices;
use field::{Field, Resource};
use item::Pack;
use ledger::Ledger;
use missions::{MissionMaterial, Missions};
use tower::Tower;

/// Everything about a world that is not its map.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sim {
    packs: BTreeMap<String, Pack>,
    /// The documents open at a bench, uncommitted — see [`bench`].
    pub bench: Benches,
    pub devices: Devices,
    pub field: Field,
    pub ledger: Ledger,
    /// Which character is carrying which mission — see [`missions`].
    ///
    /// `serde(default)` because saved worlds predate the mission system, and a
    /// world that loads with no missions is one where nobody has been given a
    /// task yet — the correct reading of an absent field, not a migration.
    #[serde(default)]
    pub missions: Missions,
    /// Whether the command table is open — handing out missions and calling
    /// characters with none to come and take one. The default is set as a world
    /// is hosted, not here: a fresh world comes up **open** so its cast has work,
    /// and an operator's shut, being world state, is in the world's records and
    /// keeps it closed across a reboot — see [`crate::authority::beat`].
    /// `serde(default)` covers a saved world from before the field existed.
    #[serde(default)]
    pub table_open: bool,
    /// What the world is made of, as the Makers hold it — see [`record`].
    pub record: record::Record,
    /// Every conversation carried on a handset — see [`phone`]. Kept under
    /// `phone`: the threads a world kept by members' names are not read.
    #[serde(rename = "phone", default)]
    pub threads: phone::Threads,
    /// Words left at a place for whoever comes by — see [`posting`].
    ///
    /// `serde(default)` because saved worlds predate it, and a world that loads
    /// with no postings is a world where nobody has written anything yet, which
    /// is the correct reading of an absent field rather than a migration.
    #[serde(default)]
    pub postings: posting::Postings,
    /// Everybody a phone could reach: their id, and the name they go by.
    ///
    /// Not derived from who is standing where: the point of a handset is that
    /// it reaches somebody who is nowhere near, so the set has to come from the
    /// cast rather than from the room.
    #[serde(rename = "contacts", default)]
    roster: Vec<phone::Who>,
    /// Purposes the acts just performed left for conversations, taken by the
    /// authority as each act lands — see [`purpose`]. Never kept: an act's
    /// purpose is handed on in the same hold that performed it.
    #[serde(skip)]
    pub purposes: Vec<purpose::Purpose>,
    /// Absent in a world with no tower — the vault has none, and Keeper's whole
    /// vocabulary goes with it.
    pub tower: Option<Tower>,
    /// `area/node` → the tools the parts standing there declare.
    ///
    /// Read straight off the map at seed time. What makes an act reachable is
    /// the part that offers it, and a part offers a tool whether or not it also
    /// has states to be put into.
    part_tools: BTreeMap<String, Vec<String>>,
    /// Where a recall lands, if this world has anywhere to muster from.
    home: Option<String>,
    /// The bodies that move by attention rather than on foot — a personality
    /// with `moves: attention`, as Zen is the moon and changes its focus rather
    /// than walking its corridors (`docs/zen_moon_mind.md` §3.2). Such a body
    /// `focus`es on any room at once, and neither walks nor rides the lift.
    #[serde(default)]
    attending: BTreeSet<String>,
    /// What the last survey of each room found — see [`findings`].
    #[serde(default)]
    pub findings: findings::Findings,
    /// Every change the world's builders made to its map, in order
    /// (`docs/zen_moon_mind.md` §14) — laid over the authored map again
    /// whenever the world is loaded, so what was built stands across a
    /// restart and on every member. See [`built`].
    #[serde(default)]
    pub built: built::Built,
    /// What the mirrored home is set up for, and its table — see [`house`].
    #[serde(default)]
    pub house: house::House,
    /// The house's devices as a mind with no body reaches them, and what each
    /// such mind is connected to — see [`terminals`].
    #[serde(default)]
    pub terminals: terminals::Terminals,
    /// The house's light show: its timeline, the room before it, and whether
    /// the lights follow the music — see [`light_show`].
    #[serde(default)]
    pub lights: light_show::LightShow,
}

impl Sim {
    /// Mark `body` as moving by attention, or not — see `attending`.
    pub fn set_attends(&mut self, body: &str, attends: bool) {
        match attends {
            true => self.attending.insert(body.to_string()),
            false => self.attending.remove(body),
        };
    }

    /// Whether `body` moves by attention rather than on foot.
    pub fn attends(&self, body: &str) -> bool {
        self.attending.contains(body)
    }

    pub fn new() -> Sim {
        Sim::default()
    }

    // ---- what a body carries ----

    /// A body's pack, empty rather than absent for one that has never held
    /// anything. "Carrying nothing" and "not a body" are the same to every
    /// caller, and an `Option` here would make every call site say so twice.
    pub fn pack(&self, body: &str) -> &Pack {
        static EMPTY: std::sync::OnceLock<Pack> = std::sync::OnceLock::new();
        self.packs
            .get(body)
            .unwrap_or_else(|| EMPTY.get_or_init(Pack::new))
    }

    pub fn pack_mut(&mut self, body: &str) -> &mut Pack {
        self.packs.entry(body.to_string()).or_default()
    }

    /// Move something between bodies, all or nothing.
    ///
    /// `Err` carries what went wrong in the second person, because it is going
    /// to be read by the character that tried it.
    pub fn hand_over(
        &mut self,
        from: &str,
        to: &str,
        name: &str,
        count: u32,
    ) -> Result<item::Item, String> {
        let Some(held) = self.pack(from).by_name(name).cloned() else {
            return Err(format!("You are not carrying {name}."));
        };
        if count == 0 {
            return Err("Handing over none of something is not handing it over.".into());
        }
        let Some(moved) = self.pack_mut(from).take(&held.id, count) else {
            return Err(format!(
                "You have {} {}, not {count}.",
                held.count, held.name
            ));
        };
        self.pack_mut(to).add(moved.clone());
        Ok(moved)
    }

    /// Whether anybody in this world carries anything. What keeps `give`,
    /// `equip` and `use` out of a world with no items in it at all.
    pub fn has_packs(&self) -> bool {
        self.packs.values().any(|p| !p.is_empty())
    }

    // ---- live sets ----
    //
    // Each of these answers "what may this argument be, for this body, standing
    // here". An empty answer drops the parameter when it is optional and the
    // whole tool when it is required, which is how a world without a facet ends
    // up without the tools that need it.

    /// `give.what`, `use.what` and the rest of the pack-bound arguments.
    pub fn carried(&self, body: &str) -> Vec<String> {
        self.pack(body).names()
    }

    pub fn equippable(&self, body: &str) -> Vec<String> {
        self.pack(body).equippable()
    }

    pub fn usable(&self, body: &str) -> Vec<String> {
        self.pack(body).usable()
    }

    /// `operate.what`.
    pub fn operable(&self, place: &str) -> Vec<String> {
        self.devices.operable_at(place)
    }

    /// The station standing at an instance id, if the map placed one there.
    ///
    /// The id is the map's own per-instance id ([`npc_map::PartInstance::id`]),
    /// which the seed keys every device by — so a route addressing one placed
    /// station of several in a room reaches exactly that one, independent of its
    /// neighbours. `None` for an id no placement mints, which is how a stale or
    /// forged id is refused rather than resolving to something nearby.
    pub fn station(&self, instance_id: &str) -> Option<&device::Device> {
        self.devices.get(instance_id)
    }

    /// The mutable half of [`Self::station`], for the act that changes one.
    pub fn station_mut(&mut self, instance_id: &str) -> Option<&mut device::Device> {
        self.devices.get_mut(instance_id)
    }

    /// `operate.mode` — the dependent one, which needs to know what was chosen.
    pub fn modes_of(&self, place: &str, what: &str) -> Vec<String> {
        self.devices.modes_of(place, what)
    }

    /// Every mode of every machine here, deduplicated and ordered.
    ///
    /// What the grammar's `mode` branch is built from, because that branch is
    /// built once per situation and not once per device. It is a *narrowing* —
    /// a body on the rampart may write "locked" and be refused by the turret
    /// rather than by the tree — and the honest half of a dependent binding the
    /// trie could express and the current front end does not.
    ///
    /// # A machine is not offered the state it is already in
    ///
    /// [`crate::sim::device::Device::set`] accepts any mode the machine admits,
    /// including the one it currently holds — so setting the accession desk to
    /// `reading` while it is already `reading` succeeds, changes nothing, and
    /// reports *"You set the accession desk to reading."* A character has no
    /// way to see it was already there, so nothing discourages a fourth attempt:
    /// measured live, three in a row.
    ///
    /// That is the same defect as `read` above and as the channel `invite`
    /// (see [`Self::invitable_for`]) — an act the grammar offers that cannot
    /// accomplish anything — and it leaves the same way. A mode is offered only
    /// while some machine here both admits it *and* is not already in it.
    ///
    /// Still a narrowing rather than a guarantee, for the reason above: the
    /// branch is per situation, not per device, so a room holding a desk in
    /// `reading` and a door in `open` still offers both words and the act
    /// checks the pairing. What it can no longer do is offer a state nothing
    /// here could move into.
    pub fn modes_here(&self, place: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for d in self.devices.at(place) {
            for m in &d.modes {
                if m.eq_ignore_ascii_case(&d.mode) {
                    continue;
                }
                if !out.contains(m) {
                    out.push(m.clone());
                }
            }
        }
        out
    }

    /// `creator_present.what` — this body's own finished work: the documents
    /// its open mission and the one it closed last write, where the record
    /// holds them filed.
    ///
    /// **Presenting is of a thing, by its name.** Left free, the field took
    /// whatever a Maker meant to say: one with its report to hand in wrote the
    /// whole report into it, six times, and was told six times that there was
    /// nothing by that name. Bound to its own filed work, a Maker with nothing
    /// filed is not offered the chair at all, and the table's `report_done` is
    /// where a report goes.
    pub fn presentable(&self, body: &str) -> Vec<String> {
        let documents: Vec<&str> = [self.missions.active(body), self.missions.last_closed(body)]
            .into_iter()
            .flatten()
            .filter_map(|m| m.work.as_ref().map(|w| w.writes.as_str()))
            .collect();
        self.record
            .iter()
            .filter(|i| i.state == record::State::Filed)
            .filter(|i| {
                i.path
                    .as_deref()
                    .is_some_and(|p| documents.iter().any(|d| d.eq_ignore_ascii_case(p)))
            })
            .map(|i| i.name.clone())
            .collect()
    }

    /// `read.what` — what there is here with something on it this body has not
    /// seen.
    ///
    /// # Machines are not readable, and offering them was the whole bug
    ///
    /// This returned every device in the room. A `Device` holds no text — its
    /// only content is the mode it is switched to — so `read` answered with
    /// that, and *"You read the accession desk. It stands at `reading`."* was
    /// forty-seven of fifty acts in a live feed. The act reported success,
    /// returned nothing a character could use, and `body::ANSWERS` brought the
    /// character straight back to use it, so it read the same thing again.
    ///
    /// Nothing about that was fixable in the prose. A machine is *operated*,
    /// and what a station is holding belongs to the body holding it; neither is
    /// a text. So machines are gone from here, and what is left is the store
    /// that actually holds words at a place — see [`posting`].
    ///
    /// # Bound to the reader, so the act can run out
    ///
    /// The set is what this body has **not read**, not what is here. A board
    /// somebody has already read offers them nothing, so the empty-set rule
    /// takes `read` out of the grammar rather than leaving an act that can be
    /// re-emitted for the same answer for ever. That is the same discipline
    /// every other closed set here follows, and it is what makes the loop
    /// unrepresentable instead of merely discouraged.
    pub fn readable_at(&self, place: &str, who: &str) -> Vec<String> {
        let mut out = self.postings.unread_names_at(place, who);
        // The orders keep their own cursor, for the same reason a board does:
        // they read the same every time, so offering them unconditionally is
        // the same act-that-returns-nothing loop in a different costume. See
        // [`ledger::Ledger::unheld_unseen_by`].
        if self.ledger.unheld_unseen_by(who).is_some() && !out.iter().any(|n| n.contains("board")) {
            out.push("the standing orders".to_string());
        }
        out
    }

    /// `post_notice.on` — the surfaces here words can be left on.
    ///
    /// Everything standing here regardless of what is on it, unlike
    /// [`Sim::readable_at`]: a blank board is the one you most want to write on
    /// and the one there is nothing to read on.
    pub fn postable_at(&self, place: &str) -> Vec<String> {
        self.postings.postable_names_at(place)
    }

    /// Leave words on a surface, standing it up if the map never named one.
    pub fn post(&mut self, at: &str, name: &str, by: &str, text: &str) {
        self.postings.post(at, name, by, text);
    }

    /// `claim.what` — what a body standing here can take and hold.
    ///
    /// Two unlike things, deliberately in one set: the machines that are worked
    /// exclusively, and the orders lying unheld on a board. A character does not
    /// distinguish them — both are *taking something on* — and splitting them
    /// would be two tools for one act.
    ///
    /// **A body the world gives no orders takes none off the board.**
    pub fn claimable_at(&self, place: &str, body: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .devices
            .at(place)
            .into_iter()
            .filter(|d| d.claimable && d.working)
            .map(|d| d.name.clone())
            .collect();
        if !self.missions.is_unordered(body) {
            out.extend(self.ledger.unheld());
        }
        out
    }

    /// Stand a body ordered or unordered ([`Missions::set_unordered`]); an
    /// unordered one puts back on the board every order it was holding.
    pub fn set_unordered(&mut self, body: &str, unordered: bool) {
        self.missions.set_unordered(body, unordered);
        if unordered {
            while self.ledger.give_back(body).is_some() {}
        }
    }

    /// `gather.what`.
    pub fn extractable(&self, place: &str) -> Vec<String> {
        self.field.extractable_at(place)
    }

    /// `engage.target`.
    pub fn hostiles(&self, place: &str) -> Vec<String> {
        self.field.hostiles_at(place)
    }

    /// Whether an act is reachable from a place because a part there offers it.
    ///
    /// **The map is what decides, through the tools its parts declare.** Not
    /// the device list — a part becomes a device only if it has *modes*, and a
    /// bridge console has none: it is worked by being spoken to, not by being
    /// put into a state. Reading availability off the devices therefore silently
    /// lost every station whose whole job is one act, which is most of them.
    ///
    /// A world that grows a second kind of fabricator, or moves the console,
    /// needs no change here: it declares the tool on the part and the act
    /// arrives with it.
    pub fn part_offers(&self, place: &str, tool: &str) -> bool {
        self.part_tools
            .get(place)
            .is_some_and(|ts| ts.iter().any(|t| t == tool))
    }

    /// Whether this body is carrying a handset.
    ///
    /// The one gate on every messaging act. Nothing else needs to know: an
    /// empty thread list is what removes them, and this is why it is empty.
    pub fn has_phone(&self, body: &str) -> bool {
        self.pack(body).has(phone::PHONE)
    }

    /// `message.to` — the threads this character has, as it names them.
    /// Empty without a handset.
    pub fn threads_for(&self, body: &str) -> Vec<String> {
        match self.has_phone(body) {
            true => self.threads.names_for(body),
            false => Vec::new(),
        }
    }

    /// `message.to` once it has said how it goes — the threads of `kind` this
    /// character has: the people it talks to alone, or its channels and
    /// groups. Empty without a handset.
    pub fn threads_of_kind_for(&self, body: &str, kind: phone::Kind) -> Vec<String> {
        match self.has_phone(body) {
            true => self.threads.names_of_kind_for(body, kind),
            false => Vec::new(),
        }
    }

    /// `read.what`, off the phone — each group or channel with something
    /// unread for this character, led by `messages` for all of them at once.
    /// Empty without a handset, or with nothing unread. A direct thread is
    /// never here: its lines are its conversation's.
    pub fn unread_on_phone_for(&self, body: &str) -> Vec<String> {
        if !self.has_phone(body) {
            return Vec::new();
        }
        let unread: Vec<String> = self
            .threads
            .unread_threads(body)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        match unread.is_empty() {
            true => unread,
            false => iter::once(phone::ALL_MESSAGES.to_string())
                .chain(unread)
                .collect(),
        }
    }

    /// `reply.to` on the main loop — the groups and channels where somebody
    /// else spoke last. Empty without a handset. A direct thread's party is
    /// answered by its conversation.
    pub fn awaiting_for(&self, body: &str) -> Vec<String> {
        match self.has_phone(body) {
            true => self.threads.awaiting_names_for(body),
            false => Vec::new(),
        }
    }

    /// `sign_off.to` on the main loop — the groups this character can leave:
    /// its own, less the world's standing channels, which there is no way
    /// back to. A direct thread is never left.
    pub fn leavable_for(&self, body: &str) -> Vec<String> {
        if !self.has_phone(body) {
            return Vec::new();
        }
        self.threads
            .groups_of(body)
            .into_iter()
            .filter(|t| !t.permanent)
            .map(|t| t.as_named_to(body))
            .collect()
    }

    /// `invite.to` — the groups somebody could actually be brought into: its
    /// own, less the ones every contact is **already on**. A direct thread
    /// takes no third member, and the channel holds the whole cast, so
    /// neither is ever offered; a character with neither has nowhere to
    /// invite anybody, which takes `invite` out of the grammar.
    pub fn invitable_for(&self, body: &str) -> Vec<String> {
        if !self.has_phone(body) {
            return Vec::new();
        }
        let who = self.contact_ids_for(body);
        self.threads
            .groups_of(body)
            .into_iter()
            .filter(|t| who.iter().any(|w| !t.has(w)))
            .map(|t| t.as_named_to(body))
            .collect()
    }

    /// `invite.who` — who could be brought into **any** conversation this
    /// character could bring somebody into.
    ///
    /// # Why this is not [`Self::contacts_for`]
    ///
    /// `invite` takes two arguments and they are not independent: a thread, and
    /// somebody to put on it. A flat grammar states each arm on its own, so
    /// narrowing them separately says "these threads have room" and "these
    /// people are reachable" — and lets the character pick a thread and a
    /// person already on it. Measured after the thread set was narrowed: five
    /// more `"X is already on it."`, from the pairing rather than from either
    /// half.
    ///
    /// The conservative intersection is what a flat grammar can state
    /// truthfully: offer only people who are on **none** of the threads on
    /// offer, and every pair the character can name is a pair that works. It
    /// gives up some legal combinations — somebody on one of two threads could
    /// have been invited to the other — and that is the right trade here, where
    /// a refusal a character cannot foresee is worth more than a call it never
    /// gets to make.
    pub fn invitees_for(&self, body: &str) -> Vec<String> {
        let threads = self.invitable_for(body);
        if threads.is_empty() {
            return Vec::new();
        }
        self.roster
            .iter()
            .filter(|w| self.contact_ids_for(body).contains(&w.id))
            .filter(|w| {
                self.threads
                    .groups_of(body)
                    .into_iter()
                    .filter(|t| threads.contains(&t.as_named_to(body)))
                    .all(|t| !t.has(&w.id))
            })
            .map(|w| w.name.clone())
            .collect()
    }

    /// `reach_out.to`, `open_group.with` — who could be reached and has no
    /// conversation of their own with this character yet.
    ///
    /// **Everybody the world writes down, less the people already reachable a
    /// shorter way.** Offering somebody you are already talking to under
    /// `reach_out` is offering a choice whose right answer is the other act.
    ///
    /// # "Already talking to" means a *direct* thread, not any thread
    ///
    /// This asked whether the two shared any conversation at all, which was the
    /// same question while the only way to share one was to have started it.
    /// [`phone::CHANNEL`] made every character share a thread with every other
    /// character on arrival — so the answer became "everybody", this returned
    /// empty for the whole cast, and the ordinary empty-set rule took
    /// `reach_out`, `invite` and `open_group` out of the grammar completely.
    /// The cast would have gained a channel and lost the ability to say
    /// anything to one person in private.
    ///
    /// A direct thread is the right test because it is exactly what
    /// [`phone::Threads::reach`] would find: being on a channel with fifty
    /// people is not having a conversation with any of them.
    pub fn contacts_for(&self, body: &str) -> Vec<String> {
        self.contacts(body).map(|w| w.name.clone()).collect()
    }

    /// [`Self::contacts_for`], by id.
    pub fn contact_ids_for(&self, body: &str) -> Vec<String> {
        self.contacts(body).map(|w| w.id.clone()).collect()
    }

    fn contacts<'a>(&'a self, body: &'a str) -> impl Iterator<Item = &'a phone::Who> + 'a {
        let has = self.has_phone(body);
        self.roster
            .iter()
            .filter(move |w| has && w.id != body)
            .filter(move |w| self.threads.direct_between(body, &w.id).is_none())
    }

    /// The id of the somebody on the roster called `name`, as a character
    /// names them in a call.
    pub fn roster_id(&self, name: &str) -> Option<&str> {
        let want = name.trim();
        self.roster
            .iter()
            .find(|w| w.name.trim().eq_ignore_ascii_case(want) || w.id == want)
            .map(|w| w.id.as_str())
    }

    /// The name `id` goes by on the roster.
    pub fn roster_name(&self, id: &str) -> Option<&str> {
        self.roster
            .iter()
            .find(|w| w.id == id)
            .map(|w| w.name.as_str())
    }

    /// Everybody a phone could reach.
    pub fn set_roster(&mut self, roster: Vec<phone::Who>) {
        self.roster = roster;
    }

    /// Make somebody known to this world's phones: on the roster, and on the
    /// standing channel.
    ///
    /// **One place, because the two must not drift.** Being on the roster is
    /// what lets a character `reach_out` to you; being on the channel is what
    /// lets it hear you at all. Somebody with one and not the other is a
    /// half-present person — reachable but silent, or audible and impossible to
    /// answer — and both halves were being written by hand at every site that
    /// introduced somebody.
    ///
    /// Idempotent, and called on every arrival and every message from outside
    /// the world, because neither of those is a one-off event.
    pub fn enrol(&mut self, who: &phone::Who) {
        match self.roster.iter_mut().find(|w| w.id == who.id) {
            Some(w) => w.name = who.name.clone(),
            None => {
                self.roster.push(who.clone());
                self.roster
                    .sort_by(|a, b| a.name.cmp(&b.name).then(a.id.cmp(&b.id)));
            }
        }
        self.threads.enrol(&who.id, &who.name);
        self.threads.join_channel(phone::CHANNEL, who);
    }

    /// Who is on the roster now, by name.
    pub fn contacts_roster(&self) -> Vec<String> {
        self.roster.iter().map(|w| w.name.clone()).collect()
    }

    /// The material a random routine is built around, for a body named `me`: the
    /// other makers to visit, the records to consult, the machines to go and
    /// read, and the room the order table stands in. `me` is left out of the
    /// makers so a routine never sends a character to visit itself. `room_name`
    /// turns an `area/node` place into the name a character knows the room by;
    /// a machine in a room it cannot name is left out, and so is every machine
    /// in the table's own room, where there would be nowhere to go.
    ///
    /// **Only what the body can get to, its own level first.** `reach` is every
    /// `area/node` place the body can walk or ride to, nearest first, starting
    /// with where it stands. A world can hold more than one order table — the
    /// vault's command room and the Redoubt's muster hall — and the table a
    /// mission ends at is the one this body would be summoned to: the nearest
    /// on its own level, else the nearest it can reach. Machines are drawn from
    /// its own level when it has any there, else from anywhere it can reach, so
    /// a routine never names a room the character has no way into.
    pub fn mission_material(
        &self,
        me: &str,
        room_name: &dyn Fn(&str) -> Option<String>,
        reach: &[String],
    ) -> MissionMaterial {
        let makers = self
            .contacts_roster()
            .into_iter()
            .filter(|name| name != me)
            .collect();
        let mut records = self.record.names_of(record::Kind::Era);
        records.extend(self.record.names_of(record::Kind::Story));
        let level = |place: &str| place.split_once('/').map(|(area, _)| area.to_string());
        let own_level = reach.first().and_then(|here| level(here));
        let on_own_level = |place: &str| own_level.is_some() && level(place) == own_level;
        let tables: Vec<&String> = reach
            .iter()
            .filter(|place| self.part_offers(place, REPORT_DONE.name))
            .collect();
        let table_place = tables
            .iter()
            .find(|place| on_own_level(place))
            .or_else(|| tables.first())
            .map(|place| place.to_string());
        let table = table_place.as_deref().and_then(room_name);
        let reachable: Vec<&device::Device> = reach
            .iter()
            .filter(|place| Some(place.as_str()) != table_place.as_deref())
            .flat_map(|place| self.devices.iter().filter(move |d| &d.at == place))
            .collect();
        let any_near = reachable.iter().any(|d| on_own_level(&d.at));
        let duties = reachable
            .into_iter()
            .filter(|d| !any_near || on_own_level(&d.at))
            .filter_map(|d| {
                Some(Duty {
                    room: room_name(&d.at)?,
                    device: d.name.clone(),
                })
            })
            .collect();
        MissionMaterial {
            makers,
            records,
            duties,
            table,
        }
    }

    /// How many lines are waiting for a character across its groups.
    pub fn messages_waiting(&self, body: &str) -> usize {
        self.threads.waiting_for(body)
    }

    /// Every act the parts standing here carry, in a stable order.
    ///
    /// What gates `Availability::AtPart`. Straight off the map, so a room that
    /// grows a station grows its acts, and walking out takes them away.
    pub fn station_tools(&self, place: &str) -> Vec<String> {
        self.part_tools.get(place).cloned().unwrap_or_default()
    }

    /// Whether anything here can make something.
    pub fn makes_here(&self, place: &str) -> bool {
        self.tower.is_some() && self.part_offers(place, "produce")
    }

    /// Whether the tower can be spoken to as a whole from here.
    pub fn commands_here(&self, place: &str) -> bool {
        self.tower.is_some() && self.part_offers(place, "command_tower")
    }

    /// Where a body may be recalled to, which is nowhere in a world with no
    /// muster point. `recall` binds its destination to this, so the act is
    /// absent rather than refused in a building nobody musters from.
    pub fn homes(&self) -> Vec<String> {
        self.home.iter().cloned().collect()
    }

    /// `produce.what` — only what the stockpile covers.
    pub fn makeable(&self) -> Vec<String> {
        self.tower.as_ref().map(Tower::makeable).unwrap_or_default()
    }

    /// `produce.queue`.
    pub fn free_queues(&self) -> Vec<String> {
        self.tower
            .as_ref()
            .map(Tower::free_queues)
            .unwrap_or_default()
    }

    /// `command_tower.action` — what the tower can afford right now.
    pub fn tower_actions(&self) -> Vec<String> {
        self.tower.as_ref().map(Tower::actions).unwrap_or_default()
    }

    /// `remind.which` — what this person owes you.
    pub fn owed_to(&self, me: &str, by: &str) -> Vec<String> {
        self.ledger.owed_to(me, by)
    }

    /// `claim.what` at an order table, and `release`'s subject.
    pub fn unheld_orders(&self) -> Vec<String> {
        self.ledger.unheld()
    }

    /// The orders one body has taken on and not finished — what `release` puts
    /// back on the board.
    pub fn orders_held_by(&self, body: &str) -> Vec<String> {
        self.ledger
            .held_by(body)
            .into_iter()
            .map(|o| o.what.clone())
            .collect()
    }

    /// Whether this world has anywhere to be recalled to.
    pub fn has_home(&self) -> bool {
        self.home.is_some()
    }

    /// Record what the map says, at seed time.
    pub fn set_part_tools(&mut self, at: impl Into<String>, tools: Vec<String>) {
        self.part_tools.insert(at.into(), tools);
    }

    /// Name the muster point a recall lands at.
    pub fn set_home(&mut self, at: impl Into<String>) {
        self.home = Some(at.into());
    }

    /// Point this world's benches at the documents they work on.
    ///
    /// A world told nothing has no documents, and every bench act refuses
    /// rather than inventing somewhere to write — the same rule the tower and
    /// the field run on.
    pub fn set_bench_root(&mut self, mind: crate::mind::Mind) {
        // The record learns what is actually there at the same moment, so there
        // is no window in which a bench can reach a document the stations have
        // never heard of.
        if let Some(files) = mind.files() {
            self.record.index_canon(&files);
        }
        self.bench.set_mind(mind);
    }

    /// Take `other` in as this world's state, keeping what is this machine's
    /// own rather than the world's: where its benches' documents live, the
    /// workflows the mind's operations run on, and what its seed read from the
    /// map — the acts each room's parts offer, and where a recall lands. What a
    /// world's authority writes is the world; those are read here, from this
    /// machine's mind and map, and a record written before the map changed
    /// would otherwise carry its old reading to every member for good.
    ///
    /// The record is taken as `other` holds it, not re-indexed from this
    /// machine's documents: what the world has been told is what it knows.
    pub fn take_in(&mut self, mut other: Sim) {
        if let Some(mind) = self.bench.mind() {
            other.bench.set_mind(mind.clone());
        }
        other.missions.adopt_workflows(&mut self.missions);
        other.built.carry_laid(&self.built);
        other.part_tools = std::mem::take(&mut self.part_tools);
        other.home = self.home.take();
        // A board's lines and a machine's state are the world's; that the board
        // or the machine stands there is the map's.
        other.postings.stand_up_from(&self.postings);
        other.devices.install_missing(&self.devices);
        *self = other;
    }

    /// Put a resource into the tower's stockpile, which is where a gathered
    /// load ends up once it is carried home.
    pub fn bank(&mut self, r: Resource, amount: u64) -> bool {
        match &mut self.tower {
            Some(t) => {
                t.put(r, amount);
                true
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use item::{Item, Kind};

    fn two_bodies() -> Sim {
        let mut s = Sim::new();
        s.pack_mut("c1")
            .add(Item::new("stimpak", "stimpak", Kind::Consumable, 2));
        s.pack_mut("c1")
            .add(Item::new("mono_sword", "mono sword", Kind::Weapon, 1));
        s.pack_mut("c2")
            .add(Item::new("bolt", "bolt rounds", Kind::Ammunition, 30));
        s
    }

    /// **A world taken in from its records keeps what this machine's seed read
    /// from the map.** A record written before the map offered an act there
    /// would otherwise take the act away on every member that follows it.
    #[test]
    fn taking_a_world_in_keeps_what_the_map_offers_here() {
        let mut s = Sim::new();
        s.set_part_tools("moon-command/watch-room", vec!["report_done".to_string()]);
        s.set_home("moon-command/watch-room".to_string());
        s.postings.stand_up("moon-command/watch-room", "the table");
        s.postings
            .stand_up("moon-ward/ward-room", "the status board");
        s.devices.install(device::Device::new(
            "moon-command/watch-room/sensor-panel~0",
            "the sensor panel",
            device::Kind::Panel,
            "moon-command/watch-room",
            &["quiet", "watching"],
        ));
        let light = || {
            device::Device::new(
                "moon-command/watch-room/light-ring~0",
                "the light ring",
                device::Kind::Panel,
                "moon-command/watch-room",
                &["steady", "failing"],
            )
        };
        s.devices.install(light());
        let mut written = Sim::new();
        written.table_open = false;
        let mut failing = light();
        assert!(failing.set("failing"));
        written.devices.install(failing);
        written.postings.post(
            "moon-ward/ward-room",
            "the status board",
            "Zen",
            "all clear",
        );
        s.take_in(written);
        assert!(s.part_offers("moon-command/watch-room", "report_done"));
        assert_eq!(s.homes(), ["moon-command/watch-room"]);
        assert!(!s.table_open, "the world's own state is the record's");
        assert_eq!(s.postable_at("moon-command/watch-room"), ["the table"]);
        assert_eq!(
            s.postings.unread_names_at("moon-ward/ward-room", "Wick"),
            ["the status board"],
            "what was written on a board the record has is kept"
        );
        assert!(
            s.devices
                .get("moon-command/watch-room/sensor-panel~0")
                .is_some(),
            "a machine the map stands that the record lacks is installed"
        );
        assert_eq!(
            s.devices
                .get("moon-command/watch-room/light-ring~0")
                .map(|d| d.mode.as_str()),
            Some("failing"),
            "a machine the record has keeps the record's state, not the seed's"
        );
    }

    /// **What a Maker may present is its own filed work, by name** — not
    /// anything it cares to write, and not somebody else's piece.
    #[test]
    fn a_maker_presents_only_its_own_filed_work() {
        use crate::engine::mission::{Mission, Origin, Todo, Work};
        let mut s = Sim::new();
        let path = "layers/stories/the-first-city-opens.md";
        s.record.put(
            record::Item::new("doc_first", "the first city opens", record::Kind::Story)
                .in_state(record::State::Filed)
                .at_path(path),
        );
        s.record.put(
            record::Item::new("doc_other", "somebody else's story", record::Kind::Story)
                .in_state(record::State::Filed)
                .at_path("layers/stories/other.md"),
        );
        assert!(
            s.presentable("m1").is_empty(),
            "nothing carried, nothing to present"
        );

        s.missions.assign(
            "m1",
            Mission::new(
                "Tell what the record passes over.",
                vec![Todo::new(format!("write {path} and commit it"))],
                Origin::Lodged { by: "op".into() },
            )
            .with_work(Work {
                writes: path.into(),
                reads: Vec::new(),
                min_words: 0,
                edit_optional: false,
                anew: false,
                checks: Vec::new(),
                tools: Vec::new(),
            }),
        );
        assert_eq!(s.presentable("m1"), ["the first city opens"]);
    }

    #[test]
    fn a_body_that_has_never_held_anything_carries_nothing_rather_than_being_absent() {
        let s = Sim::new();
        assert!(s.pack("nobody").is_empty());
        assert!(s.carried("nobody").is_empty());
    }

    /// **A mission's material is the machines to read and the table's room.**
    /// Machines in the table's own room, and in rooms with no name, are left out.
    #[test]
    fn mission_material_names_the_machines_to_read_and_the_table_room() {
        let mut s = Sim::new();
        s.set_part_tools("hall/muster", vec![REPORT_DONE.name.to_string()]);
        for (id, name, at) in [
            ("valve", "the coolant valve", "hall/foundry"),
            ("clock", "the wall clock", "hall/muster"),
            ("ghost", "the lost panel", "hall/void"),
        ] {
            s.devices.install(device::Device::new(
                id,
                name,
                device::Kind::Panel,
                at,
                &["ok"],
            ));
        }
        let rooms = |place: &str| match place {
            "hall/muster" => Some("the muster hall".to_string()),
            "hall/foundry" => Some("the foundry".to_string()),
            _ => None,
        };
        let reach = places(&["hall/muster", "hall/foundry", "hall/void"]);

        let material = s.mission_material("someone", &rooms, &reach);

        assert_eq!(material.table.as_deref(), Some("the muster hall"));
        assert_eq!(
            material.duties,
            vec![Duty {
                room: "the foundry".to_string(),
                device: "the coolant valve".to_string(),
            }]
        );
    }

    fn places(at: &[&str]) -> Vec<String> {
        at.iter().map(|p| p.to_string()).collect()
    }

    /// **The table and the machines are the ones this body can get to, its own
    /// level first.** A world with two order tables — the Redoubt's muster hall
    /// sorts before the vault's command room — once sent every vault character
    /// to report at the muster hall, a building it has no way into, and to read
    /// machines there. A body in the vault is given the vault's table and the
    /// machines on its own level; one on a level with no machines of its own is
    /// given those it can ride to.
    #[test]
    fn mission_material_is_the_table_and_machines_the_body_can_reach() {
        let mut s = Sim::new();
        for table in ["tower-redoubt/muster-hall", "vault-command/command-room"] {
            s.set_part_tools(table, vec![REPORT_DONE.name.to_string()]);
        }
        for (id, name, at) in [
            ("gate", "the gate winch", "tower-redoubt/gatehouse"),
            ("breaker", "the breaker panel", "vault-command/plant"),
            ("loom", "the loom", "vault-studio/studio"),
        ] {
            s.devices.install(device::Device::new(
                id,
                name,
                device::Kind::Panel,
                at,
                &["ok"],
            ));
        }
        let rooms = |place: &str| {
            Some(
                match place {
                    "tower-redoubt/muster-hall" => "the muster hall",
                    "tower-redoubt/gatehouse" => "the gatehouse",
                    "vault-command/command-room" => "the command room",
                    "vault-command/plant" => "the plant room",
                    "vault-studio/studio" => "the studio",
                    _ => return None,
                }
                .to_string(),
            )
        };

        let in_the_vault = s.mission_material(
            "someone",
            &rooms,
            &places(&[
                "vault-command/ring-north",
                "vault-command/command-room",
                "vault-command/plant",
                "vault-studio/studio",
            ]),
        );
        assert_eq!(in_the_vault.table.as_deref(), Some("the command room"));
        assert_eq!(
            in_the_vault.duties,
            vec![Duty {
                room: "the plant room".to_string(),
                device: "the breaker panel".to_string(),
            }]
        );

        let on_the_studio_level = s.mission_material(
            "someone",
            &rooms,
            &places(&[
                "vault-studio/studio-hall",
                "vault-studio/studio",
                "vault-command/command-room",
                "vault-command/plant",
            ]),
        );
        assert_eq!(
            on_the_studio_level.table.as_deref(),
            Some("the command room"),
            "no table on its own level, so the nearest it can ride to"
        );
        assert_eq!(
            on_the_studio_level.duties,
            vec![Duty {
                room: "the studio".to_string(),
                device: "the loom".to_string(),
            }]
        );

        let in_the_redoubt = s.mission_material(
            "someone",
            &rooms,
            &places(&["tower-redoubt/gatehouse", "tower-redoubt/muster-hall"]),
        );
        assert_eq!(in_the_redoubt.table.as_deref(), Some("the muster hall"));
        assert_eq!(in_the_redoubt.duties.len(), 1);
        assert_eq!(in_the_redoubt.duties[0].device, "the gate winch");
    }

    /// A cast whose phones are on the channel and nothing else; each body's
    /// id is its name.
    fn on_the_channel(names: &[&str]) -> Sim {
        let mut s = Sim::new();
        for n in names {
            s.pack_mut(n)
                .add(Item::new(phone::PHONE, "handset", Kind::Gear, 1));
            s.enrol(&phone::Who::new(n, n));
        }
        s
    }

    fn reach(s: &mut Sim, a: &str, b: &str) {
        s.threads
            .reach(&phone::Who::new(a, a), &phone::Who::new(b, b));
    }

    /// **A machine is not offered the state it is already in.**
    ///
    /// `Device::set` accepts the current mode, so the act succeeded and changed
    /// nothing — three identical `operate` calls in a row, live, with the
    /// character told "You set the accession desk to reading" each time.
    #[test]
    fn the_state_a_machine_is_already_in_is_not_offered() {
        let mut s = Sim::new();
        s.devices.install(device::Device::new(
            "desk",
            "the accession desk",
            device::Kind::Terminal,
            "receiving",
            &["reading", "idle"],
        ));
        // It starts in the first of its modes.
        let modes = s.modes_here("receiving");
        assert!(
            !modes.iter().any(|m| m == "reading"),
            "the desk was offered the state it is already in: {modes:?}"
        );
        assert!(
            modes.iter().any(|m| m == "idle"),
            "the state it could move to was dropped: {modes:?}"
        );
    }

    /// And moving it makes the state it left available again — the narrowing
    /// tracks the world rather than blacklisting a word.
    #[test]
    fn the_state_a_machine_has_left_becomes_offerable_again() {
        let mut s = Sim::new();
        s.devices.install(device::Device::new(
            "desk",
            "the accession desk",
            device::Kind::Terminal,
            "receiving",
            &["reading", "idle"],
        ));
        s.devices
            .by_name_at_mut("receiving", "the accession desk")
            .unwrap()
            .set("idle");
        let modes = s.modes_here("receiving");
        assert!(modes.iter().any(|m| m == "reading"), "{modes:?}");
        assert!(!modes.iter().any(|m| m == "idle"), "{modes:?}");
    }

    /// **The channel is never somewhere anybody can be invited.**
    ///
    /// Everybody is on it by construction, so `invite` against it is refused
    /// every time — measured live at 16 refusals out of 17 invites, the
    /// second-most-called act in the cast. It leaves the branch rather than
    /// being refused, so the character cannot make the mistake at all.
    #[test]
    fn the_channel_is_not_offered_as_somewhere_to_invite_anybody() {
        let s = on_the_channel(&["Wren", "Wailen Wylde", "Marek"]);
        assert!(
            s.threads_for("Wren").iter().any(|t| t == "the channel"),
            "the channel should still be a thread Wren can message"
        );
        assert!(
            s.invitable_for("Wren").is_empty(),
            "the channel was offered as an invite target: {:?}",
            s.invitable_for("Wren")
        );
    }

    /// And with nowhere to bring anybody, `invite` leaves the grammar by the
    /// ordinary empty-set rule rather than by a special case — the set steers,
    /// so an empty one drops the required parameter and the act with it.
    #[test]
    fn a_character_with_only_the_channel_is_not_offered_invite_at_all() {
        use crate::engine::tools::Choices;
        let s = on_the_channel(&["Wren", "Marek"]);
        assert!(s.invitable_for("Wren").is_empty());
        assert!(
            Choices::Invitable.steers(),
            "an empty set must drop the act"
        );
    }

    /// **Every pair the grammar admits is a pair that works.**
    ///
    /// The two arms of an `invite` are not independent, and narrowing them
    /// separately is not enough: the thread set said "these have room" and the
    /// person set said "these are reachable", and a character picked a thread
    /// and somebody already on it. Five more refusals, from the pairing rather
    /// than from either half.
    #[test]
    fn nobody_offered_for_an_invite_is_already_on_a_thread_being_offered() {
        let mut s = on_the_channel(&["Wren", "Wailen Wylde", "Marek"]);
        // Wren has a group with Wailen. Marek is on no group of Wren's, so he
        // is the only sound answer.
        s.threads.open_group(
            "the sweep",
            &[
                phone::Who::new("Wren", "Wren"),
                phone::Who::new("Wailen Wylde", "Wailen Wylde"),
            ],
        );

        let threads = s.invitable_for("Wren");
        let who = s.invitees_for("Wren");
        assert_eq!(threads, ["the sweep"]);
        assert_eq!(who, ["Marek"]);

        // The property, stated directly: no offered person is on any offered
        // thread, so no combination the character can name is refusable.
        for t in s.threads.groups_of("Wren") {
            if !threads.contains(&t.as_named_to("Wren")) {
                continue;
            }
            for w in &who {
                assert!(!t.has(s.roster_id(w).unwrap()), "{w} is already on it");
            }
        }
    }

    /// With nobody left to bring in, `invite` leaves the grammar rather than
    /// offering a thread and no one to put on it.
    #[test]
    fn an_invite_with_nobody_to_bring_offers_nobody() {
        let mut s = on_the_channel(&["Wren", "Wailen Wylde"]);
        s.threads.open_group(
            "the sweep",
            &[
                phone::Who::new("Wren", "Wren"),
                phone::Who::new("Wailen Wylde", "Wailen Wylde"),
            ],
        );
        assert!(
            s.invitees_for("Wren").is_empty(),
            "the only other person is already on the only group"
        );
    }

    /// **A direct thread is never somewhere to bring somebody**: it is the
    /// pair's, for ever, and a group starts with `open_group`. Its other side
    /// is no longer a contact to `reach_out` to.
    #[test]
    fn a_direct_thread_is_never_somewhere_to_bring_somebody() {
        let mut s = on_the_channel(&["Wren", "Wailen Wylde", "Marek"]);
        reach(&mut s, "Wren", "Wailen Wylde");
        assert!(s.invitable_for("Wren").is_empty());
        assert_eq!(s.contacts_for("Wren"), ["Marek"]);
        assert_eq!(s.roster_id("marek"), Some("Marek"));
        assert_eq!(s.roster_name("Marek"), Some("Marek"));
    }

    #[test]
    fn handing_over_moves_it_and_leaves_the_giver_short() {
        let mut s = two_bodies();
        let moved = s.hand_over("c2", "c1", "bolt rounds", 10).unwrap();
        assert_eq!(moved.count, 10);
        assert_eq!(s.pack("c2").get("bolt").unwrap().count, 20);
        assert_eq!(s.pack("c1").get("bolt").unwrap().count, 10);
    }

    #[test]
    fn handing_over_more_than_is_held_moves_nothing_and_says_how_many() {
        let mut s = two_bodies();
        let err = s.hand_over("c2", "c1", "bolt rounds", 99).unwrap_err();
        assert!(err.contains("30"), "the real count was not named: {err}");
        assert_eq!(s.pack("c2").get("bolt").unwrap().count, 30);
        assert!(
            !s.pack("c1").has("bolt"),
            "a refused hand-over still arrived"
        );
    }

    #[test]
    fn handing_over_what_you_do_not_have_is_refused_in_the_second_person() {
        let mut s = two_bodies();
        let err = s.hand_over("c1", "c2", "a plasma rifle", 1).unwrap_err();
        assert!(err.starts_with("You are not carrying"), "{err}");
    }

    #[test]
    fn the_pack_bound_sets_split_by_what_the_verb_can_take() {
        let s = two_bodies();
        assert_eq!(s.carried("c1"), vec!["mono sword", "stimpak"]);
        assert_eq!(s.equippable("c1"), vec!["mono sword".to_string()]);
        assert_eq!(s.usable("c1"), vec!["stimpak".to_string()]);
        // Ammunition is neither equipped nor used — the simulator spends it.
        assert!(s.equippable("c2").is_empty());
        assert!(s.usable("c2").is_empty());
    }

    #[test]
    fn a_world_with_no_tower_answers_every_tower_question_with_nothing() {
        // This is what keeps Keeper's vocabulary out of the vault, with no
        // capability flag to get out of step with the world.
        let mut s = Sim::new();
        assert!(!s.has_home());
        assert!(s.makeable().is_empty());
        assert!(s.free_queues().is_empty());
        assert!(s.tower_actions().is_empty());
        assert!(
            !s.bank(Resource::Ore, 10),
            "banked into a world with no tower"
        );
    }

    #[test]
    fn a_world_with_no_field_offers_nothing_to_gather_or_engage() {
        let s = two_bodies();
        assert!(s.extractable("anywhere").is_empty());
        assert!(s.hostiles("anywhere").is_empty());
        assert!(s.field.is_empty());
    }

    #[test]
    fn state_is_the_same_on_two_builds_of_the_same_seed() {
        // The property the tool tests rest on: assert a live set, not a shape.
        assert_eq!(two_bodies(), two_bodies());
        assert_eq!(
            serde_json::to_string(&two_bodies()).unwrap(),
            serde_json::to_string(&two_bodies()).unwrap()
        );
    }
}
