//! Who a character is, as sections the projection selects between.
//!
//! # Why this is a collection and not a string
//!
//! A character's system prompt used to be one rendered string handed to
//! `new_conversation`, which wraps it in a synthetic single-section schema —
//! the path its own doc calls *"legacy callers that provide a plain `&str`"*.
//! That works, and it costs everything the section machinery exists to buy: the
//! prompt opened `You are <name>.`, so two Makers standing in one vault held a
//! copy each of the two thousand words describing it.
//!
//! A collection is what the schema already reached for. Its members are sealed
//! once and selected by name at projection time, so the vault is prefilled once
//! for the world rather than once for the character.
//!
//! # The three scopes
//!
//! | | scope | collection |
//! |---|---|---|
//! | the anchor and traits | per **personality** — every Maker shares one | `identity_anchor` |
//! | name, beliefs, relationships, intent | per **character** — Perrin is not Wyneth | `identity` |
//! | setting / building | per **world** | `world` / `place` |
//!
//! The middle row is why `identity_anchor` and `identity` are not two halves of
//! one thing: several characters run the same personality, and the personality
//! is the part worth sharing.
//!
//! # A mission is a per-conversation section
//!
//! A member is sealed once at load, and a mission's wording is made at the table,
//! so the wording is not one of them. The mind submits it to the character's own
//! conversation under [`MISSION_SECTION`] whenever the mission's text changes
//! (`Minds::prepare`), and [`carry_mission`] selects it, so it sits in
//! the system prompt under `mission_intro`'s "What has been asked of you:" and is
//! sealed, persisted and restored like any other section. `mission_none`
//! ("nothing has been asked of you") shows exactly when the `mission` collection
//! materialises no member, so a character with nothing assigned selects nothing,
//! which also keeps the heading from standing over an empty field. The
//! collection holds one fixed member, [`CARRYING`], that stands in while the
//! submitted section is not sealed. `task` stays empty.
//!
//! # A journal is a per-conversation collection too
//!
//! What a character has written down is held the same way: one section per kept
//! entry (the newest five) and one for the open items, submitted to its own
//! conversation as `journal/<entry id>` and `journal/close`, and selected by
//! [`carry_journal`] under `journal_intro`. The collection has no member of its
//! own: a turn pins exactly the sections that have sealed, so `journal_none`
//! shows while none has, and a new entry joins the prompt from the first turn
//! after its section seals — until then the turns it was written from are still
//! in the window. See [`crate::engine::journal::section`].
//!
//! # So are the channels a character is on
//!
//! One section per channel, `channels/<thread id>`, each its name and what it
//! is for, submitted to the character's own conversation and selected by
//! [`carry_channels`] under `channels_intro`; `channels_none` shows while
//! none has sealed. See [`crate::engine::channels`].
//!
//! # A dream reads a different floor
//!
//! A personality's anchor is the self it works as: a Keeper attends, remembers
//! and never decides; a Maker writes a world it will never stand in. Pinned on
//! a dream, that self pulls the decode home to stillness — measured on
//! 2026-10-08, dreams that imagined freely for half their length and then
//! turned back to "and I am here", "waiting for nothing". So a personality
//! carries a second member in the anchor's collection, its **inner life**
//! (`inner_life` in its file): who it was before its work, what it misses, what
//! it wants and what it fears. [`Installed::dreaming_selection_for`] pins that
//! in the anchor's place, keeps the character (its name and the people it
//! knows — a dream admits nobody new) and the world, and pins no building,
//! because the room it is standing in is what a dream goes away from.
//!
//! # The generic member
//!
//! Every collection carries a `generic` member beside the real ones, selected
//! when nothing more specific resolves — a personality that will not parse, a
//! world with no document, a body in a world with no map. It is written to be
//! *true of anybody* rather than to read as a placeholder: a character told it
//! is a default will play one.

use std::collections::BTreeMap;

use candle_conversation::projection::{Builder, OptionalState, SelectionRule, SelectionState};
use candle_conversation::stencil::ThinkMode;

/// A character's personality floor — shared by every character running it.
pub const ANCHOR: &str = "identity_anchor";
/// This particular character: their name, beliefs, relationships and intent.
pub const WHO: &str = "identity";
/// The world's setting, tone and rules.
pub const SETTING: &str = "world";
/// The building a character works in, as it knows it.
pub const BUILDING: &str = "place";

/// What has been asked of a character. Selected only while one is carried.
pub const MISSION: &str = "mission";

/// What a character has written down. Selected only while it holds an entry.
pub const JOURNAL: &str = "journal";

/// The channels a character is on, each with what it is for. Selected only
/// while it is on one.
pub const CHANNELS: &str = "channels";

/// How a character speaks and what it is here as: the schema's `voice/generic`
/// for a personality that writes none, its own `voice:` for one that does.
pub const VOICE: &str = "voice";

/// How a character works and what it may say it knows, on a turn that acts:
/// the schema's `acting/generic`, or a personality's own `acting:`.
pub const ACTING: &str = "acting";

/// What a character reads with no mission in its hands. Selected only for one
/// the world gives orders to: a personality with `takes_orders: false` has
/// nothing asked of it by default, and reads nothing where a mission would be.
pub const UNASSIGNED: &str = "unassigned";

/// The member every collection carries for the case nothing else resolves.
pub const GENERIC: &str = "generic";

/// Where a personality's inner life sits inside the anchor's collection:
/// `identity_anchor/dreaming/<personality>`.
const DREAMING: &str = "dreaming";

const CARRYING_ID: &str = "carrying";

/// The name a character's mission wording is submitted under, in the `mission`
/// collection of its own conversation.
pub const MISSION_SECTION: &str = "mission/standing";

/// The fixed member of the `mission` collection, read under `mission_intro`'s
/// "What has been asked of you:" while the submitted wording is still sealing.
const CARRYING: &str = "\
A mission you took up at the command table. It is not finished until you have \
reported it at the table.";

/// The schema's composer selectors, which npcd sets rather than an HTTP caller.
///
/// Named here because the schema's own comment says they "MUST stay present"
/// and are "set each turn by api/chat.rs" — which is zend's route, not this
/// daemon's. Unset, they fall back to authored defaults written for a mind
/// answering a question, and a character is not answering one.
const NO_THINK: &str = "no_think";
const THINKING_EFFORT: &str = "thinking_effort";

/// How hard a character deliberates before it acts.
///
/// **A property of the work, not of the character.** Standing in a room deciding
/// who to talk to needs no reasoning block; drafting a story into a gap in the
/// chronicle does. So this belongs to the mission a character is on, and travels
/// with it — the same Maker thinks differently depending on what has been asked
/// of it.
///
/// Left on for everything, it is actively harmful: the schema defaults to
/// deliberating, and an idle character opened `<think>`, never closed it, ran to
/// `max_response_tokens` and had the whole decode discarded as reasoning. Every
/// tick produced no acts and nothing logged an error, because a decode that
/// reasons forever is a successful decode.
///
/// [`Deliberation::None`] is the default because the standing instruction — go
/// and find somebody, talk to them about your work — is the mission most
/// characters are on most of the time, and it is not a thinking problem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Deliberation {
    /// No reasoning block at all. Idle, moving, holding a conversation.
    #[default]
    None,
    /// A sentence or three to pin down the one thing that decides it.
    Quick,
    /// A short paragraph — the facts and tensions that determine the answer.
    Balanced,
    /// More than one angle, weighed, and checked before committing.
    Deep,
    /// Every relevant case enumerated and stress-tested. Writing that has to
    /// hold up.
    Exhaustive,
}

/// How hard to think, as a selection — **independent of any projection**.
///
/// The `/no_think` soft-switch is a property of the *turn*, not of the system
/// prompt: Qwen3 only honours it from the user opener, so the conversation layer
/// bakes it right after `user_start` when `TurnOptions.selection` marks the
/// [`NO_THINK`] selector present. Nothing about that needs a schema.
///
/// Split out for exactly that reason. It used to be built only inside
/// [`Installed::selection_for`], so a daemon on the rendered prompt passed an
/// empty selection and **never injected the switch at all** — the dial was
/// wired, reported as set, and silently did nothing on the path the daemon
/// actually ran.
pub fn deliberation(thinking: Deliberation) -> SelectionState {
    let mut sel = SelectionState::new();
    deliberate(&mut sel, thinking);
    sel
}

/// Set `sel`'s deliberation to `thinking`, keeping everything else it holds.
pub fn deliberate(sel: &mut SelectionState, thinking: Deliberation) {
    sel.set_optional(NO_THINK, thinking.suppressed());
    sel.select(THINKING_EFFORT, thinking.effort());
}

impl Deliberation {
    /// The steering dial this level binds.
    ///
    /// **The mechanism that actually suppresses.** A `<think>` is steered by a
    /// stencil bound to the decoded token, so it holds on every checkpoint —
    /// unlike the dialect's `/no_think` marker, which exists only for Qwen3 and
    /// is ordinary text to the Qwen3.5 family npcd runs.
    pub fn mode(self) -> ThinkMode {
        match self {
            Deliberation::None => ThinkMode::Off,
            Deliberation::Quick => ThinkMode::Quick,
            Deliberation::Balanced => ThinkMode::Balanced,
            Deliberation::Deep => ThinkMode::Deep,
            Deliberation::Exhaustive => ThinkMode::Exhaustive,
        }
    }

    /// The level `effort` names — the schema's `thinking_effort` option id, as
    /// a request names it: `off`, `quick`, `balanced`, `deep`, `exhaustive`.
    pub fn named(effort: &str) -> Option<Self> {
        [
            Deliberation::None,
            Deliberation::Quick,
            Deliberation::Balanced,
            Deliberation::Deep,
            Deliberation::Exhaustive,
        ]
        .into_iter()
        .find(|d| d.effort() == effort)
    }

    /// The schema's `thinking_effort` option id.
    fn effort(self) -> &'static str {
        match self {
            Deliberation::None => "off",
            Deliberation::Quick => "quick",
            Deliberation::Balanced => "balanced",
            Deliberation::Deep => "deep",
            Deliberation::Exhaustive => "exhaustive",
        }
    }

    /// Whether the model's no-think marker is injected.
    ///
    /// Only for [`Self::None`]: the marker suppresses the reasoning block
    /// outright, where `thinking_effort: off` only instructs against it. Both,
    /// because an instruction the checkpoint ignores is what produced the
    /// unterminated `<think>` in the first place.
    fn suppressed(self) -> OptionalState {
        match self {
            Deliberation::None => OptionalState::Present,
            _ => OptionalState::Absent,
        }
    }
}

/// Every collection this module fills.
///
/// **Each is its own selector, named after itself.** [`SelectionRule::Named`]
/// matches a member's full name and names are unique across the layer, so a
/// personality's anchor and a character's identity cannot share one selector.
const COLLECTIONS: [&str; 4] = [ANCHOR, WHO, SETTING, BUILDING];

const GENERIC_ANCHOR: &str = "\
You are a person with your own history, your own way of speaking, and your own \
reasons for what you do. Nobody has written those down for you, so they are \
yours to be consistent about: whatever you turn out to be in the first minutes \
of a conversation, go on being that.\n\
\n\
Not knowing your own past is ordinary — most people cannot recite theirs \
either — and it is no reason to be vague about what you want, what you notice, \
or what you will not do.";

/// The inner life of a personality whose file writes none.
const GENERIC_INNER_LIFE: &str = "\
You have a life behind you and things you want that your days do not give you: a \
place you have always meant to go, somebody you miss, something you would do if \
nothing stopped you. Asleep, those lead. What frightens you is here too, and you \
go on into it anyway.";

const GENERIC_WHO: &str = "\
You are somebody in particular, even if nobody has written down which somebody. \
Speak as yourself and hold to it.";

const GENERIC_WORLD: &str = "\
You do not have the shape of this world written down. Take it from what you can \
see and what people tell you, and hold it lightly — a place nobody has described \
to you is still a place you are standing in.";

/// A character with no map genuinely cannot move: every destination it could
/// name is refused, because none of them exist. Better said plainly than
/// discovered one refusal at a time.
const GENERIC_PLACE: &str = "\
You are not somewhere with rooms you can walk between. There is nowhere to go \
from here, so going somewhere is not one of the things available to you; what is \
in front of you is what there is.";

/// The id, inside [`SETTING`] and [`BUILDING`], of what stands in for whichever
/// world and building a character is in while its mission and journal are
/// sealed ([`Installed::stand_ins`]). No turn selects it: the generic members
/// tell a character it has no map, which nothing it carries should be read
/// after.
const STAND_IN: &str = "stand_in";

const STAND_IN_WORLD: &str = "\
You live in a world with its own places, its own people and its own ways of \
doing things, and you know your way around it.";

const STAND_IN_PLACE: &str = "\
You are in a building you know, with rooms you can walk between and other \
people in some of them.";

/// Whether `member` stands in for what a turn selects and is read by none —
/// see [`STAND_IN`].
pub fn is_stand_in(member: &str) -> bool {
    member.rsplit('/').next() == Some(STAND_IN)
}

/// The authored text this module installs.
///
/// Plain data rather than the registries themselves, because it is assembled
/// where they live — in the tenant's start, before the loader thread starts —
/// and consumed on that thread.
#[derive(Debug, Default, Clone)]
pub struct Authored {
    /// `(personality id, anchor)` — the floor every character of it reads.
    pub anchors: Vec<(String, String)>,
    /// `(personality id, inner life)` — what a dream reads in the anchor's place.
    pub inner_lives: Vec<(String, String)>,
    /// `(npc id, rendered character block)` — one per living character.
    pub characters: Vec<(u64, String)>,
    /// `(world id, setting)`.
    pub settings: Vec<(String, String)>,
    /// `(personality id, voice)` — a personality's own `voice:`, read in the
    /// schema's generic one's place.
    pub voices: Vec<(String, String)>,
    /// `(personality id, acting)` — a personality's own `acting:`, likewise.
    pub actings: Vec<(String, String)>,
    /// The personalities the world gives no orders (`takes_orders: false`).
    pub unordered: Vec<String>,
}

/// What was installed, so a turn can be pinned to the right members.
#[derive(Debug, Default, Clone)]
pub struct Installed {
    pub anchors: Vec<String>,
    pub inner_lives: Vec<String>,
    pub characters: Vec<u64>,
    pub settings: Vec<String>,
    pub buildings: Vec<String>,
    /// Whether the schema declares the [`CHANNELS`] collection: what a turn's
    /// channel sections are submitted to.
    pub channels: bool,
    /// The personalities with a [`VOICE`] member of their own.
    pub voices: Vec<String>,
    /// The personalities with an [`ACTING`] member of their own.
    pub actings: Vec<String>,
    /// The personalities the world gives no orders.
    pub unordered: Vec<String>,
    /// Which of [`VOICE`], [`ACTING`] and [`UNASSIGNED`] the schema declares:
    /// an undeclared one is pinned by nothing.
    pub frames: Vec<&'static str>,
}

impl Installed {
    /// What a character's mission and journal are sealed behind
    /// (`docs/placed_section_layout.md` §3.5j): the generic voice, anchor and
    /// character, and the stand-ins for its world and building. **Nobody's in
    /// particular**, so a journal section is one stored section for every
    /// character and conversation that carries its text, and none is sealed
    /// again when a character changes or walks into another building.
    pub fn stand_ins(&self) -> Vec<String> {
        self.frames
            .contains(&VOICE)
            .then(|| member(VOICE, GENERIC))
            .into_iter()
            .chain([
                member(ANCHOR, GENERIC),
                member(WHO, GENERIC),
                member(SETTING, STAND_IN),
                member(BUILDING, STAND_IN),
            ])
            .collect()
    }

    /// The selection one character's turn projects under.
    ///
    /// **Pins every collection, always — down to the generic member.** An
    /// unpinned `Named` collection emits nothing, and a character with no
    /// identity is a worse failure than a thin one *and* a silent one.
    ///
    /// `building` is the [`building_key`] of the part of the world the body is
    /// standing in — not the world, because a world holds more than one
    /// building and a character is only ever inside one of them.
    pub fn selection_for(
        &self,
        npc_id: u64,
        personality: &str,
        world: &str,
        building: &str,
        thinking: Deliberation,
    ) -> SelectionState {
        // The turn's own dial first — it is not a projection concern, and a
        // caller with no projection still needs it. See [`deliberation`].
        let mut sel = deliberation(thinking);

        sel.select(ANCHOR, pick(ANCHOR, self.anchors.iter(), personality));
        sel.select(WHO, self.who(npc_id));
        sel.select(SETTING, pick(SETTING, self.settings.iter(), world));
        sel.select(BUILDING, pick(BUILDING, self.buildings.iter(), building));
        self.voice(&mut sel, personality);
        sel
    }

    /// Pin the voice `personality` speaks in: its own, or the generic one.
    fn voice(&self, sel: &mut SelectionState, personality: &str) {
        if self.frames.contains(&VOICE) {
            sel.select(VOICE, pick(VOICE, self.voices.iter(), personality));
        }
    }

    /// Pin what a turn that acts reads beyond who the character is: how its
    /// personality works ([`ACTING`]), and — unless it is `occupied`, by a
    /// mission in its hands or by those its world's workspace keeps, for a
    /// personality the world gives orders to — what having nothing asked of it
    /// means ([`UNASSIGNED`]). A reflection and a dream call neither.
    pub fn act_as(&self, sel: &mut SelectionState, personality: &str, occupied: bool) {
        if self.frames.contains(&ACTING) {
            sel.select(ACTING, pick(ACTING, self.actings.iter(), personality));
        }
        let ordered = !self.unordered.iter().any(|p| p == personality);
        if self.frames.contains(&UNASSIGNED) && ordered && !occupied {
            sel.select(UNASSIGNED, member(UNASSIGNED, GENERIC));
        }
    }

    /// The selection one character's dream projects under.
    ///
    /// The personality's inner life in the anchor's place, the character and
    /// its world as when awake, and **no building**: an unpinned `Named`
    /// collection emits nothing, and the room the character stands in all day
    /// is what a dream has to leave. See the module's "A dream reads a
    /// different floor". Never deliberates — a dream is told, not planned.
    pub fn dreaming_selection_for(
        &self,
        npc_id: u64,
        personality: &str,
        world: &str,
    ) -> SelectionState {
        let mut sel = deliberation(Deliberation::None);
        let inner = match self.inner_lives.iter().any(|i| i == personality) {
            true => personality,
            false => GENERIC,
        };
        sel.select(ANCHOR, member(ANCHOR, &dreaming(inner)));
        sel.select(WHO, self.who(npc_id));
        sel.select(SETTING, pick(SETTING, self.settings.iter(), world));
        self.voice(&mut sel, personality);
        sel
    }

    fn who(&self, npc_id: u64) -> String {
        match self.characters.contains(&npc_id) {
            true => member(WHO, &npc_id.to_string()),
            false => member(WHO, GENERIC),
        }
    }
}

/// A personality's inner-life id inside the anchor's collection.
fn dreaming(personality: &str) -> String {
    format!("{DREAMING}/{personality}")
}

/// Select what the turn reads under "What has been asked of you:" and hide
/// `mission_none`: the conversation's own [`MISSION_SECTION`] once it is
/// `sealed`, the fixed [`CARRYING`] member until then. Not called for a
/// character with no open mission: an unpinned `mission` collection emits
/// nothing, which is what shows `mission_none`.
pub fn carry_mission(selection: &mut SelectionState, sealed: bool) {
    let name = match sealed {
        true => MISSION_SECTION.to_string(),
        false => member(MISSION, CARRYING_ID),
    };
    selection.select(MISSION, name);
}

/// Pin the journal sections that have `sealed` for the turn to read under
/// `journal_intro`'s heading. With none sealed the collection pins nothing and
/// emits nothing, which is what shows `journal_none`.
pub fn carry_journal(selection: &mut SelectionState, sealed: &[String]) {
    selection.select_all(JOURNAL, sealed.iter().map(String::as_str));
}

/// Pin the channel sections that have `sealed` for the turn to read under
/// `channels_intro`'s heading. With none sealed the collection pins nothing
/// and emits nothing, which is what shows `channels_none`.
pub fn carry_channels(selection: &mut SelectionState, sealed: &[String]) {
    selection.select_all(CHANNELS, sealed.iter().map(String::as_str));
}

/// The name one part of a world is installed and selected under.
///
/// Qualified by the world because part ids are authored per map, and two
/// worlds are free to each have a `tower`.
pub fn building_key(world: &str, part: &str) -> String {
    format!("{world}/{part}")
}

/// The name a part of a world is installed and selected under for a mind
/// that *is* it rather than stands in it — [`building_key`]'s member, read as
/// the mind's own insides (`prompt::being`).
pub fn whole_key(building: &str) -> String {
    format!("{building}/as-itself")
}

fn pick<'a>(
    collection: &str,
    mut installed: impl Iterator<Item = &'a String>,
    want: &str,
) -> String {
    if installed.any(|i| i == want) {
        member(collection, want)
    } else {
        member(collection, GENERIC)
    }
}

/// A member's name inside a collection.
///
/// Prefixed by the collection because section names must be unique across the
/// whole layer — the substrate keys per-section state by `(layer, name)` — and
/// `maker` would otherwise collide between two collections holding different
/// texts about the same character.
fn member(collection: &str, id: &str) -> String {
    format!("{collection}/{id}")
}

/// Fill the schema's character collections and scope their selection by name.
///
/// **Called before anything opens a conversation under this schema.** A member
/// is sealed as the first conversation materialises it, and the ordering rule
/// `LoadStep::Tools` already states applies here too: a layer document
/// prefilled while the prompt is still incomplete captures its signature under a
/// prompt no character will ever think under.
pub fn install(
    builder: &mut Builder,
    authored: &Authored,
    places: &BTreeMap<String, String>,
) -> anyhow::Result<Installed> {
    for collection in COLLECTIONS {
        if builder.id_for_system_collection(collection).is_none() {
            anyhow::bail!(
                "the schema declares no `{collection}` collection — a character would have \
                 nowhere to read that part of itself from"
            );
        }
        // The schema declares these `always_visible`, which is right for a
        // corpus of one and wrong the moment a second character exists: every
        // character would read every other character's identity as its own.
        builder
            .set_collection_selection(
                collection,
                SelectionRule::Named {
                    selector: collection.to_string(),
                },
            )
            .map_err(|e| anyhow::anyhow!("scoping `{collection}` to one member: {e}"))?;
    }

    // Optional, unlike the four above: a schema with no `mission` gating has no
    // `mission_none` to hide, so there is nothing for the member to switch off.
    if builder.id_for_system_collection(MISSION).is_some() {
        builder
            .set_collection_selection(
                MISSION,
                SelectionRule::Named {
                    selector: MISSION.to_string(),
                },
            )
            .map_err(|e| anyhow::anyhow!("scoping `{MISSION}` to its member: {e}"))?;
        add(builder, MISSION, CARRYING_ID, CARRYING)?;
    }

    // Optional for the same reason: a schema with no `journal` has no
    // `journal_none` to hide. It installs no member: it holds nothing but the
    // conversation's own sections.
    if builder.id_for_system_collection(JOURNAL).is_some() {
        builder
            .set_collection_selection(
                JOURNAL,
                SelectionRule::Named {
                    selector: JOURNAL.to_string(),
                },
            )
            .map_err(|e| anyhow::anyhow!("scoping `{JOURNAL}` to its members: {e}"))?;
    }

    // As the journal: a schema with no `channels` has no `channels_none` to
    // hide, and the collection holds nothing but the conversation's own
    // sections.
    if builder.id_for_system_collection(CHANNELS).is_some() {
        builder
            .set_collection_selection(
                CHANNELS,
                SelectionRule::Named {
                    selector: CHANNELS.to_string(),
                },
            )
            .map_err(|e| anyhow::anyhow!("scoping `{CHANNELS}` to its members: {e}"))?;
    }

    // Optional too, and each holds its generic member as the schema wrote it:
    // a schema with none of them says the same thing to every personality in
    // sections of its own.
    let mut frames = Vec::new();
    for collection in [VOICE, ACTING, UNASSIGNED] {
        if builder.id_for_system_collection(collection).is_none() {
            continue;
        }
        builder
            .set_collection_selection(
                collection,
                SelectionRule::Named {
                    selector: collection.to_string(),
                },
            )
            .map_err(|e| anyhow::anyhow!("scoping `{collection}` to one member: {e}"))?;
        if builder
            .id_for_system_section(&member(collection, GENERIC))
            .is_none()
        {
            anyhow::bail!(
                "the schema declares `{collection}` without a `{collection}/{GENERIC}` member — \
                 a personality that writes none of its own would read nothing there"
            );
        }
        frames.push(collection);
    }

    let mut out = Installed {
        channels: builder.id_for_system_collection(CHANNELS).is_some(),
        unordered: authored.unordered.clone(),
        ..Installed::default()
    };
    if frames.contains(&VOICE) {
        for (id, voice) in &authored.voices {
            if add(builder, VOICE, id, voice)? {
                out.voices.push(id.clone());
            }
        }
    }
    if frames.contains(&ACTING) {
        for (id, acting) in &authored.actings {
            if add(builder, ACTING, id, acting)? {
                out.actings.push(id.clone());
            }
        }
    }
    out.frames = frames;

    add(builder, ANCHOR, GENERIC, GENERIC_ANCHOR)?;
    for (id, anchor) in &authored.anchors {
        if add(builder, ANCHOR, id, anchor)? {
            out.anchors.push(id.clone());
        }
    }
    add(builder, ANCHOR, &dreaming(GENERIC), GENERIC_INNER_LIFE)?;
    for (id, inner) in &authored.inner_lives {
        if add(builder, ANCHOR, &dreaming(id), inner)? {
            out.inner_lives.push(id.clone());
        }
    }

    add(builder, WHO, GENERIC, GENERIC_WHO)?;
    for (npc_id, block) in &authored.characters {
        if add(builder, WHO, &npc_id.to_string(), block)? {
            out.characters.push(*npc_id);
        }
    }

    add(builder, SETTING, GENERIC, GENERIC_WORLD)?;
    add(builder, SETTING, STAND_IN, STAND_IN_WORLD)?;
    for (id, setting) in &authored.settings {
        if add(builder, SETTING, id, setting)? {
            out.settings.push(id.clone());
        }
    }

    // One per part of a world rather than one per character, which is the
    // whole point — every character standing in the same building reads the
    // same sealed member. Keyed by [`building_key`].
    add(builder, BUILDING, GENERIC, GENERIC_PLACE)?;
    add(builder, BUILDING, STAND_IN, STAND_IN_PLACE)?;
    for (key, described) in places {
        if add(builder, BUILDING, key, described)? {
            out.buildings.push(key.clone());
        }
    }

    tracing::info!(
        "identity: {} personality/personalities ({} with an inner life), {} character(s), {} \
         world setting(s) and {} building(s) installed as prompt sections — each seals once and \
         is shared by every character that selects it",
        out.anchors.len(),
        out.inner_lives.len(),
        out.characters.len(),
        out.settings.len(),
        out.buildings.len(),
    );
    Ok(out)
}

/// Add one member, skipping an empty one. Returns whether it was installed.
///
/// An empty section is not free: it is a stream declaration, a prefill of
/// nothing, and a member a selector can land on to produce silence. Absence is
/// expressed by not installing it, and [`pick`] then falls through to the
/// generic member rather than selecting a hole.
fn add(builder: &mut Builder, collection: &str, id: &str, content: &str) -> anyhow::Result<bool> {
    let content = content.trim();
    if content.is_empty() {
        return Ok(false);
    }
    let Some(cid) = builder.id_for_system_collection(collection) else {
        anyhow::bail!("`{collection}` is not declared");
    };
    builder
        .add_section_to_collection(cid, member(collection, id), content, 100.0)
        .map_err(|e| anyhow::anyhow!("installing `{id}` into `{collection}`: {e}"))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::models::Dialect;

    fn installed() -> Installed {
        Installed {
            anchors: vec!["maker".into(), "keeper".into()],
            inner_lives: vec!["keeper".into()],
            characters: vec![7],
            settings: vec!["battle-cities".into()],
            buildings: vec![VAULT.into(), REDOUBT.into()],
            ..Installed::default()
        }
    }

    /// **What is carried is sealed behind nobody in particular**, whoever the
    /// cast is, and the voice only where the schema declares one.
    #[test]
    fn the_stand_ins_name_no_character_and_no_building() {
        let plain = [
            "identity_anchor/generic",
            "identity/generic",
            "world/stand_in",
            "place/stand_in",
        ];
        assert_eq!(installed().stand_ins(), plain);
        let voiced = Installed {
            frames: vec![VOICE],
            ..installed()
        };
        assert_eq!(voiced.stand_ins()[0], "voice/generic");
        assert_eq!(voiced.stand_ins()[1..], plain);
        assert!(is_stand_in("place/stand_in"));
        assert!(!is_stand_in("place/generic"));
    }

    /// **A personality that writes its own voice and acting reads them; one
    /// that writes none reads the schema's.** And having nothing asked of it
    /// is told only to a personality the world gives orders to, with no
    /// mission in its hands — a mind that takes no orders reads a mission
    /// section when it carries one and nothing there otherwise.
    #[test]
    fn a_personality_reads_its_own_frame_or_the_generic_one() {
        let mut b = Builder::from_yaml(
            "system_prompt:\n  items:\n    - kind: section\n      id: frame\n      content: hi\n    \
             - kind: collection\n      name: identity_anchor\n      selection: { kind: \
             always_visible }\n      sections: []\n    - kind: collection\n      name: identity\n      \
             selection: { kind: always_visible }\n      sections: []\n    - kind: collection\n      \
             name: world\n      selection: { kind: always_visible }\n      sections: []\n    - kind: \
             collection\n      name: place\n      selection: { kind: always_visible }\n      \
             sections: []\n    - kind: collection\n      name: voice\n      selection: { kind: \
             always_visible }\n      sections:\n        - id: voice/generic\n          content: \
             You have a body.\n    - kind: collection\n      name: acting\n      selection: { \
             kind: always_visible }\n      sections:\n        - id: acting/generic\n          \
             content: Talk to people.\n    - kind: collection\n      name: unassigned\n      \
             selection: { kind: always_visible }\n      sections:\n        - id: \
             unassigned/generic\n          content: Find somebody.\nlayers: []\n",
        )
        .unwrap();
        let authored = Authored {
            voices: vec![("zen".into(), "You have no body.".into())],
            actings: vec![("zen".into(), "Work through terminals.".into())],
            unordered: vec!["zen".into()],
            ..Authored::default()
        };
        let i = install(&mut b, &authored, &BTreeMap::new()).unwrap();
        assert_eq!(i.frames, [VOICE, ACTING, UNASSIGNED]);

        let mut zen = i.selection_for(1, "zen", "moon", "moon/x", Deliberation::None);
        assert_eq!(zen.get(VOICE), Some("voice/zen"));
        assert_eq!(zen.get(ACTING), None, "a reflection pins no acting frame");
        i.act_as(&mut zen, "zen", false);
        assert_eq!(zen.get(ACTING), Some("acting/zen"));
        assert_eq!(
            zen.get(UNASSIGNED),
            None,
            "nothing is asked of it by default"
        );

        let mut drone = i.selection_for(2, "drone", "moon", "moon/x", Deliberation::None);
        assert_eq!(drone.get(VOICE), Some("voice/generic"));
        i.act_as(&mut drone, "drone", false);
        assert_eq!(drone.get(ACTING), Some("acting/generic"));
        assert_eq!(drone.get(UNASSIGNED), Some("unassigned/generic"));
        let mut working = i.selection_for(2, "drone", "moon", "moon/x", Deliberation::None);
        i.act_as(&mut working, "drone", true);
        assert_eq!(
            working.get(UNASSIGNED),
            None,
            "its mission is what it reads"
        );

        let dream = i.dreaming_selection_for(1, "zen", "moon");
        assert_eq!(dream.get(VOICE), Some("voice/zen"));
        assert_eq!(dream.get(ACTING), None);
    }

    /// **A frame collection with no generic member is refused**: a personality
    /// that writes none of its own would read nothing there.
    #[test]
    fn a_frame_collection_needs_its_generic_member() {
        let mut b = schema(&[ANCHOR, WHO, SETTING, BUILDING, VOICE]);
        let e = install(&mut b, &Authored::default(), &BTreeMap::new()).unwrap_err();
        assert!(e.to_string().contains("voice/generic"), "{e}");
    }

    const VAULT: &str = "battle-cities/creators-vault";
    const REDOUBT: &str = "battle-cities/tower-redoubt";

    /// **The live mind's schema carries the three frame collections, each with
    /// its generic member**, and takes a personality's own voice and acting
    /// beside them — read from the mind checked out beside this repository.
    #[test]
    #[ignore = "reads the live mind checked out beside this repository"]
    fn the_live_minds_schema_installs_its_frames() {
        let yaml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mind/projection.yaml"
        ))
        .expect("the mind is checked out beside candle");
        let mut b = Builder::from_yaml_with_vars_and_dialect(&yaml, &[], Some(&Dialect::chat_ml()))
            .expect("the mind's schema parses");
        let authored = Authored {
            voices: vec![("zen-moon".into(), "You have no body.".into())],
            actings: vec![("zen-moon".into(), "Work through terminals.".into())],
            unordered: vec!["zen-moon".into()],
            ..Authored::default()
        };
        let i = install(&mut b, &authored, &BTreeMap::new()).unwrap();
        assert_eq!(i.frames, [VOICE, ACTING, UNASSIGNED]);
        assert_eq!((i.voices.len(), i.actings.len()), (1, 1));
        for name in ["voice/generic", "acting/generic", "unassigned/generic"] {
            assert!(b.id_for_system_section(name).is_some(), "{name}");
        }
        assert!(b.id_for_layer("guides").is_some(), "the guides layer");
    }

    /// **A character does not deliberate; it acts.**
    ///
    /// The schema defaults to thinking on, and left on the decode opened
    /// `<think>`, never closed it, and was discarded whole as reasoning — every
    /// tick produced no acts and nothing logged an error, because a decode that
    /// reasons forever is a successful decode.
    /// **The dial works with no projection at all.**
    ///
    /// `/no_think` is a turn-level switch — Qwen3 honours it only from the user
    /// opener — so it cannot depend on a schema being installed. It did: the
    /// selection was built only on the projected branch, so the daemon, running
    /// the rendered prompt, never injected the switch on any turn.
    #[test]
    fn the_deliberation_dial_does_not_need_a_projection() {
        let bare = deliberation(Deliberation::None);
        assert_eq!(bare.optional(NO_THINK), Some(OptionalState::Present));
        assert_eq!(bare.get(THINKING_EFFORT), Some("off"));

        // And it is the same dial the projected path sets, not a second one.
        let projected =
            installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        assert_eq!(projected.optional(NO_THINK), bare.optional(NO_THINK));
        assert_eq!(projected.get(THINKING_EFFORT), bare.get(THINKING_EFFORT));
    }

    #[test]
    fn a_turn_turns_deliberation_off() {
        let sel = installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        assert_eq!(sel.optional(NO_THINK), Some(OptionalState::Present));
        assert_eq!(sel.get(THINKING_EFFORT), Some("off"));
        // And the default is that, because the standing instruction — go and
        // find somebody, talk about your work — is the mission most characters
        // are on most of the time, and it is not a thinking problem.
        assert_eq!(Deliberation::default(), Deliberation::None);
    }

    /// **Work that needs thinking gets it.** The point of the property: a
    /// mission that is a writing problem raises the effort, and the reasoning
    /// block is no longer suppressed.
    #[test]
    fn a_mission_that_needs_thought_turns_deliberation_back_on() {
        let sel = installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::Deep);
        assert_eq!(sel.optional(NO_THINK), Some(OptionalState::Absent));
        assert_eq!(sel.get(THINKING_EFFORT), Some("deep"));

        // Every level names an option the schema actually declares — a selector
        // set to an id with no option falls back to the authored default, which
        // for `thinking_effort` is `balanced`, silently turning thinking on.
        for (level, id) in [
            (Deliberation::None, "off"),
            (Deliberation::Quick, "quick"),
            (Deliberation::Balanced, "balanced"),
            (Deliberation::Deep, "deep"),
            (Deliberation::Exhaustive, "exhaustive"),
        ] {
            assert_eq!(level.effort(), id);
            assert_eq!(Deliberation::named(id), Some(level), "named back");
        }
        assert_eq!(Deliberation::named("Quick"), None);
        assert_eq!(Deliberation::named("medium"), None);
    }

    #[test]
    fn a_turn_pins_its_own_member_in_every_collection() {
        let sel = installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        assert_eq!(sel.get(ANCHOR), Some("identity_anchor/maker"));
        assert_eq!(sel.get(WHO), Some("identity/7"));
        assert_eq!(sel.get(SETTING), Some("world/battle-cities"));
        assert_eq!(
            sel.get(BUILDING),
            Some("place/battle-cities/creators-vault")
        );
    }

    /// **A dream reads the inner life where the anchor was, and no building.**
    /// The same character in the same world, so the people it knows are still
    /// the only people it can meet — but not the self it works as, and not the
    /// room it works in, which are what pulled dreams home to standing still.
    #[test]
    fn a_dream_reads_the_inner_life_in_the_anchors_place_and_no_building() {
        let i = installed();
        let awake = i.selection_for(7, "keeper", "battle-cities", VAULT, Deliberation::None);
        let asleep = i.dreaming_selection_for(7, "keeper", "battle-cities");

        assert_eq!(asleep.get(ANCHOR), Some("identity_anchor/dreaming/keeper"));
        assert_eq!(asleep.get(WHO), awake.get(WHO), "the same person");
        assert_eq!(asleep.get(SETTING), awake.get(SETTING), "the same world");
        assert_eq!(asleep.get(BUILDING), None, "no room to stand in");
        assert_eq!(asleep.optional(NO_THINK), Some(OptionalState::Present));
        assert_eq!(asleep.get(THINKING_EFFORT), Some("off"));
    }

    /// A personality whose file writes no inner life dreams on the generic one,
    /// never on its working anchor.
    #[test]
    fn a_personality_with_no_inner_life_dreams_on_the_generic_one() {
        let sel = installed().dreaming_selection_for(7, "maker", "battle-cities");
        assert_eq!(sel.get(ANCHOR), Some("identity_anchor/dreaming/generic"));
    }

    /// Installed beside the anchors in the same collection, under names that
    /// cannot collide with a personality's own.
    #[test]
    fn inner_lives_install_beside_the_anchors() {
        let mut b = schema(&FOUR);
        let authored = Authored {
            anchors: vec![("keeper".into(), "You keep the tower.".into())],
            inner_lives: vec![
                ("keeper".into(), "You miss the rain.".into()),
                ("maker".into(), "  ".into()),
            ],
            ..Authored::default()
        };
        let out = install(&mut b, &authored, &BTreeMap::new()).unwrap();
        assert_eq!(out.anchors, ["keeper"]);
        assert_eq!(out.inner_lives, ["keeper"], "an empty one is not installed");
        assert!(b.id_for_system_section("identity_anchor/keeper").is_some());
        assert!(b
            .id_for_system_section("identity_anchor/dreaming/keeper")
            .is_some());
        assert!(b
            .id_for_system_section("identity_anchor/dreaming/generic")
            .is_some());
    }

    /// **A character is told about the building it is in, not the world.** The
    /// world-wide member told a character in the Redoubt about six levels of a
    /// vault it had never set foot in, and asked where it was it named a vault
    /// room. Two buildings of one world are two members.
    #[test]
    fn two_buildings_of_one_world_are_two_members() {
        let i = installed();
        let maker = i.selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        let companion = i.selection_for(7, "maker", "battle-cities", REDOUBT, Deliberation::None);
        assert_eq!(maker.get(SETTING), companion.get(SETTING), "one world");
        assert_ne!(
            maker.get(BUILDING),
            companion.get(BUILDING),
            "two buildings"
        );
        assert_eq!(
            companion.get(BUILDING),
            Some(member(BUILDING, &building_key("battle-cities", "tower-redoubt")).as_str())
        );
    }

    /// **Two characters of one personality share the anchor and differ in
    /// identity.** The split the whole module exists for: the expensive, stable
    /// half is per personality and the volatile half is per character.
    #[test]
    fn two_characters_of_one_personality_share_a_floor_and_not_a_name() {
        let mut i = installed();
        i.characters.push(9);
        let perrin = i.selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        let wyneth = i.selection_for(9, "maker", "battle-cities", VAULT, Deliberation::None);

        assert_eq!(perrin.get(ANCHOR), wyneth.get(ANCHOR), "one personality");
        assert_ne!(perrin.get(WHO), wyneth.get(WHO), "two people");
        assert_eq!(perrin.get(BUILDING), wyneth.get(BUILDING), "one vault");
    }

    #[test]
    fn everything_unknown_falls_through_to_the_generic_member() {
        for sel in [
            installed().selection_for(999, "nobody", "nowhere", "nowhere/x", Deliberation::None),
            Installed::default().selection_for(
                7,
                "maker",
                "battle-cities",
                VAULT,
                Deliberation::None,
            ),
        ] {
            for collection in COLLECTIONS {
                assert_eq!(
                    sel.get(collection),
                    Some(member(collection, GENERIC).as_str()),
                    "`{collection}` would have surfaced nothing"
                );
            }
        }
    }

    #[test]
    fn collections_do_not_collide_and_each_is_its_own_selector() {
        assert_ne!(member(ANCHOR, "maker"), member(WHO, "maker"));
        let mut names = COLLECTIONS.to_vec();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(names.len(), n, "two collections share a selector");
    }

    fn schema(collections: &[&str]) -> Builder {
        let mut yaml = String::from(
            "system_prompt:\n  items:\n    - kind: section\n      id: frame\n      content: hi\n",
        );
        for name in collections {
            yaml.push_str(&format!(
                "    - kind: collection\n      name: {name}\n      \
                 selection: {{ kind: always_visible }}\n      sections: []\n"
            ));
        }
        yaml.push_str("layers: []\n");
        Builder::from_yaml(&yaml).unwrap()
    }

    const FOUR: [&str; 4] = [ANCHOR, WHO, SETTING, BUILDING];

    /// **A carried mission has something to select, and a free character does
    /// not.** Selecting nothing is what lets `mission_none` show; selecting the
    /// one member is what hides it.
    #[test]
    fn a_carried_mission_selects_the_one_member_and_a_free_character_selects_none() {
        use candle_conversation::projection::SystemPromptItem;
        let mut b = schema(&[ANCHOR, WHO, SETTING, BUILDING, MISSION]);
        install(&mut b, &Authored::default(), &BTreeMap::new()).unwrap();
        assert!(b.id_for_system_section("mission/carrying").is_some());
        let rule = b.schema().system_prompt.items.iter().find_map(|i| match i {
            SystemPromptItem::Collection(c) if c.name == MISSION => Some(c.selection.clone()),
            _ => None,
        });
        assert!(
            matches!(rule, Some(SelectionRule::Named { ref selector }) if selector == MISSION),
            "{rule:?}"
        );

        let mut sel =
            installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        assert_eq!(sel.get(MISSION), None, "a free character pins no mission");
        carry_mission(&mut sel, false);
        assert_eq!(sel.get(MISSION), Some("mission/carrying"));
        carry_mission(&mut sel, true);
        assert_eq!(sel.get(MISSION), Some(MISSION_SECTION));
    }

    /// **A journal pins exactly the sections that have sealed, and no member of
    /// its own.** Pinning nothing is what lets `journal_none` show.
    #[test]
    fn a_journal_pins_exactly_what_has_sealed() {
        use candle_conversation::projection::SystemPromptItem;
        let mut b = schema(&[ANCHOR, WHO, SETTING, BUILDING, JOURNAL]);
        install(&mut b, &Authored::default(), &BTreeMap::new()).unwrap();
        assert!(
            b.schema().system_prompt.items.iter().any(|i| matches!(
                i,
                SystemPromptItem::Collection(c) if c.name == JOURNAL && c.sections.is_empty()
            )),
            "the journal holds no member of its own"
        );

        let mut sel =
            installed().selection_for(7, "maker", "battle-cities", VAULT, Deliberation::None);
        assert!(
            sel.members(JOURNAL).is_empty(),
            "nothing written pins nothing"
        );
        carry_journal(&mut sel, &[]);
        assert!(
            sel.members(JOURNAL).is_empty(),
            "nothing sealed pins nothing"
        );
        carry_journal(
            &mut sel,
            &["journal/3".to_string(), "journal/close".to_string()],
        );
        assert_eq!(sel.members(JOURNAL), ["journal/3", "journal/close"]);
        carry_journal(&mut sel, &["journal/4".to_string()]);
        assert_eq!(
            sel.members(JOURNAL),
            ["journal/4"],
            "replaced, not added to"
        );
    }

    #[test]
    fn a_schema_with_no_journal_collection_still_installs() {
        let mut b = schema(&FOUR);
        install(&mut b, &Authored::default(), &BTreeMap::new()).unwrap();
        assert!(b.id_for_system_collection(JOURNAL).is_none());
    }

    #[test]
    fn a_schema_with_no_mission_collection_still_installs() {
        let mut b = schema(&FOUR);
        install(&mut b, &Authored::default(), &BTreeMap::new()).unwrap();
        assert!(b.id_for_system_section("mission/carrying").is_none());
    }

    /// The stand-in is read under "What has been asked of you:" and must not
    /// pretend to be the wording, which only the submitted section carries.
    #[test]
    fn the_carrying_member_points_at_the_table_and_does_not_invent_a_brief() {
        assert!(CARRYING.contains("command table"));
        assert!(CARRYING.contains("reported"));
    }

    /// A generic member must read as somebody with less written about them,
    /// never as a prompt with a hole in it.
    #[test]
    fn no_generic_member_admits_to_being_a_default() {
        for (what, text) in [
            ("anchor", GENERIC_ANCHOR),
            ("inner life", GENERIC_INNER_LIFE),
            ("who", GENERIC_WHO),
            ("world", GENERIC_WORLD),
            ("place", GENERIC_PLACE),
            ("stand-in world", STAND_IN_WORLD),
            ("stand-in place", STAND_IN_PLACE),
        ] {
            let lower = text.to_lowercase();
            for leak in [
                "placeholder",
                "default",
                "generic",
                "template",
                "npc",
                "fallback",
            ] {
                assert!(!lower.contains(leak), "the generic {what} says {leak:?}");
            }
            assert!(lower.starts_with("you "), "not second person: {text}");
        }
    }
}
