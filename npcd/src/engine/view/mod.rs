//! What an attached world puts before its characters (`docs/perception_view.md`).
//!
//! The mind's schema declares slots a world fills, and a world's file says where the
//! world is reached. Just before a character decodes, its world is asked once for all
//! of them ([`Views::look`]), with no lock held; what it answers is read in the
//! character's system prompt ([`crate::engine::mind`]). npcd knows slots and texts, and
//! nothing of what they are about.
//!
//! **A world that does not answer leaves what it said last**, and the turn is told how
//! old that is ([`Seen::stale`]).
//!
//! - `attached`: the world, and the call;
//! - `kept`: what it last said, spot by spot;
//! - `news`: what it tells once: what happened, and what has ended;
//! - `remembered`: what the character holds of those who are in it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use candle_conversation::projection::ViewSlot;
use serde_json::Value;

mod attached;
mod kept;
pub mod news;
pub mod remembered;
#[cfg(test)]
mod tests;

pub use attached::{AttachedWorld, Away};
use attached::{local_path, Asking};
pub use kept::Spot;
use kept::Kept;
use news::{News, Told};

use crate::engine::workspace::weight::WakeWords;

/// What a world's file names the address it is reached at by.
const ATTACHED: &str = "attached";

/// What an attached world's file says that it has a workspace by
/// (`docs/world_workspace.md` §6).
const WORKSPACE: &str = "workspace";

/// What such a world's file has the words of its programs under, by how hard they are to
/// be thought about.
const THINKING: &str = "thinking";

/// What it has the command under by which a character with nothing to do rests.
const REST: &str = "rest";

/// What the file of a world with a workspace says of its programs.
#[derive(Clone, Default)]
struct Programs {
    words: Arc<WakeWords>,
    rest: Option<String>,
}

/// The address of a character's jobs. A slot filled from it is npcd's own to write, from
/// the list it keeps ([`crate::engine::workspace`]), and no world is asked for it.
pub const JOBS: &str = "http://local/workspace/jobs/list";

/// How many times running a world must leave a character unanswered before it is
/// called blind: past a restart of the world, which takes a turn or two.
const BLIND_AFTER: u32 = 3;

/// One slot of the schema's, as a world is asked to fill it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub name: String,
    /// The address it is filled from.
    pub from: String,
    pub spots: usize,
}

impl From<&ViewSlot> for Slot {
    fn from(v: &ViewSlot) -> Self {
        Self {
            name: v.name.clone(),
            from: v.from.clone(),
            spots: v.blanks.len(),
        }
    }
}

/// What stands before a character now.
#[derive(Clone, Debug, Default)]
pub struct Seen {
    /// The world it was asked of: what it keeps in a slot is for everybody in it.
    pub world: String,
    /// Each slot by name, and what its spots hold.
    pub slots: Vec<(String, Vec<Option<Spot>>)>,
    /// What the character is told of how old it is, when its world did not answer.
    pub stale: Option<String>,
    /// What its world tells it once, for one who listens ([`Views::listen`]).
    pub news: News,
}

/// The attached worlds, and what each of their characters was last shown.
#[derive(Default)]
pub struct Views {
    worlds: RwLock<HashMap<String, Arc<AttachedWorld>>>,
    /// Those of them that have a workspace, and the words its programs wake a character
    /// by.
    workspaces: RwLock<HashMap<String, Programs>>,
    kept: Mutex<HashMap<(String, u64), Kept>>,
    /// What each of their characters has been told of the news.
    told: Mutex<HashMap<(String, u64), Told>>,
}

impl Views {
    /// Attach each of `worlds`, by id and file, where its file says it is reached,
    /// `attached: http://127.0.0.1:8095`, and no other world. An address that is none
    /// is an error in the log, and its world is npcd's own.
    pub fn follow<'a>(&self, worlds: impl IntoIterator<Item = (&'a str, &'a Value)>) {
        let mut gone: HashSet<String> = {
            let attached = self.worlds.read().expect("attached worlds lock");
            attached.keys().cloned().collect()
        };
        let mut workspaces = HashMap::new();
        for (id, file) in worlds {
            gone.remove(id);
            if file.get(WORKSPACE).and_then(Value::as_bool) == Some(true) {
                let words = WakeWords::of(file.get(THINKING)).unwrap_or_else(|e| {
                    tracing::error!("world `{id}`: its `{THINKING}` is left out: {e}");
                    WakeWords::default()
                });
                let rest = file.get(REST).and_then(Value::as_str);
                let programs = Programs {
                    words: Arc::new(words),
                    rest: rest.map(str::to_string),
                };
                workspaces.insert(id.to_string(), programs);
            }
            let base = match file.get(ATTACHED) {
                None | Some(Value::Null) => None,
                // One that is not text is no address, and is said to be none.
                Some(named) => Some(named.as_str().unwrap_or_default()),
            };
            if let Err(e) = self.attach(id, base) {
                tracing::error!("world `{id}` is not attached: {e}");
            }
        }
        for id in gone {
            self.set(&id, None);
        }
        *self.workspaces.write().expect("workspaces lock") = workspaces;
    }

    /// World `world` is reached at `base` from now on, or with `None` is npcd's own.
    /// `Err` says what is wrong with the address; the world is then not attached.
    pub fn attach(&self, world: &str, base: Option<&str>) -> Result<(), String> {
        let attached = base.map(AttachedWorld::at).transpose();
        let (now, wrong) = match attached {
            Ok(now) => (now, Ok(())),
            Err(e) => (None, Err(e)),
        };
        self.set(world, now);
        wrong
    }

    fn set(&self, world: &str, now: Option<AttachedWorld>) {
        let mut worlds = self.worlds.write().expect("attached worlds lock");
        let same = worlds.get(world).map(|w| w.base()) == now.as_ref().map(|w| w.base());
        if same {
            return;
        }
        match now {
            Some(w) => worlds.insert(world.to_string(), Arc::new(w)),
            None => worlds.remove(world),
        };
        drop(worlds);
        // Another program's hashes say nothing of this one's.
        let mut kept = self.kept.lock().expect("kept views lock");
        kept.retain(|(w, _), _| w != world);
        drop(kept);
        let mut told = self.told.lock().expect("told news lock");
        told.retain(|(w, _), _| w != world);
    }

    fn attached(&self, world: &str) -> Option<Arc<AttachedWorld>> {
        let worlds = self.worlds.read().expect("attached worlds lock");
        worlds.get(world).cloned()
    }

    /// The program `world` is, when its file says that it has a workspace.
    pub fn workspace(&self, world: &str) -> Option<Arc<AttachedWorld>> {
        let has = self.workspaces.read().expect("workspaces lock");
        has.contains_key(world).then(|| self.attached(world)).flatten()
    }

    /// The words `world`'s programs wake a character by.
    pub fn wake_words(&self, world: &str) -> Arc<WakeWords> {
        let has = self.workspaces.read().expect("workspaces lock");
        has.get(world).map(|p| Arc::clone(&p.words)).unwrap_or_default()
    }

    /// The command a character of `world` rests by, where its file says one.
    pub fn rest(&self, world: &str) -> Option<String> {
        let has = self.workspaces.read().expect("workspaces lock");
        has.get(world)?.rest.clone()
    }

    /// Whether `world` fills `slots`: it is attached, and there is a slot to fill. Its
    /// characters read what stands before them there, and no `situation`.
    pub fn fills(&self, world: &str, slots: &[Slot]) -> bool {
        !slots.is_empty() && self.attached(world).is_some()
    }

    /// Ask `world` what stands before `npc_id` in `slots`, every one of them: one call
    /// for each address they are filled from, which is one where they name the same.
    /// `None` for a world that fills none ([`Self::fills`]).
    pub async fn look(&self, npc_id: u64, world: &str, slots: &[Slot]) -> Option<Seen> {
        self.ask(npc_id, world, slots, false).await
    }

    /// [`Self::look`], and hear what the world tells once ([`Seen::news`]): for the mind
    /// itself, which says with [`Self::was_told`] what of it has reached it. Until then
    /// the world tells it again.
    pub async fn listen(&self, npc_id: u64, world: &str, slots: &[Slot]) -> Option<Seen> {
        self.ask(npc_id, world, slots, true).await
    }

    /// `npc_id` was told `news` by `world`.
    pub fn was_told(&self, npc_id: u64, world: &str, news: &News) {
        let mut told = self.told.lock().expect("told news lock");
        let told = told.entry((world.to_string(), npc_id)).or_default();
        told.was_told(news);
    }

    async fn ask(
        &self,
        npc_id: u64,
        world: &str,
        slots: &[Slot],
        listens: bool,
    ) -> Option<Seen> {
        let attached = self.attached(world).filter(|_| !slots.is_empty())?;
        let key = (world.to_string(), npc_id);
        let had = {
            let kept = self.kept.lock().expect("kept views lock");
            kept.get(&key).cloned().unwrap_or_default()
        };
        // Said at one address alone, or what happened would be told twice.
        let mut told = listens.then(|| {
            let told = self.told.lock().expect("told news lock");
            told.get(&key).cloned().unwrap_or_default()
        });
        let mut news = News::default();
        let mut now = had.clone();
        let mut from: BTreeMap<&str, Vec<&Slot>> = BTreeMap::new();
        for slot in slots {
            from.entry(slot.from.as_str()).or_default().push(slot);
        }
        let mut unanswered: Vec<&Slot> = Vec::new();
        let mut last_why = None;
        for (address, slots) in from {
            let asked = Instant::now();
            let told = told.take();
            let answer = match local_path(address) {
                Some(path) => {
                    let asking = Asking {
                        character: npc_id.to_string(),
                        have: slots
                            .iter()
                            .map(|s| (s.name.as_str(), had.have(s)))
                            .collect(),
                        told: told.as_ref().map(|t| t.ended.clone()).unwrap_or_default(),
                        heard_to: told.as_ref().map(|t| t.heard_to),
                    };
                    let answer = attached.perceive(path, &asking).await;
                    answer.map_err(|e| e.to_string())
                }
                None => Err("it is not an address of the world's".into()),
            };
            match answer {
                Ok((answer, said)) => {
                    now.take(&slots, answer, Instant::now());
                    if told.is_some() {
                        let mut all = self.told.lock().expect("told news lock");
                        news = all.entry(key.clone()).or_default().new_in(said);
                    }
                    tracing::debug!(
                        npc = npc_id,
                        world,
                        ms = asked.elapsed().as_millis() as u64,
                        "the world said what stands before the character"
                    );
                }
                Err(why) => {
                    tracing::warn!(
                        npc = npc_id,
                        world,
                        address,
                        ms = asked.elapsed().as_millis() as u64,
                        "the world did not say what stands before the character: {why}"
                    );
                    unanswered.extend(slots);
                    last_why = Some(why);
                }
            }
        }
        match last_why {
            Some(why) => now.not_answered(why),
            None => now.unanswered = None,
        }
        if let Some((BLIND_AFTER, why)) = &now.unanswered {
            tracing::error!(
                npc = npc_id,
                world,
                "the character is blind: its world has not said what stands before it \
                 {BLIND_AFTER} times running: {why}"
            );
        }
        let stale = (!unanswered.is_empty()).then(|| {
            let oldest = unanswered
                .iter()
                .map(|s| now.answered_at(s))
                .min()
                .flatten();
            staleness(oldest.map(|at| at.elapsed()))
        });
        let seen = Seen {
            world: world.to_string(),
            slots: slots
                .iter()
                .map(|s| (s.name.clone(), now.spots(s).to_vec()))
                .collect(),
            stale,
            news,
        };
        self.kept
            .lock()
            .expect("kept views lock")
            .insert(key, now);
        Some(seen)
    }

    /// How often running `npc_id`'s world has not said what stands before it, and why,
    /// once that is [`BLIND_AFTER`] times or more: what an operator is shown.
    pub fn blind(&self, npc_id: u64) -> Option<(u32, String)> {
        let kept = self.kept.lock().expect("kept views lock");
        let of = kept.iter().filter(|((_, id), _)| *id == npc_id);
        of.filter_map(|(_, k)| k.unanswered.clone())
            .find(|(times, _)| *times >= BLIND_AFTER)
    }

    /// Character `npc_id` is gone.
    pub fn forget(&self, npc_id: u64) {
        let mut kept = self.kept.lock().expect("kept views lock");
        kept.retain(|(_, id), _| *id != npc_id);
        drop(kept);
        let mut told = self.told.lock().expect("told news lock");
        told.retain(|(_, id), _| *id != npc_id);
    }
}

/// What a character is told when its world did not answer and what it reads was said
/// `ago`, or never.
fn staleness(ago: Option<Duration>) -> String {
    match ago {
        Some(ago) => format!(
            "You cannot see how things stand now. What you see is as it was {} ago.",
            spoken(ago)
        ),
        None => "You cannot see how things stand now, and have not seen it before.".into(),
    }
}

/// A length of time as it is said: in its largest whole unit.
fn spoken(ago: Duration) -> String {
    let s = ago.as_secs();
    let (n, unit) = match s {
        0..=59 => (s.max(1), "second"),
        60..=3599 => (s / 60, "minute"),
        3600..=86_399 => (s / 3600, "hour"),
        _ => (s / 86_400, "day"),
    };
    format!("{n} {unit}{}", if n == 1 { "" } else { "s" })
}
