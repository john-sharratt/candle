//! A conversation's working set of the knowledge base's sections
//! (`docs/provenance_system_collection.md` §3, §4;
//! `docs/placed_section_layout.md` §3.5c): each section's momentum, the kind
//! it was scored in and its file, and the order the placed sections keep.
//!
//! Provenance proposes: a question's first reading runs the three phases
//! (`docs/provenance_selection_v2.md` §9.10) and the files they place become
//! the set's members, in placing order ([`FilesSet::choose`]), until the next
//! question; each window of the question's reasoning that places files the
//! set does not hold joins them to it ([`FilesSet::widen`], §3.1). The fill
//! decides what of the set is placed; the
//! set keeps the knowledge base's range as it was placed ([`RangeScope`]), so
//! a reprojection never passes a section it keeps — a newcomer enters beside
//! the question, after the placed ones (`docs/placed_section_layout.md` §3.2).
//!
//! The model's own index ranks it: each section's hit momentum this question
//! ([`Momentum`]) — first folded from the question's first reading, then from
//! every decode step — says what is weakest and leaves; a section the index has
//! not read ranks by its scan momentum ([`FilesSet::order_score`]). Every
//! decision of a step is taken on the placed sections' momenta as shares of
//! the range's attention (`super::scope::nucleus`): which sections are locked
//! into it, what enters and what leaves.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::key::{FileKey, SectionKey};
use super::lead::{seat_score, Lead};
use super::scope::{relock, shares, Bars, Candidate, Momentum, RangeScope};
use crate::projection::GroupId;

/// What a conversation's knowledge base holds, when it is not provenance's
/// to choose (§12 D11).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum FilesPin {
    /// Provenance chooses: the fill places the set's strongest sections.
    #[default]
    Free,
    /// Nothing: `files_open` with no file under it — a calibration's empty
    /// frame.
    Empty,
    /// These sections alone, in this order — a calibration's draft holds one,
    /// a probe the whole files it names.
    Only(Vec<SectionKey>),
}

/// Where one section stands in the set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionStanding {
    pub momentum: f32,
    /// The kind it was last scored in.
    pub kind: GroupId,
    /// The file it is a section of.
    pub file: FileKey,
}

/// One conversation's sections and their momentum.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FilesSet {
    /// Every scored section's standing. Shared between the substrate's
    /// versions until a scan folds into it ([`Self::observe`]), the one edit
    /// that changes it: a decode step's edit of the set copies the range, the
    /// hits and the locks, and not every section the scan has scored.
    pub members: Arc<BTreeMap<SectionKey, SectionStanding>>,
    /// The knowledge base's range as the last projection placed it; `None`
    /// before the opening.
    pub scope: Option<RangeScope>,
    /// Sections whose hit rate evicted them during this request: none comes
    /// back by momentum before the next question.
    pub evicted: BTreeSet<SectionKey>,
    /// Files the turn's own reads hold verbatim in the dialogue: none of
    /// their sections placed until the next question
    /// ([`Self::clear_withheld`]), unless already placed, which keeps its
    /// place.
    pub withheld: BTreeSet<FileKey>,
    /// What the knowledge base holds when it is pinned; [`FilesPin::Free`]
    /// for every dialogue.
    pub pin: FilesPin,
    /// Each section's hit momentum this question: the question's first
    /// reading's rates taken whole, then every decode step's folded in. Emptied
    /// by a new question ([`Self::clear_withheld`]).
    pub hits: Momentum,
    /// The placed sections locked to their positions at the last step — the
    /// nucleus of the range's attention ([`Self::relock`]) — each with the
    /// share it locked at. Emptied by a new question.
    pub locked: BTreeMap<SectionKey, f32>,
    /// The sections locked at the last step the range was engaged. A step that
    /// reads the range no more than the rest of the slot locks nothing, and
    /// the range goes in and out of it from one step to the next, so these
    /// hold their places until an engaged step locks again
    /// ([`Self::keeps_place`]). Emptied by a new question.
    pub last_locked: BTreeSet<SectionKey>,
    /// The question's first reading chose the set's members by the three
    /// phases ([`Self::choose`]): they stand until the next question, and no
    /// scan feeds the set meanwhile. Cleared by a new question.
    pub chosen: bool,
    /// A projection has laid the range out for this question's choice: from
    /// here on the room a boundary clears is the decode's to fill
    /// ([`Self::fill_range`]). Cleared by a new question and by its choice.
    pub opened: bool,
    /// The sections a tool's read asked for this question ([`Self::promote`]).
    pub asked: BTreeSet<SectionKey>,
    /// The tokens the decode's own reads brought in since the last boundary
    /// ([`Self::admit`], [`ENTRY_SHARE`]).
    pub entered: usize,
    /// What the reasoning's last window added to the set, until a projection
    /// places any of it ([`Self::fill_range`]).
    pub widened: BTreeSet<SectionKey>,
    /// A calibration run's lead section while it is held
    /// (`docs/calibration_experience.md` §2): first in the first reading's
    /// choice, seated at the top of the hit momentum, locked beside the
    /// question and never counted toward eviction, until
    /// [`Self::release_lead`] makes it an ordinary section.
    pub lead: Option<Lead>,
    /// The sections experience proposed this question that joined the set
    /// ([`Self::propose`]): what the placements' telemetry attributes to
    /// experience. Cleared by a new question.
    pub by_experience: BTreeSet<SectionKey>,
}

/// The momentum the first of a chosen set's sections stands at: the top of
/// the band, each later one a step down, so the set's order is the order the
/// placement chose and every chosen section ranks above an unread one.
pub const CHOSEN_TOP: f32 = 1000.0;

/// One part in this many of the range a boundary leaves empty for the steps
/// after it to fill ([`FilesSet::make_room`]): 22K of zend's 360K positions,
/// about eight sections a reprojection cadence.
pub const ROOM_SHARE: usize = 16;

/// One part in this many of the range may enter between two boundaries once it
/// is open: 5.6K of zend's 360K positions, about two sections. Each one's head
/// is read behind every other, ~0.4 s on a busy card, for every conversation on
/// it. Unbounded, entries fed on themselves: weak files thin the share an entry
/// has to hold, and one step let 33 sections in (BlackWorld, 2026-12-25).
pub const ENTRY_SHARE: usize = 64;

/// `section`'s place in the order: its hit momentum on the 0–1000 band, or —
/// not yet read by the index this question — its scan momentum taken off the
/// band into 0–1, so among the unread the scan orders and nearly every section
/// the index reads ranks above them; `None` for one neither ranks.
fn order_score(
    hits: &Momentum,
    members: &BTreeMap<SectionKey, SectionStanding>,
    section: SectionKey,
) -> Option<f32> {
    hits.score(section)
        .or_else(|| members.get(&section).map(|s| s.momentum / 1000.0))
}

impl FilesSet {
    /// Whether the provenance scan feeds this set. A pinned set is never
    /// scanned: the pin says what is placed, the pin's own order stands where
    /// the index has not read a section, and the index's hit momentum orders
    /// the rest (`docs/placed_section_layout.md` §3.2) — so a pinned knowledge
    /// base costs no scan of the whole corpus. Nor is a set its question's
    /// first reading chose ([`Self::chosen`]).
    pub fn scanned(&self) -> bool {
        self.pin == FilesPin::Free && !self.chosen
    }

    /// The question's first reading chose `sections`, best first: they are
    /// the set's members, the first at [`CHOSEN_TOP`] and each next a step
    /// down, the rest of the set gone, and no scan feeds it until the next
    /// question (`docs/provenance_selection_v2.md` §8).
    pub fn choose(&mut self, sections: &[(SectionKey, FileKey, GroupId)]) {
        // A held lead goes first (`super::lead`).
        let led;
        let sections = match self.lead {
            Some(lead) => {
                led = lead.ahead_of(sections);
                led.as_slice()
            }
            None => sections,
        };
        let n = sections.len().max(1) as f32;
        self.members = Arc::new(
            sections
                .iter()
                .enumerate()
                .map(|(i, &(section, file, kind))| {
                    (
                        section,
                        SectionStanding {
                            momentum: CHOSEN_TOP * (n - i as f32) / n,
                            kind,
                            file,
                        },
                    )
                })
                .collect(),
        );
        self.chosen = true;
        self.opened = false;
    }

    /// A window of the question's reasoning chose `sections`, best first
    /// (`docs/provenance_selection_v2.md` §3.1): those the set does not hold
    /// join it, the first at [`CHOSEN_TOP`] and each next a step down, so the
    /// newest reasoning's choice leads residency (`scope::resident`) and the
    /// decode's own reads decide whether it enters the range. A member keeps
    /// its standing, and nothing already placed moves. The sections that
    /// joined.
    pub fn widen(&mut self, sections: &[(SectionKey, FileKey, GroupId)]) -> Vec<SectionKey> {
        let fresh: Vec<&(SectionKey, FileKey, GroupId)> = sections
            .iter()
            .filter(|(k, _, _)| !self.members.contains_key(k))
            .collect();
        if fresh.is_empty() {
            return Vec::new();
        }
        let n = fresh.len() as f32;
        let members = Arc::make_mut(&mut self.members);
        for (i, &&(section, file, kind)) in fresh.iter().enumerate() {
            members.insert(
                section,
                SectionStanding {
                    momentum: CHOSEN_TOP * (n - i as f32) / n,
                    kind,
                    file,
                },
            );
        }
        let joined: Vec<SectionKey> = fresh.iter().map(|(k, _, _)| *k).collect();
        self.widened = joined.iter().copied().collect();
        joined
    }

    /// Experience proposed `sections`, best first
    /// (`docs/calibration_experience.md` §4): those the set does not hold join
    /// it below every member, the first highest, so they stand behind every
    /// section the three phases chose. Residency and the decode's own reads
    /// decide whether they enter the range; nothing already held moves. The
    /// sections that joined.
    pub fn propose(&mut self, sections: &[(SectionKey, FileKey, GroupId)]) -> Vec<SectionKey> {
        let fresh: Vec<&(SectionKey, FileKey, GroupId)> = sections
            .iter()
            .filter(|(k, _, _)| !self.members.contains_key(k))
            .collect();
        if fresh.is_empty() {
            return Vec::new();
        }
        let floor = self
            .members
            .values()
            .map(|s| s.momentum)
            .fold(CHOSEN_TOP, f32::min);
        let n = fresh.len() as f32;
        let members = Arc::make_mut(&mut self.members);
        for (i, &&(section, file, kind)) in fresh.iter().enumerate() {
            members.insert(
                section,
                SectionStanding {
                    momentum: floor * (n - i as f32) / (n + 1.0),
                    kind,
                    file,
                },
            );
            self.by_experience.insert(section);
        }
        fresh.iter().map(|(k, _, _)| *k).collect()
    }

    /// A tool's read of the knowledge base asked for `sections`, best first
    /// (`docs/calibration_experience.md` §2): placed rather than written into
    /// the dialogue, they join the set above every member and take the top of
    /// the hit momentum, the first highest, so the next projection seats them
    /// beside the question; after it the decode orders them as any section.
    /// A section an eviction sent out comes back: the read asked for it.
    pub fn promote(&mut self, sections: &[(SectionKey, FileKey, GroupId)]) {
        let n = sections.len() as f32;
        let top = self
            .members
            .values()
            .map(|s| s.momentum)
            .fold(CHOSEN_TOP, f32::max);
        let members = Arc::make_mut(&mut self.members);
        for (i, &(section, file, kind)) in sections.iter().enumerate() {
            members.insert(
                section,
                SectionStanding {
                    momentum: top + (n - i as f32),
                    kind,
                    file,
                },
            );
            self.evicted.remove(&section);
            self.asked.insert(section);
        }
        // Seated last first, so the first stands highest.
        for &(section, _, _) in sections.iter().rev() {
            let score = seat_score(self.hits.highest());
            self.hits.seat(section, score);
        }
    }

    /// Keep `files` from being placed until [`Self::clear_withheld`]: a file
    /// the turn read stands verbatim in the dialogue, and placed again it
    /// would be carried twice. A section already placed keeps its place.
    pub fn withhold(&mut self, files: impl IntoIterator<Item = FileKey>) {
        self.withheld.extend(files);
    }

    /// A new question starts: every withheld file may be placed again, and
    /// the range is compacted — the holes the sections that left behind them
    /// close, between requests, where no decoded token is attending
    /// (`docs/placed_section_layout.md` §3.2).
    pub fn clear_withheld(&mut self) {
        self.withheld.clear();
        self.evicted.clear();
        self.hits = Momentum::default();
        self.locked.clear();
        self.last_locked.clear();
        self.chosen = false;
        self.opened = false;
        self.asked.clear();
        self.widened.clear();
        self.by_experience.clear();
        if let Some(scope) = self.scope.as_mut() {
            scope.compact();
        }
    }

    /// `sections` leave the range, each leaving a hole, and stay out until
    /// the next question; how many left. A held lead does not leave.
    pub fn evict(&mut self, sections: &[SectionKey]) -> usize {
        let held = self.held_lead();
        let Some(scope) = self.scope.as_mut() else {
            return 0;
        };
        let mut left = 0;
        for &s in sections.iter().filter(|&&s| Some(s) != held) {
            if scope.leave(s) {
                self.evicted.insert(s);
                left += 1;
            }
        }
        left
    }

    /// Fold one reading's hit `rates` into the hit momentum
    /// ([`Momentum::observe`]): a section's first rate this question is taken
    /// whole.
    pub fn observe_hits(&mut self, rates: &HashMap<SectionKey, f32>) {
        self.hits.observe(rates.iter().map(|(&k, &r)| (k, r)));
    }

    /// `section`'s place in the range's order: its hit momentum this question,
    /// or its scan momentum when the index has not read it; `None` for one
    /// neither ranks.
    pub fn order_score(&self, section: SectionKey) -> Option<f32> {
        order_score(&self.hits, &self.members, section)
    }

    /// Every placed section with a hit momentum this question, top first.
    pub fn placed_momenta(&self) -> Vec<(SectionKey, f32)> {
        self.standing()
            .into_iter()
            .filter(|&(k, _)| self.hits.score(k).is_some())
            .collect()
    }

    /// Every placed section from the range's front, with its hit momentum, zero
    /// for one not read yet.
    pub fn standing(&self) -> Vec<(SectionKey, f32)> {
        self.scope.as_ref().map_or_else(Vec::new, |scope| {
            scope
                .sections()
                .map(|e| (e.key, self.hits.score(e.key).unwrap_or(0.0)))
                .collect()
        })
    }

    /// Every placed file with a hit momentum this question — its placed
    /// sections' momenta summed, its share of the range's attention — in the
    /// order the files' highest sections stand.
    pub fn placed_file_momenta(&self) -> Vec<(FileKey, f32)> {
        let Some(scope) = self.scope.as_ref() else {
            return Vec::new();
        };
        let mut out: Vec<(FileKey, f32)> = Vec::new();
        for e in scope.sections() {
            let Some(m) = self.hits.score(e.key) else {
                continue;
            };
            match out.iter_mut().find(|(f, _)| *f == e.file) {
                Some((_, sum)) => *sum += m,
                None => out.push((e.file, m)),
            }
        }
        out
    }

    /// Lock this step's files ([`relock`]): the nucleus of the placed files'
    /// momenta, those locked before kept while within the wider one and
    /// holding half the share they locked at, none while the range is not
    /// `engaged`. Every placed section of a locked file is locked at the
    /// file's share, so the file keeps its place ([`Self::keeps_place`]).
    pub fn relock(&mut self, engaged: bool) {
        let Some(scope) = self.scope.as_ref() else {
            self.locked.clear();
            self.last_locked.clear();
            return;
        };
        let file_of: HashMap<SectionKey, FileKey> =
            scope.sections().map(|e| (e.key, e.file)).collect();
        let was: BTreeMap<FileKey, f32> = self
            .locked
            .iter()
            .filter_map(|(k, &at)| file_of.get(k).map(|&f| (f, at)))
            .collect();
        let files = self.placed_file_momenta();
        let locked = relock(&was, &files, engaged);
        let mut out: BTreeMap<SectionKey, f32> = scope
            .sections()
            .filter_map(|e| locked.get(&e.file).map(|&at| (e.key, at)))
            .collect();
        // A held lead is locked wherever the momenta leave it, at its file's
        // share.
        if let Some(lead) = self.lead.filter(|l| self.places(l.section)) {
            let share = file_of
                .get(&lead.section)
                .and_then(|f| shares(&files).get(f).copied())
                .unwrap_or(0.0);
            out.insert(lead.section, share);
        }
        if engaged {
            self.last_locked = out.keys().copied().collect();
        }
        self.locked = out;
    }

    /// Whether `section` holds its place against what enters the range: locked
    /// now, or at the last step the range was
    /// engaged.
    pub fn keeps_place(&self, section: SectionKey) -> bool {
        self.locked.contains_key(&section) || self.last_locked.contains(&section)
    }

    /// Lead with `lead` (`super::lead`): the next first reading puts it first
    /// and seats it at the top, and it is held until [`Self::release_lead`].
    pub fn set_lead(&mut self, lead: Lead) {
        self.lead = Some(lead);
    }

    /// Seat the held lead above the highest hit momentum the first reading
    /// rated, so the opening orders it beside the question.
    pub fn seat_lead(&mut self) {
        if let Some(lead) = self.lead {
            let score = seat_score(self.hits.highest());
            self.hits.seat(lead.section, score);
        }
    }

    /// The held lead's section, if one is held.
    pub fn held_lead(&self) -> Option<SectionKey> {
        self.lead.map(|l| l.section)
    }

    /// Release the held lead to the range's ordinary order: from now on it is
    /// reordered, unlocked and evicted as any section is. Whether one was held.
    pub fn release_lead(&mut self) -> bool {
        let held = self.lead.take();
        if let Some(lead) = held {
            // Its lock was the hold's: the next relock decides it afresh.
            self.locked.remove(&lead.section);
            self.last_locked.remove(&lead.section);
        }
        held.is_some()
    }

    /// The share of the range's attention the weakest locked file holds —
    /// what a section entering must hold to be among what the range is read
    /// by — or an even share of the placed files when none is locked; 0 for a
    /// range nothing in which has a momentum.
    pub fn edge_share(&self) -> f32 {
        let share = shares(&self.placed_file_momenta());
        let Some(scope) = self.scope.as_ref() else {
            return 0.0;
        };
        scope
            .sections()
            .filter(|e| self.locked.contains_key(&e.key))
            .filter_map(|e| share.get(&e.file).copied())
            .min_by(f32::total_cmp)
            .unwrap_or(match share.len() {
                0 => 0.0,
                n => 1.0 / n as f32,
            })
    }

    /// This step's bars (`Bars::knowledge_base`): from the placed sections'
    /// `rates` this step and the share at the lock's edge.
    pub fn step_bars(&self, rates: &HashMap<SectionKey, f32>) -> Bars {
        let placed: Vec<f32> = self.scope.as_ref().map_or_else(Vec::new, |s| {
            s.sections()
                .map(|e| rates.get(&e.key).copied().unwrap_or(0.0))
                .collect()
        });
        Bars::knowledge_base(placed.iter().sum(), placed.len(), self.edge_share())
    }

    /// A step's entries: every one of `candidates` at or over `bars`' entry
    /// bar by `rate` enters the range's empty positions, strongest first
    /// ([`RangeScope::admit`]), so nothing placed moves or leaves for it; the
    /// sections that entered. One an eviction sent out this request stays out,
    /// and so does one of a file withheld since the candidates were chosen. A
    /// section that enters brings its `groups` entry — the other sections of
    /// its part of the file (`files::groups`) — each not evicted and of a file
    /// not withheld.
    pub fn admit(
        &mut self,
        rate: impl Fn(SectionKey) -> f32,
        candidates: &[Candidate],
        groups: &HashMap<SectionKey, Vec<Candidate>>,
        bars: &Bars,
    ) -> Vec<SectionKey> {
        let Some(scope) = self.scope.as_mut() else {
            return Vec::new();
        };
        let (evicted, withheld) = (&self.evicted, &self.withheld);
        let may = |c: &Candidate| !evicted.contains(&c.key) && !withheld.contains(&c.file);
        let open: Vec<Candidate> = candidates.iter().filter(|c| may(c)).copied().collect();
        let room = (scope.positions / ENTRY_SHARE).saturating_sub(self.entered);
        let entered = scope.admit(
            rate,
            |k| {
                groups
                    .get(&k)
                    .map_or_else(Vec::new, |g| g.iter().filter(|c| may(c)).copied().collect())
            },
            &open,
            bars,
            room,
        );
        self.entered += entered
            .iter()
            .filter_map(|&k| scope.entry(k))
            .map(|e| e.tokens)
            .sum::<usize>();
        entered
    }

    /// A boundary's sections the decode stopped reading, `unread`, leave,
    /// weakest first, until [`ROOM_SHARE`] of the range stands empty
    /// ([`Self::evict`]); how many left. The rest stay for the next boundary:
    /// let go all at once, a quarter of the range left and was refilled every
    /// cadence, and one answer read 471 sections in (BlackWorld, 2026-12-24).
    pub fn evict_unread(&mut self, unread: &[SectionKey]) -> usize {
        let mut weakest: Vec<SectionKey> = unread.to_vec();
        weakest.sort_by(|a, b| {
            let of = |k: &SectionKey| self.order_score(*k).unwrap_or(0.0);
            of(a).total_cmp(&of(b)).then(a.cmp(b))
        });
        let mut left = 0;
        for key in weakest {
            let clear = self
                .scope
                .as_ref()
                .is_none_or(|s| s.free() >= s.positions / ROOM_SHARE);
            if clear {
                break;
            }
            left += self.evict(&[key]);
        }
        left
    }

    /// A boundary's clearing: the weakest placed sections by
    /// [`Self::order_score`] leave until [`ROOM_SHARE`] of the range stands
    /// empty, for the steps until the next boundary to fill
    /// ([`RangeScope::make_room`]). None the decode is reading leaves
    /// ([`Self::keeps_place`]), nor a held lead. One that left has left as an
    /// evicted one has and stays out until the next question, so two sections
    /// over the bar never trade places boundary after boundary. The next steps'
    /// entries are counted from here. How many left.
    pub fn make_room(&mut self) -> usize {
        self.entered = 0;
        let held = self.held_lead();
        let Some(mut scope) = self.scope.take() else {
            return 0;
        };
        let room = scope.positions / ROOM_SHARE;
        let out = scope.make_room(
            room,
            |k| self.order_score(k),
            |k| Some(k) == held || self.keeps_place(k),
        );
        self.scope = Some(scope);
        self.evicted.extend(out.iter().copied());
        out.len()
    }

    /// Enter `picked`, strongest first, into `scope`, the range a projection
    /// lays out from this set's, beside the question
    /// ([`RangeScope::fill_over`]): the weakest placed sections by
    /// [`Self::order_score`] leave for what does not fit, but none of `picked`,
    /// none the decode is reading ([`Self::keeps_place`]) and no held lead.
    ///
    /// **Once the range is open two things enter here**: what a tool asked for
    /// ([`Self::promote`]), and the best of what the reasoning's last window
    /// chose ([`Self::widen`]), up to [`ENTRY_SHARE`] of the range and into what
    /// is free. The rest of the set stands ready beside the range, for the
    /// decode's own reads to bring in ([`Self::admit`]). With everything a
    /// window chose placed, one answer's range was laid out 148 times in 3,000
    /// tokens; with nothing, no answer file was brought in while reasoning in
    /// 69 questions (BlackWorld, 2026-12-24).
    pub fn fill_range(&self, scope: &mut RangeScope, picked: &[Candidate]) {
        let room = scope.positions / ENTRY_SHARE;
        let mut taken = 0;
        let widened: Vec<Candidate> = picked
            .iter()
            .filter(|c| self.opened && self.widened.contains(&c.key) && !scope.holds(c.key))
            .take_while(|c| {
                let enters = taken < room;
                taken += c.tokens;
                enters
            })
            .copied()
            .collect();
        let picked: Vec<Candidate> = picked
            .iter()
            .filter(|c| !self.opened || self.asked.contains(&c.key))
            .copied()
            .collect();
        let held = self.held_lead();
        let picks: BTreeSet<SectionKey> = picked.iter().map(|c| c.key).collect();
        scope.fill_over(
            &picked,
            |k| self.order_score(k),
            |k| picks.contains(&k) || Some(k) == held || self.keeps_place(k),
        );
        scope.fill(&widened);
    }

    /// `section`'s scan momentum in the set — what the fill chooses by — or
    /// `None` for a section the set does not hold.
    pub fn momentum_of(&self, section: SectionKey) -> Option<f32> {
        self.members.get(&section).map(|s| s.momentum)
    }

    /// Whether `section` is placed.
    pub fn places(&self, section: SectionKey) -> bool {
        self.scope.as_ref().is_some_and(|s| s.holds(section))
    }

    /// The set's sections of `kind` a projection may place, strongest first
    /// (ties by key): one of a withheld file only while it is placed.
    pub fn ranked(&self, kind: GroupId) -> Vec<(SectionKey, f32)> {
        let mut out: Vec<(SectionKey, f32)> = self
            .members
            .iter()
            .filter(|(_, s)| s.kind == kind)
            .filter(|(&k, s)| !self.withheld.contains(&s.file) || self.places(k))
            .map(|(&k, s)| (k, s.momentum))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Every section of the set that may enter the range during this request,
    /// strongest first (ties by key), whatever its kind: none an eviction
    /// sent out, none of a withheld file. A pinned set's range is its pin's,
    /// and none may enter it.
    pub fn may_enter(&self) -> Vec<(SectionKey, f32)> {
        if self.pin != FilesPin::Free {
            return Vec::new();
        }
        let mut out: Vec<(SectionKey, f32)> = self
            .members
            .iter()
            .filter(|(k, s)| !self.evicted.contains(k) && !self.withheld.contains(&s.file))
            .map(|(&k, s)| (k, s.momentum))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }

    /// Remember `scope` as the range a projection placed.
    pub fn set_scope(&mut self, scope: RangeScope) {
        if self.widened.iter().any(|&k| scope.holds(k)) {
            self.widened.clear();
        }
        self.scope = Some(scope);
        self.opened = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bars every candidate a test admits at 900 is over.
    const BARS: Bars = Bars {
        entry: 50.0,
        evict: 1.0,
        evict_steps: 64,
    };

    fn kind(raw: u32) -> GroupId {
        GroupId::from_raw(raw).unwrap()
    }

    fn standing(momentum: f32, file: u64) -> SectionStanding {
        SectionStanding {
            momentum,
            kind: kind(1),
            file: FileKey(file),
        }
    }

    /// **A tool's read puts its sections above everything, first highest**,
    /// and brings back one an eviction sent out.
    #[test]
    fn a_tools_read_promotes_its_sections_above_everything() {
        let (a, b, x, y) = (SectionKey(1), SectionKey(2), SectionKey(8), SectionKey(9));
        let mut set = FilesSet::default();
        set.choose(&[(a, FileKey(10), kind(1)), (b, FileKey(20), kind(1))]);
        set.observe_hits(&HashMap::from([(a, 900.0)]));
        set.evicted.insert(y);
        set.promote(&[(x, FileKey(80), kind(1)), (y, FileKey(90), kind(1))]);
        let ranked: Vec<SectionKey> = set.ranked(kind(1)).iter().map(|&(k, _)| k).collect();
        assert_eq!(ranked, vec![x, y, a, b]);
        assert!(set.order_score(x) > set.order_score(y));
        assert!(set.order_score(y) > set.order_score(a));
        assert!(!set.evicted.contains(&y));
    }

    /// **Experience's proposals join below every member, first highest**,
    /// are remembered as experience's until the next question, and leave
    /// every member where it stood.
    #[test]
    fn proposals_join_below_every_member() {
        let (a, b, p, q) = (SectionKey(1), SectionKey(2), SectionKey(5), SectionKey(6));
        let mut set = FilesSet::default();
        set.choose(&[(a, FileKey(10), kind(1)), (b, FileKey(20), kind(1))]);
        let before = set.members.clone();
        let joined = set.propose(&[
            (p, FileKey(50), kind(1)),
            (a, FileKey(10), kind(1)),
            (q, FileKey(60), kind(1)),
        ]);
        assert_eq!(joined, vec![p, q]);
        assert_eq!(set.members[&a], before[&a]);
        assert_eq!(set.members[&b], before[&b]);
        let ranked: Vec<SectionKey> = set.ranked(kind(1)).iter().map(|&(k, _)| k).collect();
        assert_eq!(ranked, vec![a, b, p, q]);
        assert_eq!(set.members[&p].momentum, 500.0 * 2.0 / 3.0);
        assert_eq!(set.by_experience, BTreeSet::from([p, q]));
        assert!(set.propose(&[(p, FileKey(50), kind(1))]).is_empty());
        set.clear_withheld();
        assert!(set.by_experience.is_empty());
    }

    /// **A held lead is first, on top, locked and kept; released, it is an
    /// ordinary section** (`docs/calibration_experience.md` §2).
    #[test]
    fn a_held_lead_is_first_on_top_locked_and_kept_until_released() {
        let (lead_key, a, b) = (SectionKey(7), SectionKey(1), SectionKey(2));
        let lead = Lead {
            section: lead_key,
            file: FileKey(70),
            kind: kind(1),
        };
        let mut set = FilesSet::default();
        set.set_lead(lead);
        // First in the choice, though the three phases ranked it nowhere.
        set.choose(&[(a, FileKey(10), kind(1)), (b, FileKey(20), kind(1))]);
        assert_eq!(set.ranked(kind(1))[0].0, lead_key);
        // Seated one above the highest the first reading rated.
        set.observe_hits(&HashMap::from([(a, 900.0), (b, 300.0)]));
        set.seat_lead();
        assert_eq!(set.order_score(lead_key), Some(901.0));
        // Placed, it is locked whatever the momenta's nucleus says.
        let mut scope = RangeScope::new(1_000);
        for k in [lead_key, a, b] {
            scope.enter(Candidate::alone(k, 10), false);
        }
        set.set_scope(scope);
        set.relock(false);
        assert!(set.locked.contains_key(&lead_key));
        // An eviction cannot take it while it is held…
        assert_eq!(set.evict(&[lead_key]), 0);
        assert!(set.places(lead_key));
        // …and once released it is an ordinary section.
        assert!(set.release_lead());
        assert!(!set.release_lead(), "released once");
        assert_eq!(set.held_lead(), None);
        set.relock(false);
        assert!(!set.locked.contains_key(&lead_key));
        assert_eq!(set.evict(&[lead_key]), 1);
        assert!(!set.places(lead_key));
    }

    /// **A chosen set ranks in the order chosen and stands until the next
    /// question**: of four chosen sections the first is at the top of the
    /// band and each next a quarter lower; what was there before is gone; no
    /// scan feeds the set until a new question, which keeps the members.
    #[test]
    fn a_chosen_set_ranks_in_the_order_chosen() {
        let (a, b, c, old) = (SectionKey(1), SectionKey(2), SectionKey(3), SectionKey(9));
        let mut set = FilesSet::default();
        Arc::make_mut(&mut set.members).insert(old, standing(900.0, 1));
        set.choose(&[
            (a, FileKey(7), kind(1)),
            (b, FileKey(8), kind(2)),
            (c, FileKey(8), kind(1)),
            (SectionKey(4), FileKey(9), kind(1)),
        ]);
        assert_eq!(
            set.ranked(kind(1)),
            vec![(a, 1000.0), (c, 500.0), (SectionKey(4), 250.0)]
        );
        assert_eq!(set.ranked(kind(2)), vec![(b, 750.0)]);
        assert_eq!(set.members[&b].file, FileKey(8));
        assert!(
            !set.members.contains_key(&old),
            "the choice replaces the set"
        );
        assert!(
            !set.scanned(),
            "chosen, it is scanned no more this question"
        );
        set.clear_withheld();
        assert!(set.scanned());
        assert_eq!(set.members.len(), 4);
    }

    /// **A reasoning window's choice joins the set and leads it, and a member
    /// keeps its standing**: of a chosen a and b, a window choosing b, c and
    /// d adds c at the top of the band and d half way down; b, already a
    /// member, keeps the 500 the question's choice gave it; the set stays
    /// chosen, and a window choosing only members changes nothing.
    #[test]
    fn a_reasoning_windows_choice_joins_the_set() {
        let (a, b, c, d) = (SectionKey(1), SectionKey(2), SectionKey(3), SectionKey(4));
        let mut set = FilesSet::default();
        set.choose(&[(a, FileKey(7), kind(1)), (b, FileKey(8), kind(1))]);
        let joined = set.widen(&[
            (b, FileKey(8), kind(1)),
            (c, FileKey(9), kind(1)),
            (d, FileKey(9), kind(2)),
        ]);
        assert_eq!(joined, vec![c, d]);
        assert_eq!(
            set.may_enter(),
            vec![(a, 1000.0), (c, 1000.0), (b, 500.0), (d, 500.0)]
        );
        assert_eq!(set.members[&d].kind, kind(2));
        assert!(set.chosen);
        assert!(set.widen(&[(a, FileKey(7), kind(1))]).is_empty());
        assert_eq!(set.members.len(), 4);
    }

    /// **A new question compacts the range**: the hole a section left
    /// closes.
    #[test]
    fn a_new_question_compacts_the_range() {
        let mut scope = RangeScope::new(100);
        for (k, t) in [(1, 30), (2, 20), (3, 10)] {
            scope.enter(Candidate::alone(SectionKey(k), t), false);
        }
        scope.leave(SectionKey(2));
        let mut set = FilesSet::default();
        set.set_scope(scope);
        assert_eq!(set.scope.as_ref().unwrap().used(), 60);
        set.clear_withheld();
        assert_eq!(set.scope.as_ref().unwrap().used(), 40);
        assert!(set.places(SectionKey(3)) && !set.places(SectionKey(2)));
    }

    /// **An evicted section leaves a hole and stays out until the next
    /// question**, which closes the hole.
    #[test]
    fn an_evicted_section_stays_out_until_the_next_question() {
        let mut scope = RangeScope::new(100);
        scope.enter(Candidate::alone(SectionKey(2), 20), false);
        scope.enter(Candidate::alone(SectionKey(1), 30), false);
        let mut set = FilesSet::default();
        set.set_scope(scope);
        assert_eq!(set.evict(&[SectionKey(1), SectionKey(9)]), 1);
        assert_eq!(set.scope.as_ref().unwrap().used(), 50, "the hole stays");
        assert!(set.evicted.contains(&SectionKey(1)));
        set.clear_withheld();
        assert!(set.evicted.is_empty());
        assert_eq!(set.scope.as_ref().unwrap().used(), 20);
    }

    /// **What may enter during a request is every kind's, strongest first,
    /// with neither an evicted section nor a withheld file's**; a pinned set
    /// admits nothing.
    #[test]
    fn what_may_enter_is_every_kinds_but_the_evicted_and_withheld() {
        let (a, b, c, d) = (SectionKey(1), SectionKey(2), SectionKey(3), SectionKey(4));
        let mut set = FilesSet::default();
        set.choose(&[
            (a, FileKey(7), kind(1)),
            (c, FileKey(9), kind(2)),
            (b, FileKey(8), kind(1)),
            (d, FileKey(9), kind(2)),
        ]);
        set.evicted.insert(b);
        set.withhold([FileKey(9)]);
        assert_eq!(set.may_enter(), vec![(a, 1000.0)]);
        set.clear_withheld();
        assert_eq!(
            set.may_enter(),
            vec![(a, 1000.0), (c, 750.0), (b, 500.0), (d, 250.0)]
        );
        set.pin = FilesPin::Empty;
        assert!(set.may_enter().is_empty());
    }

    /// **A step admits the candidates over the entry bar in front, but not one
    /// an eviction sent out this request, nor one of a withheld file.**
    #[test]
    fn a_step_admits_over_the_bar_but_not_the_evicted() {
        let mut scope = RangeScope::new(100);
        scope.enter(Candidate::alone(SectionKey(1), 30), false);
        let mut set = FilesSet::default();
        set.set_scope(scope);
        Arc::make_mut(&mut set.members).insert(SectionKey(4), standing(500.0, 9));
        set.evicted.insert(SectionKey(3));
        set.withhold([FileKey(9)]);
        let mut candidates = [2, 3, 4].map(|k| Candidate::alone(SectionKey(k), 20));
        candidates[2].file = FileKey(9);
        let entered = set.admit(|_| 900.0, &candidates, &HashMap::new(), &BARS);
        assert_eq!(entered, vec![SectionKey(2)]);
        assert!(set.places(SectionKey(2)) && !set.places(SectionKey(3)));
        assert!(!set.places(SectionKey(4)));
    }

    /// **A section that enters brings its group, but not a member an eviction
    /// sent out this request**: 2 brings 5 and 6 of its file; 6 was evicted.
    #[test]
    fn a_step_brings_the_group_but_not_its_evicted() {
        let mut set = FilesSet::default();
        set.set_scope(RangeScope::new(1_280));
        set.evicted.insert(SectionKey(6));
        let of = |k: u64, first: u32| Candidate {
            key: SectionKey(k),
            tokens: 10,
            file: FileKey(7),
            first,
            head: false,
        };
        let groups = HashMap::from([(SectionKey(2), vec![of(5, 1), of(6, 401)])]);
        let entered = set.admit(|_| 900.0, &[of(2, 201)], &groups, &BARS);
        assert_eq!(entered, vec![SectionKey(2), SectionKey(5)]);
        assert!(!set.places(SectionKey(6)));
    }

    /// **A boundary clears a sixteenth of the range of its weakest, which stay
    /// out until the next question, and never what the decode is reading**: a
    /// full 320-range of a (200, read at 600, locked), b (100, read at 10) and
    /// c (20, unread). An unengaged step unlocks a, which holds its place all
    /// the same. c leaves, the 20 positions of the range's sixteenth; d (20)
    /// takes them at a step, and c, over the bar, does not come back. The next
    /// boundary, with d read at 300, lets b go.
    #[test]
    fn a_boundary_clears_room_of_the_weakest() {
        let (a, b, c, d) = (SectionKey(1), SectionKey(2), SectionKey(3), SectionKey(4));
        let mut scope = RangeScope::new(320);
        for (k, tokens) in [(a, 200), (b, 100), (c, 20)] {
            scope.enter(Candidate::alone(k, tokens), false);
        }
        let mut set = FilesSet::default();
        set.set_scope(scope);
        set.observe_hits(&HashMap::from([(a, 600.0), (b, 10.0)]));
        set.relock(true);
        assert_eq!(set.locked.keys().copied().collect::<Vec<_>>(), vec![a]);
        set.relock(false);
        assert!(set.locked.is_empty() && set.keeps_place(a));

        assert_eq!(set.make_room(), 1);
        assert!(!set.places(c) && set.places(b));
        assert_eq!(set.make_room(), 0, "clear already");
        let none = HashMap::new();
        let both = [Candidate::alone(c, 20), Candidate::alone(d, 20)];
        assert_eq!(set.admit(|_| 900.0, &both, &none, &BARS), vec![d]);

        set.observe_hits(&HashMap::from([(d, 300.0)]));
        assert_eq!(set.make_room(), 1);
        assert!(set.places(a) && set.places(d) && !set.places(b));
        set.clear_withheld();
        assert!(set.evicted.is_empty() && !set.keeps_place(a));
    }

    /// **What the decode stopped reading leaves weakest first, and only until
    /// the room is clear**: a full 160-range of ten 16-position
    /// sections keeps 10 clear. b, c and d
    /// unread at 30, 10 and 20: c goes, its 16 positions are enough, and b and
    /// d stay. With room clear already nothing leaves.
    #[test]
    fn the_unread_leave_only_until_the_room_is_clear() {
        let keys: Vec<SectionKey> = (0..10).map(SectionKey).collect();
        let mut scope = RangeScope::new(160);
        for &k in &keys {
            scope.enter(Candidate::alone(k, 16), false);
        }
        let mut set = FilesSet::default();
        set.set_scope(scope);
        let [b, c, d] = [1, 2, 3].map(SectionKey);
        set.observe_hits(&HashMap::from([(b, 30.0), (c, 10.0), (d, 20.0)]));
        assert_eq!(set.evict_unread(&[b, c, d]), 1);
        assert!(!set.places(c) && set.places(b) && set.places(d));
        assert_eq!(set.evict_unread(&[b, d]), 0);
    }

    /// **Only a free set is scanned**: a pinned set — sections named, or
    /// nothing — takes no scan.
    #[test]
    fn only_a_free_set_is_scanned() {
        let pinned = |pin| FilesSet {
            pin,
            ..FilesSet::default()
        };
        assert!(FilesSet::default().scanned());
        assert!(!pinned(FilesPin::Only(vec![SectionKey(9)])).scanned());
        assert!(!pinned(FilesPin::Empty).scanned());
        let chosen = FilesSet {
            chosen: true,
            ..FilesSet::default()
        };
        assert!(!chosen.scanned(), "nor is a chosen one");
    }

    /// **The nucleus of what the index reads locks, and a new question starts
    /// the index afresh**: a chosen first at 1000, c second and b last; c
    /// unread ranks as 0.667. A step reads a at 30 and b at 600: b, 95% of the
    /// range's attention, locks. The next reads c at 900 and a at 0: c (59%)
    /// locks; b, down to 39% — under half the 95% it locked at — unlocks. Not
    /// engaged, nothing is locked, and c, locked when the range was last
    /// engaged, keeps its place. A new question forgets every rate and lock.
    #[test]
    fn the_nucleus_locks_and_a_new_question_starts_afresh() {
        let (a, b, c) = (SectionKey(1), SectionKey(2), SectionKey(3));
        let mut set = FilesSet::default();
        set.choose(&[
            (a, FileKey(7), kind(1)),
            (c, FileKey(9), kind(1)),
            (b, FileKey(8), kind(1)),
        ]);
        let mut scope = RangeScope::new(1_000);
        for k in [a, b, c] {
            scope.enter(Candidate::alone(k, 10), false);
        }
        set.set_scope(scope);
        let step = |set: &mut FilesSet, rates: &[(SectionKey, f32)], engaged: bool| {
            set.observe_hits(&rates.iter().copied().collect::<HashMap<_, _>>());
            set.relock(engaged);
        };
        assert_eq!(
            set.order_score(c),
            Some(CHOSEN_TOP * 2.0 / 3.0 / 1000.0),
            "unread: its choice, scaled"
        );
        step(&mut set, &[(a, 30.0), (b, 600.0)], true);
        assert_eq!(set.locked, BTreeMap::from([(b, 600.0 / 630.0)]));
        assert_eq!(set.edge_share(), 600.0 / 630.0);
        step(&mut set, &[(c, 900.0), (a, 0.0)], true);
        assert_eq!(set.locked.keys().copied().collect::<Vec<_>>(), vec![c]);
        step(&mut set, &[(a, 5000.0)], false);
        assert!(set.locked.is_empty(), "not engaged, nothing locks");
        assert!(set.keeps_place(c));
        set.clear_withheld();
        assert_eq!(
            set.order_score(a),
            Some(1.0),
            "a new question: the choice's"
        );
        assert_eq!(set.hits, Momentum::default());
        assert!(!set.keeps_place(c));
    }

    /// **A file locks on its sections' summed share, and every section of it
    /// with it**: file 7's a and b read at 300 each and file 8's c at 400.
    /// As sections, c (40%) would lead the nucleus; as files, file 7 holds 60%
    /// and alone reaches half, so a and b lock at 0.6 and c does not. The
    /// edge is the weakest locked file's share, 0.6.
    #[test]
    fn a_file_locks_on_its_summed_share() {
        let (a, b, c) = (SectionKey(1), SectionKey(2), SectionKey(3));
        let mut set = FilesSet::default();
        set.choose(&[
            (a, FileKey(7), kind(1)),
            (b, FileKey(7), kind(1)),
            (c, FileKey(8), kind(1)),
        ]);
        let mut scope = RangeScope::new(1_000);
        let at = |key, file, first| Candidate {
            key,
            tokens: 10,
            file: FileKey(file),
            first,
            head: false,
        };
        for cand in [at(c, 8, 1), at(a, 7, 1), at(b, 7, 201)] {
            scope.enter(cand, false);
        }
        set.set_scope(scope);
        set.observe_hits(&HashMap::from([(a, 300.0), (b, 300.0), (c, 400.0)]));
        assert_eq!(
            set.placed_file_momenta(),
            vec![(FileKey(7), 600.0), (FileKey(8), 400.0)]
        );
        set.relock(true);
        assert_eq!(set.locked, BTreeMap::from([(a, 0.6), (b, 0.6)]));
        assert_eq!(set.edge_share(), 0.6);
    }

    /// **A projection's picks enter beside the question, and the weakest that
    /// is neither picked nor read leaves for them**: a 40-range of a (read at
    /// 600, locked), b (read at 10), c (unread) and p, ten positions each, p
    /// picked again with q and r. c leaves for q and b for r, though p ranks
    /// under both; a and p keep their places.
    #[test]
    fn a_projections_picks_enter_beside_the_question() {
        let [a, b, c, p, q, r] = [1, 2, 3, 4, 5, 6].map(SectionKey);
        let mut scope = RangeScope::new(40);
        for k in [a, b, c, p] {
            scope.enter(Candidate::alone(k, 10), false);
        }
        let mut set = FilesSet::default();
        set.set_scope(scope.clone());
        set.opened = false;
        set.observe_hits(&HashMap::from([(a, 600.0), (b, 10.0)]));
        set.relock(true);
        set.fill_range(&mut scope, &[q, p, r].map(|k| Candidate::alone(k, 10)));
        scope.compact();
        let top_first: Vec<SectionKey> = scope.sections().map(|e| e.key).collect();
        assert_eq!(top_first, vec![q, r, p, a]);
    }

    /// **Once the range is open only what a tool asked for enters at a
    /// boundary**: p, picked, stays out of a range with room for it; asked for,
    /// it enters; q enters with the next question's choice.
    #[test]
    fn an_open_range_takes_only_what_a_tool_asked_for() {
        let [a, p, q] = [1, 2, 3].map(SectionKey);
        let mut scope = RangeScope::new(200);
        scope.enter(Candidate::alone(a, 100), false);
        let mut set = FilesSet::default();
        set.set_scope(scope.clone());
        let picks = [Candidate::alone(p, 40), Candidate::alone(q, 15)];
        set.fill_range(&mut scope, &picks);
        assert!(!scope.holds(p) && !scope.holds(q));
        set.promote(&[(p, FileKey(2), kind(1))]);
        set.fill_range(&mut scope, &picks);
        assert!(scope.holds(p) && !scope.holds(q) && scope.holds(a));
        set.choose(&[(q, FileKey(3), kind(1))]);
        set.fill_range(&mut scope, &picks);
        assert!(scope.holds(q));
    }

    /// **The best of a reasoning window's choice enters an open range, up to its
    /// share, once**: a 1,280-range takes 20 positions of it. A window
    /// chooses p, q and r, 10 each: p and q enter beside the question, r waits
    /// to be read, and the next projection brings no more until a window does.
    #[test]
    fn the_best_of_a_windows_choice_enters_an_open_range() {
        let [a, p, q, r] = [1, 2, 3, 4].map(SectionKey);
        let mut scope = RangeScope::new(1_280);
        scope.enter(Candidate::alone(a, 100), false);
        let mut set = FilesSet::default();
        set.set_scope(scope.clone());
        set.widen(&[p, q, r].map(|k| (k, FileKey(k.0), kind(1))));
        let picks = [p, q, r].map(|k| Candidate::alone(k, 10));
        set.fill_range(&mut scope, &picks);
        let front: Vec<SectionKey> = scope.sections().map(|e| e.key).collect();
        assert_eq!(front, vec![p, q, a]);
        set.set_scope(scope.clone());
        set.fill_range(&mut scope, &picks);
        assert!(!scope.holds(r));
        set.widen(&[(SectionKey(5), FileKey(5), kind(1))]);
        set.fill_range(&mut scope, &[Candidate::alone(SectionKey(5), 10)]);
        assert!(scope.holds(SectionKey(5)));
    }

    /// **A file the turn read waits until the next question — every section
    /// of it — and a placed section keeps its place.**
    #[test]
    fn a_withheld_files_sections_wait_and_a_placed_one_stays() {
        let (a, b, c) = (SectionKey(1), SectionKey(2), SectionKey(3));
        let mut set = FilesSet::default();
        set.choose(&[
            (a, FileKey(7), kind(1)),
            (b, FileKey(7), kind(1)),
            (c, FileKey(8), kind(1)),
            (SectionKey(4), FileKey(8), kind(2)),
        ]);
        let mut scope = RangeScope::new(1_000);
        scope.enter(Candidate::alone(a, 10), false);
        set.set_scope(scope);
        set.withhold([FileKey(7)]);
        assert_eq!(set.ranked(kind(1)), vec![(a, 1000.0), (c, 500.0)]);
        set.clear_withheld();
        assert_eq!(
            set.ranked(kind(1)),
            vec![(a, 1000.0), (b, 750.0), (c, 500.0)]
        );
    }

    /// **A step's edit of a set another version holds shares its members;
    /// a choice replaces them and leaves the other version as it was.**
    #[test]
    fn a_step_shares_the_members_and_a_choice_replaces_them() {
        let (a, b) = (SectionKey(1), SectionKey(2));
        let mut held = FilesSet::default();
        held.choose(&[(a, FileKey(7), kind(1))]);
        let mut scope = RangeScope::new(1_000);
        scope.enter(Candidate::alone(a, 10), false);
        held.set_scope(scope);

        let mut step = held.clone();
        step.observe_hits(&HashMap::from([(a, 400.0)]));
        step.relock(true);
        assert!(Arc::ptr_eq(&step.members, &held.members));

        let mut chosen = held.clone();
        chosen.choose(&[(b, FileKey(8), kind(1))]);
        assert!(!Arc::ptr_eq(&chosen.members, &held.members));
        assert_eq!(held.members.len(), 1);
        assert_eq!(held.members[&a], standing(1000.0, 7));
        assert_eq!(chosen.members.len(), 1);
        assert_eq!(chosen.members[&b], standing(1000.0, 8));
    }

    /// `cargo test --release -p candle-conversation --lib files_set_clone_bench
    /// -- --ignored --nocapture`: what one copy of a set of 9,000 scored
    /// sections, 300 of them placed, costs — the copy a decode step's edit of
    /// the set makes of the version the substrate's readers hold.
    #[test]
    #[ignore = "a timing, not a check"]
    fn files_set_clone_bench() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut set = FilesSet::default();
        let sections: Vec<(SectionKey, FileKey, GroupId)> = (0..9_000u64)
            .map(|i| (SectionKey(i), FileKey(i / 3), kind(1)))
            .collect();
        set.choose(&sections);
        let mut scope = RangeScope::new(1_000_000);
        for i in 0..300 {
            scope.enter(Candidate::alone(SectionKey(i), 100), false);
        }
        set.set_scope(scope);
        let t = Instant::now();
        let mut held = 0;
        for _ in 0..100 {
            held += black_box(set.clone()).members.len();
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / 100.0;
        assert_eq!(held, 900_000);
        println!("FilesSet of 9000 sections: {us:.1} µs a copy");
    }
}
