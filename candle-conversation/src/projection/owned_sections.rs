//! Sections a single conversation owns, added after it opened.
//!
//! A schema's sections are sealed when a conversation is created and belong to
//! every conversation built from that schema. An **owned** section is different:
//! it is submitted at runtime, joins one collection for one conversation only,
//! and goes away with that conversation (or when it is removed by reference).
//!
//! This module holds the two pieces of bookkeeping that make that safe:
//!
//! - **Ids.** The substrate's section map is keyed by [`SectionId`] across every
//!   conversation, and a [`super::Builder`] numbers its own additions from its
//!   own highest id, so two conversations adding sections to their own builders
//!   would collide. Owned sections draw from one counter in a partition of the id
//!   space of their own, below the transient plain-prompt frames. An id is never
//!   handed out twice by one substrate, so a released section's id can never
//!   alias a later one's still-resident K/V or side-table entry.
//! - **Ownership.** For each owning timeline, the sections it owns. A timeline
//!   tombstone releases everything it owns, so the cascade needs no handle to the
//!   conversation that submitted them.
//!
//! An owner's sections are persistent maps — in submission order, and by name —
//! so a substrate version's copy shares them, a registration copies only the
//! path it changes, and a name is found without walking the owner's sections:
//! the knowledge base's owner holds every member of every file.

use super::plain_prompt::TRANSIENT_FLOOR;
use super::{Reserved, SectionId, TimelineId};
use crate::substrate::pcoll::{PMap, POrdMap};

/// Ids in the owned partition.
const SLOTS: u32 = 1 << 24;

/// The lowest id an owned section can take.
const FLOOR: u32 = TRANSIENT_FLOOR - SLOTS;

const _: () = {
    assert!(
        TRANSIENT_FLOOR < u32::MAX - Reserved::COUNT,
        "the owned partition reaches the reserved band"
    );
    assert!(
        FLOOR > 1 << 31,
        "the owned partition reaches into schema-allocated ids"
    );
};

/// One section a timeline owns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnedSection {
    /// The id the section is registered under in the substrate.
    pub section: SectionId,
    /// The caller's name for it, unique among the owner's sections.
    pub name: String,
}

/// One owner's sections.
#[derive(Debug, Default, Clone)]
struct Owned {
    /// Every section, by its place in submission order.
    order: POrdMap<u64, OwnedSection>,
    /// The place of each name in `order`.
    by_name: PMap<String, u64>,
    /// The place the next registration takes.
    next: u64,
}

/// The owned-section id counter and the per-timeline ownership registry.
/// Persistent: a clone is O(1), as the substrate's versioned root needs.
#[derive(Debug, Default, Clone)]
pub struct OwnedSections {
    /// Ids handed out so far.
    issued: u32,
    by_owner: PMap<TimelineId, Owned>,
}

impl OwnedSections {
    /// The next unused id in the owned partition, or `None` when the partition
    /// is exhausted.
    pub fn allocate(&mut self) -> Option<SectionId> {
        if self.issued >= SLOTS {
            return None;
        }
        let id = SectionId::new(FLOOR + self.issued);
        self.issued += 1;
        Some(id)
    }

    /// Record that `owner` owns `section` under `name`. A second section under
    /// the same name replaces the first's entry, and takes the last place; the
    /// caller releases the first.
    pub fn register(&mut self, owner: TimelineId, name: &str, section: SectionId) {
        let owned = self.by_owner.entry(owner).or_default();
        if let Some(at) = owned.by_name.remove(name) {
            owned.order.remove(&at);
        }
        let at = owned.next;
        owned.next += 1;
        owned.order.insert(
            at,
            OwnedSection {
                section,
                name: name.to_string(),
            },
        );
        owned.by_name.insert(name.to_string(), at);
    }

    /// What `owner` owns, in submission order.
    pub fn of(&self, owner: TimelineId) -> Vec<OwnedSection> {
        self.by_owner
            .get(&owner)
            .map_or_else(Vec::new, |o| o.order.values().cloned().collect())
    }

    /// The section `owner` owns under `name`.
    pub fn named(&self, owner: TimelineId, name: &str) -> Option<SectionId> {
        let owned = self.by_owner.get(&owner)?;
        let at = owned.by_name.get(name)?;
        owned.order.get(at).map(|o| o.section)
    }

    /// Whether `owner` owns `section`.
    pub fn owns(&self, owner: TimelineId, section: SectionId) -> bool {
        self.by_owner
            .get(&owner)
            .is_some_and(|o| o.order.values().any(|e| e.section == section))
    }

    /// Forget `owner`'s claim on `section`, under every name it holds it by.
    /// Returns whether it held one.
    pub fn release(&mut self, owner: TimelineId, section: SectionId) -> bool {
        let Some(owned) = self.by_owner.get(&owner) else {
            return false;
        };
        let held: Vec<(u64, String)> = owned
            .order
            .iter()
            .filter(|(_, o)| o.section == section)
            .map(|(&at, o)| (at, o.name.clone()))
            .collect();
        if held.is_empty() {
            return false;
        }
        let Some(owned) = self.by_owner.get_mut(&owner) else {
            return false;
        };
        for (at, name) in &held {
            owned.order.remove(at);
            owned.by_name.remove(name);
        }
        if owned.order.is_empty() {
            self.by_owner.remove(&owner);
        }
        true
    }

    /// Forget every owner's claims. The counter keeps its place, so ids issued
    /// before the clear are not issued again.
    pub fn clear_ownership(&mut self) {
        self.by_owner = Default::default();
    }

    /// Forget everything `owner` owns, returning it in submission order.
    pub fn release_all(&mut self, owner: TimelineId) -> Vec<OwnedSection> {
        self.by_owner
            .remove(&owner)
            .map(|o| o.order.values().cloned().collect())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline(n: u64) -> TimelineId {
        TimelineId::from_raw(n).unwrap()
    }

    #[test]
    fn ids_are_distinct_and_inside_the_partition() {
        let mut owned = OwnedSections::default();
        let a = owned.allocate().unwrap();
        let b = owned.allocate().unwrap();
        assert_ne!(a, b);
        assert_eq!(a.raw(), FLOOR);
        assert_eq!(b.raw(), FLOOR + 1);
        assert!(b.raw() < TRANSIENT_FLOOR);
    }

    #[test]
    fn the_partition_is_finite() {
        let mut owned = OwnedSections {
            issued: SLOTS - 1,
            ..Default::default()
        };
        assert_eq!(owned.allocate().unwrap().raw(), TRANSIENT_FLOOR - 1);
        assert!(owned.allocate().is_none());
    }

    #[test]
    fn ownership_is_per_timeline() {
        let mut owned = OwnedSections::default();
        let (a, b) = (timeline(1), timeline(2));
        let s = owned.allocate().unwrap();
        owned.register(a, "mail", s);
        assert!(owned.owns(a, s));
        assert!(!owned.owns(b, s));
        assert_eq!(owned.named(a, "mail"), Some(s));
        assert_eq!(owned.named(b, "mail"), None);
    }

    #[test]
    fn a_name_is_held_by_one_section() {
        let mut owned = OwnedSections::default();
        let a = timeline(1);
        let (first, second) = (owned.allocate().unwrap(), owned.allocate().unwrap());
        owned.register(a, "mail", first);
        owned.register(a, "mail", second);
        assert_eq!(owned.named(a, "mail"), Some(second));
        assert_eq!(owned.of(a).len(), 1);
    }

    #[test]
    fn release_drops_one_claim_and_reports_it() {
        let mut owned = OwnedSections::default();
        let a = timeline(1);
        let (x, y) = (owned.allocate().unwrap(), owned.allocate().unwrap());
        owned.register(a, "x", x);
        owned.register(a, "y", y);
        assert!(owned.release(a, x));
        assert!(!owned.release(a, x), "a second release finds nothing");
        assert_eq!(
            owned.of(a),
            vec![OwnedSection {
                section: y,
                name: "y".into()
            }]
        );
        assert!(owned.release(a, y));
        assert!(owned.of(a).is_empty());
    }

    #[test]
    fn release_all_returns_everything_in_order() {
        let mut owned = OwnedSections::default();
        let (a, b) = (timeline(1), timeline(2));
        let (x, y, z) = (
            owned.allocate().unwrap(),
            owned.allocate().unwrap(),
            owned.allocate().unwrap(),
        );
        owned.register(a, "x", x);
        owned.register(a, "y", y);
        owned.register(b, "z", z);
        let released: Vec<_> = owned
            .release_all(a)
            .into_iter()
            .map(|o| o.section)
            .collect();
        assert_eq!(released, vec![x, y]);
        assert!(owned.of(a).is_empty());
        assert!(owned.owns(b, z), "another owner is untouched");
        assert!(owned.release_all(a).is_empty());
    }

    /// The registry as one `Vec` per owner: what an owner's sections were held
    /// as, and the reference every read here is checked against.
    #[derive(Default, Clone)]
    struct Model(Vec<(TimelineId, Vec<OwnedSection>)>);

    impl Model {
        fn owner(&mut self, owner: TimelineId) -> &mut Vec<OwnedSection> {
            if let Some(i) = self.0.iter().position(|(o, _)| *o == owner) {
                return &mut self.0[i].1;
            }
            self.0.push((owner, Vec::new()));
            &mut self.0.last_mut().expect("just pushed").1
        }
        fn of(&self, owner: TimelineId) -> Vec<OwnedSection> {
            self.0
                .iter()
                .find(|(o, _)| *o == owner)
                .map_or_else(Vec::new, |(_, v)| v.clone())
        }
        fn register(&mut self, owner: TimelineId, name: &str, section: SectionId) {
            let owned = self.owner(owner);
            owned.retain(|o| o.name != name);
            owned.push(OwnedSection {
                section,
                name: name.to_string(),
            });
        }
        fn release(&mut self, owner: TimelineId, section: SectionId) -> bool {
            let Some(i) = self.0.iter().position(|(o, _)| *o == owner) else {
                return false;
            };
            let owned = &mut self.0[i].1;
            let before = owned.len();
            owned.retain(|o| o.section != section);
            let released = owned.len() != before;
            if owned.is_empty() {
                self.0.remove(i);
            }
            released
        }
        fn release_all(&mut self, owner: TimelineId) -> Vec<OwnedSection> {
            match self.0.iter().position(|(o, _)| *o == owner) {
                Some(i) => self.0.remove(i).1,
                None => Vec::new(),
            }
        }
    }

    /// **Every read answers as the one-`Vec`-per-owner registry did**, after
    /// every step of a long mixed run: registrations new and repeated (a name
    /// moved to the end under another section), one section under two names,
    /// releases that find something and ones that find nothing, an owner
    /// released whole, and an older version left untouched by every edit.
    #[test]
    fn every_read_answers_as_the_vec_registry_did() {
        let mut owned = OwnedSections::default();
        let mut model = Model::default();
        let owners = [timeline(1), timeline(2), timeline(3)];
        let ids: Vec<SectionId> = (0..12).map(|_| owned.allocate().unwrap()).collect();
        let names = ["a", "b", "c", "d", "e", "a#2"];
        // A fixed walk of operations, from a small LCG so the run is the same
        // every time.
        let mut state = 0x2545_f491_u64;
        let mut next = |n: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % n
        };
        let mut versions: Vec<(OwnedSections, Model)> = Vec::new();
        for step in 0..2_000 {
            let owner = owners[next(3) as usize];
            let section = ids[next(12) as usize];
            match next(10) {
                0..=5 => {
                    let name = names[next(6) as usize];
                    owned.register(owner, name, section);
                    model.register(owner, name, section);
                }
                6..=8 => {
                    assert_eq!(
                        owned.release(owner, section),
                        model.release(owner, section),
                        "step {step}"
                    );
                }
                _ => {
                    assert_eq!(owned.release_all(owner), model.release_all(owner));
                }
            }
            for &o in &owners {
                assert_eq!(owned.of(o), model.of(o), "step {step}");
                for name in names {
                    let want = model
                        .of(o)
                        .iter()
                        .find(|e| e.name == name)
                        .map(|e| e.section);
                    assert_eq!(owned.named(o, name), want, "step {step} {name}");
                }
                for &s in &ids {
                    assert_eq!(
                        owned.owns(o, s),
                        model.of(o).iter().any(|e| e.section == s),
                        "step {step}"
                    );
                }
            }
            if step % 97 == 0 {
                versions.push((owned.clone(), model.clone()));
            }
        }
        for (old, at) in versions {
            for &o in &owners {
                assert_eq!(old.of(o), at.of(o));
            }
        }
    }

    /// `cargo test --release -p candle-conversation --lib owned_sections_bench --
    /// -- --ignored --nocapture`: the knowledge base's owner registering 20,000
    /// members — a boot's restore — each in a new substrate version, as the
    /// substrate's edits are, then 9,000 of them found by name, as a residency
    /// refresh finds its sections; against the one-`Vec` registry.
    #[test]
    #[ignore = "a timing, not a check"]
    fn owned_sections_bench() {
        use std::time::Instant;
        let owner = timeline(7);
        let names: Vec<String> = (0..20_000)
            .map(|i| format!("candle/crate{}/src/file{i}.rs@3f2a9c0d1e2f#1-200", i % 40))
            .collect();
        let mut ids = OwnedSections::default();
        let sections: Vec<SectionId> = names.iter().map(|_| ids.allocate().unwrap()).collect();

        let t = Instant::now();
        let mut model = std::sync::Arc::new(Model::default());
        let mut held = Vec::new();
        for (name, &s) in names.iter().zip(&sections) {
            held.push(std::sync::Arc::clone(&model));
            std::sync::Arc::make_mut(&mut model).register(owner, name, s);
            if held.len() > 4 {
                held.remove(0);
            }
        }
        let vec_register = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let mut found = 0usize;
        let members = &model.0[0].1;
        for name in names.iter().step_by(2).take(9_000) {
            found += members.iter().any(|e| &e.name == name) as usize;
        }
        let vec_named = t.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(found, 9_000);

        let t = Instant::now();
        let mut owned = OwnedSections::default();
        let mut versions = Vec::new();
        for (name, &s) in names.iter().zip(&sections) {
            versions.push(owned.clone());
            owned.register(owner, name, s);
            if versions.len() > 4 {
                versions.remove(0);
            }
        }
        let register = t.elapsed().as_secs_f64() * 1000.0;
        let t = Instant::now();
        let mut found = 0usize;
        for name in names.iter().step_by(2).take(9_000) {
            found += owned.named(owner, name).is_some() as usize;
        }
        let named = t.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(found, 9_000);
        println!(
            "20000 registered: vec {vec_register:.1} ms, persistent {register:.1} ms; \
             9000 found by name: vec {vec_named:.1} ms, persistent {named:.2} ms"
        );
    }
}
