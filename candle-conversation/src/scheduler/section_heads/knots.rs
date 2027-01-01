//! The knots of a view slot's spots (`docs/perception_view.md` §3).
//!
//! A spot that says where it belongs opens with one line, its knot. The spots of a slot
//! are sealed each behind the slot's blanks, and read together their knots are live: one
//! run reads them in order behind the prompt before the slot, and no body. When one spot
//! of a slot is filled anew, the knots of all of them are read again in one such run.
//!
//! The run is a job of the ride (`ride`) like any other: a submitted turn waits for it.
//! It is opened for one reading and let go of after it, since nothing enters a slot at
//! its end as a section enters the knowledge base's range.

use super::super::*;
use super::build::{HeadRoot, Placed};
use super::chain::{Chain, HeadKey};
use super::ride::HeadJob;
use crate::projection::SubstrateRef;

/// One spot's knot.
struct Knot {
    substrate: SubstrateRef,
    section: SectionId,
    /// What its slot's knots are read behind.
    root: Arc<HeadRoot>,
    /// The tokens it takes at the front of the spot.
    tokens: usize,
}

/// The knots of the spots that are held.
#[derive(Default)]
pub(in super::super) struct ViewKnots {
    knots: Vec<Knot>,
}

impl ViewKnots {
    /// Spot `section` of `conversation`'s substrate opens with a knot of `tokens`.
    pub(in super::super) fn set(
        &mut self,
        conversation: &Conversation,
        section: SectionId,
        root: Arc<HeadRoot>,
        tokens: usize,
    ) {
        self.forget(conversation, section);
        self.knots.push(Knot {
            substrate: conversation.substrate_ref(),
            section,
            root,
            tokens,
        });
    }

    /// Spot `section` is retired.
    pub(in super::super) fn forget(&mut self, conversation: &Conversation, section: SectionId) {
        self.knots.retain(|k| {
            !k.substrate.is_gone() && !(k.section == section && k.substrate.is(conversation))
        });
    }

    fn of(&self, conversation: &Conversation, section: SectionId) -> Option<&Knot> {
        self.knots
            .iter()
            .find(|k| k.section == section && k.substrate.is(conversation))
    }
}

/// The spots of one slot that are placed with a knot, in order.
pub(super) struct Knotted {
    pub(super) root: Arc<HeadRoot>,
    /// Each with no head held: a slot's knots are always read whole.
    pub(super) spots: Vec<Placed>,
    /// The head each is read under.
    pub(super) keys: Vec<HeadKey>,
}

impl Scheduler {
    /// The spots `segments` places that have a knot, by slot.
    pub(super) fn knotted(
        &self,
        conversation: &Conversation,
        segments: &[ProjectionSegment],
    ) -> Vec<Knotted> {
        let read = conversation.read();
        let mut slots: Vec<Knotted> = Vec::new();
        for segment in segments {
            let ProjectionSegment::Sealed(SealedKind::Section(s)) = segment else {
                continue;
            };
            let Some(knot) = self.view_knots.of(conversation, s.id) else {
                continue;
            };
            let Some(stream) = read.section_stream(s.id) else {
                continue;
            };
            let spot = Placed {
                id: s.id,
                stream,
                head: knot.tokens,
                mandatory: false,
                held: None,
            };
            match slots.iter_mut().find(|k| k.root.key == knot.root.key) {
                Some(slot) => slot.spots.push(spot),
                None => slots.push(Knotted {
                    root: Arc::clone(&knot.root),
                    spots: vec![spot],
                    keys: Vec::new(),
                }),
            }
        }
        for slot in &mut slots {
            let mut chain = Chain::new(slot.root.key);
            slot.keys = slot
                .spots
                .iter()
                .map(|p| chain.read(p.stream, None))
                .collect();
        }
        slots
    }

    /// Whether every knot of `slot` is held.
    pub(super) fn knots_held(&self, slot: &Knotted) -> bool {
        slot.keys.iter().all(|&k| self.section_heads.holds(k))
    }

    /// Have the knots of `slots`, the view slots whose knots are not all held, read for
    /// `slot`: each on its job, or a new one. A job for knots `slot` no longer places is
    /// dropped.
    pub(super) fn want_knots(
        &mut self,
        slot: SequenceId,
        conversation: &Conversation,
        slots: &[Knotted],
    ) {
        let stale = self
            .head_runs
            .ride
            .take_knot_jobs(|j| j.is_of(slot) && !slots.iter().any(|k| j.reads(k)));
        self.drop_jobs(stale);
        for knots in slots {
            if self.head_runs.ride.reads_knots(slot, knots) {
                continue;
            }
            match self.new_run(conversation, &knots.root) {
                Ok(run) => {
                    let job = HeadJob::of_knots(slot, conversation, run, knots);
                    self.head_runs.ride.open(job);
                }
                Err(e) => self.report_unmade(slot, knots.spots.len(), e),
            }
        }
    }

    /// Spot `section` is retired: its knot goes, and no job reads it any more.
    pub(in super::super) fn forget_knot(
        &mut self,
        conversation: &Conversation,
        section: SectionId,
    ) {
        self.view_knots.forget(conversation, section);
        let gone = self
            .head_runs
            .ride
            .take_knot_jobs(|j| j.names(conversation, section));
        // A turn that waited for one is admitted without.
        self.settled_since_admit |= !gone.is_empty();
        self.drop_jobs(gone);
    }

    /// Let go of `jobs`, whatever of them is aboard with them.
    pub(super) fn drop_jobs(&mut self, jobs: Vec<HeadJob>) {
        for job in jobs {
            let run = job.into_run();
            self.session.prefill_landed(run.seq.0);
            self.release_runs(Some(run));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests_fixtures::tests::make_test_scheduler;
    use super::super::runs::Run;
    use super::super::store::PlacedHeads;
    use super::super::HeadRead;
    use super::*;
    use crate::projection::ResolvedSection;

    const SLOT: SequenceId = SequenceId(41);

    fn root(key: u64) -> Arc<HeadRoot> {
        Arc::new(HeadRoot {
            prefix: Vec::new(),
            state: None,
            read: HeadRead::Header,
            key,
        })
    }

    fn placed(id: u32) -> ProjectionSegment {
        ProjectionSegment::Sealed(SealedKind::Section(ResolvedSection::new(SectionId::new(
            id,
        ))))
    }

    /// Spots `ids` sealed in a substrate, each in a stream of its own number.
    fn sealed(ids: &[u32]) -> Conversation {
        let conversation = Conversation::new();
        for &id in ids {
            conversation.update(|s| {
                s.restore_section(
                    SectionId::new(id),
                    StreamId(u64::from(id)),
                    3,
                    Vec::new(),
                    Vec::new(),
                    Arc::new(vec![1, 2, 3]),
                )
            });
        }
        conversation
    }

    fn named(slots: &[Knotted]) -> Vec<(u64, Vec<u32>)> {
        slots
            .iter()
            .map(|k| (k.root.key, k.spots.iter().map(|p| p.id.raw()).collect()))
            .collect()
    }

    /// Hold the head of every knot of `slots`, as a run that read them would leave it.
    fn hold(s: &mut Scheduler, slots: &[Knotted]) {
        for &key in slots.iter().flat_map(|k| &k.keys) {
            s.section_heads.insert(key, Vec::new(), Vec::new(), false);
        }
    }

    /// **A slot's knots are its own, in the order they are placed**: two slots are two
    /// runs, and a section with no knot — a blank, a spot that says only what is — is in
    /// neither.
    #[test]
    fn each_slots_knots_are_read_in_order() {
        let (mut s, _tx) = make_test_scheduler();
        let conversation = sealed(&[1, 2, 3, 4]);
        for (id, key) in [(1, 7), (3, 7), (4, 9)] {
            s.view_knots
                .set(&conversation, SectionId::new(id), root(key), 2);
        }
        let segments = [4, 3, 2, 1].map(placed);
        let slots = s.knotted(&conversation, &segments);
        assert_eq!(named(&slots), [(9, vec![4]), (7, vec![3, 1])]);
        // Another substrate's section of that id is another section.
        assert!(s.knotted(&sealed(&[1]), &segments).is_empty());
    }

    /// **One spot filled anew has every knot behind it read again**, and the ones ahead
    /// of it are what they were.
    #[test]
    fn a_changed_spot_changes_the_knots_behind_it() {
        let (mut s, _tx) = make_test_scheduler();
        let conversation = sealed(&[1, 2, 3, 4]);
        for id in 1..=4 {
            s.view_knots
                .set(&conversation, SectionId::new(id), root(7), 2);
        }
        let was = s.knotted(&conversation, &[1, 2, 3].map(placed));
        hold(&mut s, &was);
        assert!(s.knots_held(&was[0]));
        let now = s.knotted(&conversation, &[1, 4, 3].map(placed));
        assert!(!s.knots_held(&now[0]));
        assert_eq!(now[0].keys[0], was[0].keys[0]);
        assert_ne!(now[0].keys[1], was[0].keys[1]);
        assert_ne!(
            now[0].keys[2], was[0].keys[2],
            "the same spot, read behind another"
        );
    }

    /// **A layout names the knots it places and no other**: with all of them held it has
    /// nothing to wait for, and a spot that left leaves no head behind, for its id is
    /// another spot's next.
    #[test]
    fn a_layout_names_the_knots_it_places() {
        let (mut s, _tx) = make_test_scheduler();
        let conversation = sealed(&[1, 2]);
        for id in [1, 2] {
            s.view_knots
                .set(&conversation, SectionId::new(id), root(7), 2);
        }
        let both = s.knotted(&conversation, &[1, 2].map(placed));
        hold(&mut s, &both);
        assert!(!s.place_heads(SLOT, &conversation, &[1, 2].map(placed), true));
        let want: PlacedHeads = [
            (SectionId::new(1), both[0].keys[0]),
            (SectionId::new(2), both[0].keys[1]),
        ]
        .into_iter()
        .collect();
        assert_eq!(s.heads_of(SLOT), want);
        assert!(!s.heads_wait(), "nothing is read");

        assert!(!s.place_heads(SLOT, &conversation, &[placed(1)], true));
        assert_eq!(s.heads_of(SLOT).len(), 1);
        s.forget_knot(&conversation, SectionId::new(1));
        assert!(!s.place_heads(SLOT, &conversation, &[placed(1)], true));
        assert!(s.heads_of(SLOT).is_empty());
    }

    /// **Knots that are not held are read on one job, which the turn waits for**; placed
    /// again the job stands, one whose spots have changed is dropped, and a retired
    /// spot's goes with it. The jobs are opened by hand: laying a run's prompt takes the
    /// card.
    #[test]
    fn a_slots_knots_are_read_on_one_job() {
        let (mut s, _tx) = make_test_scheduler();
        let conversation = sealed(&[1, 2, 3]);
        for id in 1..=3 {
            s.view_knots
                .set(&conversation, SectionId::new(id), root(7), 2);
        }
        let reads = |s: &Scheduler, ids: &[u32]| {
            let knots = s.knotted(
                &conversation,
                &ids.iter().map(|&i| placed(i)).collect::<Vec<_>>(),
            );
            s.head_runs.ride.reads_knots(SLOT, &knots[0])
        };
        let open = |s: &mut Scheduler| {
            let run = Run {
                seq: SequenceId(s.session.create_sequence().expect("a sequence")),
                chain: Chain::new(7),
                prompt: (0, 0),
                laid: Vec::new(),
            };
            let knots = s.knotted(&conversation, &[1, 2].map(placed));
            let job = HeadJob::of_knots(SLOT, &conversation, run, &knots[0]);
            s.head_runs.ride.open(job);
        };
        open(&mut s);
        assert!(s.head_runs.ride.waits_on(SLOT));
        assert!(s.place_heads(SLOT, &conversation, &[1, 2].map(placed), true));
        assert!(reads(&s, &[1, 2]));
        assert_eq!(s.head_runs.ride.len(), 1);
        assert!(s.place_heads(SLOT, &conversation, &[1, 3].map(placed), true));
        assert!(!reads(&s, &[1, 2]));

        open(&mut s);
        s.forget_knot(&conversation, SectionId::new(2));
        assert!(!s.head_runs.ride.waits_on(SLOT));
    }
}
