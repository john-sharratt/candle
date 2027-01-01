//! The live rows of sections, made in the waves everything else rides.
//!
//! A slot whose range places sections with no live rows yet has a [`HeadJob`]: the
//! sections still to be read on its run. Every wave ([`Scheduler::wave_step`]) takes the
//! next sections of the jobs that wait as full-sweep members, behind its verify blocks and
//! static runs: the model runs them as a prefill like any other, beside whatever decodes
//! and prefills it carries, and nothing samples from them.
//!
//! - [`Scheduler::place_heads`] names the heads a layout has, and asks for the others;
//! - [`Scheduler::board_heads`] lays the next sections of the jobs on their runs as a step
//!   begins, its wave carries them ([`Scheduler::heads_aboard`]) and says how it went
//!   ([`Scheduler::heads_rode`], [`Scheduler::heads_refused`]);
//! - [`Scheduler::land_heads`] keeps what the last wave wrote, before the next is formed.
//!
//! **A question waits for its heads, a reply does not.** A submitted turn is admitted
//! once its job is done ([`Scheduler::submit_waits`]): what it reads first is the range.
//! What enters while a turn decodes is placed as it was sealed, and laid out again under
//! its live rows when they land.
//!
//! **A pass refused is one pass.** It comes off its run again, the sections read before it
//! stay read, and the job goes on in a narrower one.

use std::time::Instant;

use super::super::creep_slice::beside_decodes;
use super::super::decode::is_step_refusal;
use super::super::prefill::is_background;
use super::super::*;
use super::build::{Placed, Unmade};
use super::chain::HeadKey;
use super::knots::Knotted;
use super::prefill::{Boarded, Lane};
use super::runs::Run;
use super::settle::GROUP;
use super::store::{PlacedHeads, UNPLACED_BYTES};
use super::times::{ReadPart, ReadTimes};
use super::IDLE_RUNS;

/// The questions whose heads are read at once: each holds a run, and a recurrent store
/// with it.
const QUESTIONS: usize = 8;

/// A job whose pass was refused this many times in a row ends with what it has.
const REFUSALS: u32 = 6;

/// The narrowest pass a refused one is halved to.
const LEAST_TOKENS: usize = 256;

/// The live tokens a section is taken to have when a pass's sections are brought onto the
/// card: a header's two chunks, so that a pass is cut short by what it brought seldom.
const SECTION_TOKENS: usize = 64;

/// The most sections brought for one pass.
const BRING_AHEAD: usize = 96;

/// The sections brought onto the card for a pass of `tokens`: it reads no further.
fn brought(tokens: usize) -> usize {
    tokens.div_ceil(SECTION_TOKENS).clamp(1, BRING_AHEAD)
}

/// The sections one slot's range still wants read, and the pass of them aboard a wave.
pub(super) struct HeadJob {
    slot: SequenceId,
    lane: Lane,
    /// Laid on its run for the wave being formed or just run.
    laid: Option<Boarded>,
    asked: Instant,
    /// Passes refused since one ran.
    refused: u32,
    /// It settles a range already read (`settle`), on a run of its own: how many of its
    /// sections the slot has the new heads of.
    settles: Option<usize>,
    /// It reads the knots of a view slot's spots (`knots`), on a run of its own that is
    /// let go of after: the heads that makes.
    knots: Option<Vec<HeadKey>>,
}

impl HeadJob {
    pub(super) fn new(slot: SequenceId, lane: Lane) -> Self {
        Self {
            slot,
            lane,
            laid: None,
            asked: Instant::now(),
            refused: 0,
            settles: None,
            knots: None,
        }
    }

    /// The job that reads `knots` for `slot` on `run`.
    pub(super) fn of_knots(
        slot: SequenceId,
        conversation: &Conversation,
        run: Run,
        knots: &Knotted,
    ) -> Self {
        let lane = Lane {
            run,
            conversation: conversation.clone(),
            read_as: knots.root.read,
            sections: knots.spots.clone(),
            heads: PlacedHeads::default(),
            read: 0,
            trunk: None,
            times: ReadTimes::default(),
        };
        Self {
            knots: Some(knots.keys.clone()),
            ..Self::new(slot, lane)
        }
    }

    /// Whether it is `slot`'s.
    pub(super) fn is_of(&self, slot: SequenceId) -> bool {
        self.slot == slot
    }

    /// Whether it reads `knots`, as they are.
    pub(super) fn reads(&self, knots: &Knotted) -> bool {
        self.knots.as_ref() == Some(&knots.keys)
    }

    /// Whether it reads section `section` of `conversation`'s substrate.
    pub(super) fn names(&self, conversation: &Conversation, section: SectionId) -> bool {
        self.lane.conversation.same_substrate(conversation)
            && self.lane.sections.iter().any(|p| p.id == section)
    }

    /// Its run, the job given up.
    pub(super) fn into_run(self) -> Run {
        self.lane.run
    }

    /// Whether it reads what a range lacks.
    fn opens_range(&self) -> bool {
        self.settles.is_none() && self.knots.is_none()
    }

    fn done(&self) -> bool {
        self.laid.is_none() && self.lane.read >= self.lane.sections.len()
    }

    /// The range places `placed` now: what has left is read no more, and what has
    /// entered is read last.
    fn want(&mut self, placed: &[Placed]) {
        let wanted: HashSet<StreamId> = placed.iter().map(|p| p.stream).collect();
        let read = self.lane.read;
        let mut at = 0;
        self.lane.sections.retain(|p| {
            at += 1;
            at <= read || wanted.contains(&p.stream)
        });
        let has: HashSet<StreamId> = self.lane.sections.iter().map(|p| p.stream).collect();
        self.lane.sections.extend(
            placed
                .iter()
                .filter(|p| p.held.is_none() && !has.contains(&p.stream))
                .cloned(),
        );
        if self
            .lane
            .trunk
            .is_some_and(|t| t > self.lane.sections.len())
        {
            self.lane.trunk = None;
        }
    }
}

/// The jobs, first asked first, and how the last wave that carried any went.
#[derive(Default)]
pub(in super::super) struct HeadRide {
    jobs: Vec<HeadJob>,
    /// A wave wrote what is laid.
    rode: bool,
    /// The next wave carries none: the last was refused with them.
    sits_out: bool,
    /// The widest pass since one was refused.
    width: Option<usize>,
    /// The slots whose range has nothing to settle until it takes other sections.
    rests: HashSet<SequenceId>,
}

impl HeadRide {
    /// The runs of every job, to be let go of.
    pub(super) fn take_runs(&mut self) -> Vec<Run> {
        self.rode = false;
        std::mem::take(&mut self.jobs)
            .into_iter()
            .map(|j| j.lane.run)
            .collect()
    }

    /// The heads the jobs have read and no slot names yet.
    pub(super) fn read(&self) -> impl Iterator<Item = HeadKey> + '_ {
        self.jobs
            .iter()
            .flat_map(|j| j.lane.heads.values().copied())
    }

    /// The job that reads what `slot`'s range lacks.
    fn of(&self, slot: SequenceId) -> Option<usize> {
        self.jobs
            .iter()
            .position(|j| j.slot == slot && j.opens_range())
    }

    /// The first job a question of `slot` waits for: its range's, or its view's.
    fn awaited(&self, slot: SequenceId) -> Option<usize> {
        self.jobs
            .iter()
            .position(|j| j.slot == slot && j.settles.is_none())
    }

    /// Whether a question of `slot` waits for a job.
    pub(super) fn waits_on(&self, slot: SequenceId) -> bool {
        self.awaited(slot).is_some()
    }

    /// Whether a job reads `knots` for `slot`.
    pub(super) fn reads_knots(&self, slot: SequenceId, knots: &Knotted) -> bool {
        self.jobs.iter().any(|j| j.slot == slot && j.reads(knots))
    }

    /// Take the jobs that read knots and that `take` picks.
    pub(super) fn take_knot_jobs(&mut self, take: impl Fn(&HeadJob) -> bool) -> Vec<HeadJob> {
        let (taken, stay) = std::mem::take(&mut self.jobs)
            .into_iter()
            .partition(|j| j.knots.is_some() && take(j));
        self.jobs = stay;
        taken
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Whether `slot`'s range may have sections to settle: none of it is being read, and
    /// it was not found settled.
    pub(super) fn settles_on(&self, slot: SequenceId) -> bool {
        !self.rests.contains(&slot)
            && self
                .jobs
                .iter()
                .all(|j| j.slot != slot || j.knots.is_some())
    }

    /// `slot`'s range is settled until it takes other sections.
    pub(super) fn rest(&mut self, slot: SequenceId) {
        self.rests.insert(slot);
    }

    /// `job` reads what a range or a view lacks: ahead of the ones that settle, which
    /// nothing waits for.
    pub(super) fn open(&mut self, job: HeadJob) {
        let at = self.jobs.iter().position(|j| j.settles.is_some());
        self.jobs.insert(at.unwrap_or(self.jobs.len()), job);
    }

    /// Whether another question's heads may be asked for beside those of the questions
    /// that wait on `slots`.
    ///
    /// **Only the questions' own jobs are counted.** A reply asks for the heads of what
    /// enters its range whenever it is laid out again, and nothing holds that back, so
    /// with those counted enough replies would leave no room for a question for as long
    /// as they ran.
    fn takes_a_question(&self, slots: impl Iterator<Item = SequenceId>) -> bool {
        slots.filter(|&s| self.waits_on(s)).count() < QUESTIONS
    }

    /// `lane` settles `slot`'s range.
    pub(super) fn settle(&mut self, slot: SequenceId, lane: Lane) {
        self.jobs.push(HeadJob {
            settles: Some(0),
            ..HeadJob::new(slot, lane)
        });
    }
}

impl Scheduler {
    /// Whether sections wait for a wave to read them.
    pub(in super::super) fn heads_wait(&self) -> bool {
        !self.head_runs.ride.jobs.is_empty()
    }

    /// The live tokens of heads the last step carried.
    pub(in super::super) fn heads_carried(&self) -> usize {
        let ride = &self.head_runs.ride;
        if !ride.rode {
            return 0;
        }
        let laid = ride.jobs.iter().filter_map(|j| j.laid.as_ref());
        laid.map(|l| l.ids.len()).sum()
    }

    /// Whether `pending` is not to be admitted yet: its range's heads were not asked for,
    /// or are being read.
    pub(in super::super) fn submit_waits(&self, pending: &submit_admit::PendingSubmit) -> bool {
        !pending.asked || self.head_runs.ride.waits_on(pending.parent())
    }

    /// Ask for the heads of the submitted turns that have not, as far as there is room
    /// for questions ([`HeadRide::takes_a_question`]).
    pub(in super::super) fn ask_submit_heads(&mut self) {
        for i in 0..self.pending_submits.len() {
            let p = &self.pending_submits[i];
            if p.asked {
                continue;
            }
            let slot = p.parent();
            let reads = (!p.skip_projection)
                .then(|| self.slot_conversations.get(&slot).cloned())
                .flatten();
            if let Some(conversation) = reads {
                let asked = self.pending_submits.iter().filter(|p| p.asked);
                if !self
                    .head_runs
                    .ride
                    .takes_a_question(asked.map(|p| p.parent()))
                {
                    continue;
                }
                let segments = p.projected_segments.clone();
                self.place_heads(slot, &conversation, &segments, true);
            }
            self.pending_submits[i].asked = true;
        }
    }

    /// Have `slot`'s range, which places `placed`, read: on its job, or a new one.
    pub(super) fn want_heads(
        &mut self,
        slot: SequenceId,
        conversation: &Conversation,
        root: &super::HeadRoot,
        placed: &[Placed],
    ) {
        self.head_runs.ride.rests.remove(&slot);
        if let Some(i) = self.head_runs.ride.of(slot) {
            self.head_runs.ride.jobs[i].want(placed);
            return;
        }
        match self.lane_for(slot, conversation, root, placed) {
            Ok(Some(lane)) => self.head_runs.ride.open(HeadJob::new(slot, lane)),
            Ok(None) => {}
            Err(e) => self.report_unmade(slot, placed.len(), e),
        }
    }

    /// Lay the next sections of the jobs that wait on their runs, for the next wave to
    /// carry: before a step arms anything, since what is laid claims ground. `beside`
    /// decodes a wave carries [`beside_decodes`] tokens of them, and alone a prefill's
    /// pass.
    pub(in super::super) fn board_heads(&mut self, beside: bool) {
        self.land_heads();
        // A range settles in what the ranges that open leave.
        if beside && !self.heads_wait() {
            self.settle_next();
        }
        if std::mem::take(&mut self.head_runs.ride.sits_out) || !self.heads_wait() {
            return;
        }
        let pass = self.prefill_pass_budget();
        let left = match beside {
            true => pass.min(self.beside_the_decodes()),
            false => pass,
        };
        let left = left.min(self.head_runs.ride.width.unwrap_or(usize::MAX));
        // What no wave took the last time is aboard still.
        let aboard = |jobs: &[HeadJob]| -> usize {
            let laid = jobs.iter().filter_map(|j| j.laid.as_ref());
            laid.map(|l| l.ids.len()).sum()
        };
        let standing = aboard(&self.head_runs.ride.jobs);
        let mut left = left.saturating_sub(standing);
        let mut first = standing == 0;
        for mut job in std::mem::take(&mut self.head_runs.ride.jobs) {
            if left == 0 || job.laid.is_some() {
                self.head_runs.ride.jobs.push(job);
                continue;
            }
            match self.board_job(&mut job, &mut left, first) {
                Ok(()) if job.done() => self.finish_job(job, Ok(())),
                Ok(()) => {
                    first &= job.laid.is_none();
                    self.head_runs.ride.jobs.push(job);
                }
                Err(Unmade::NoRoom(why)) => self.job_refused(job, why),
                Err(e) => self.finish_job(job, Err(e)),
            }
        }
    }

    /// [`beside_decodes`] for the questions that wait for their heads now and the replies
    /// that decode. Background work is neither: nobody waits on it.
    fn beside_the_decodes(&self) -> usize {
        let somebodys = |id| !is_background(self.decode_priority_or_high(id));
        let waiting = self.pending_submits.iter().filter(|p| self.submit_waits(p));
        beside_decodes(
            waiting.filter(|p| somebodys(p.parent())).count(),
            self.replies_awaited(),
        )
    }

    /// What is laid for the wave being formed: each run's sequence and its tokens.
    pub(in super::super) fn heads_aboard(&self) -> (Vec<usize>, Vec<Vec<u32>>) {
        let ride = &self.head_runs.ride;
        if ride.rode {
            return (Vec::new(), Vec::new());
        }
        ride.jobs
            .iter()
            .filter_map(|j| Some((j.lane.run.seq.0, j.laid.as_ref()?.ids.clone())))
            .unzip()
    }

    /// Lay `job`'s next pass, taking its tokens from `left`. Sections with nothing live
    /// are read by being laid.
    fn board_job(
        &mut self,
        job: &mut HeadJob,
        left: &mut usize,
        mut first: bool,
    ) -> Result<(), Unmade> {
        loop {
            self.fork_trunk(&mut job.lane)?;
            let ahead: Vec<SectionId> = job.lane.sections[job.lane.read..]
                .iter()
                .take(brought(*left))
                .map(|p| p.id)
                .collect();
            let began = Instant::now();
            self.bring_hot(&job.lane.conversation, &ahead)?;
            job.lane.times.since(ReadPart::Lift, began);
            let upto = job.lane.read + ahead.len();
            let riding = self.board(&mut job.lane, left, first, upto)?;
            if riding.is_empty() {
                return Ok(());
            }
            let laid = self.lay(&mut job.lane, riding)?;
            if !laid.ids.is_empty() {
                job.laid = Some(laid);
                return Ok(());
            }
            first &= laid.riding.is_empty();
            self.keep_read(&mut job.lane, laid)?;
        }
    }

    /// The wave wrote what was laid.
    pub(in super::super) fn heads_rode(&mut self) {
        let ride = &mut self.head_runs.ride;
        ride.width = None;
        ride.rode = true;
        for j in &mut ride.jobs {
            if j.laid.is_some() {
                j.refused = 0;
                self.session.prefill_landed(j.lane.run.seq.0);
            }
        }
    }

    /// The wave that carried what was laid did not run: it comes off its runs, and the
    /// next wave goes without. A wave not taken back whole may have left rows half
    /// written, and those runs are let go of.
    pub(in super::super) fn heads_refused(&mut self, e: &candle::Error) {
        let intact = is_step_refusal(e);
        self.head_runs.ride.sits_out = true;
        let mut tokens = 0;
        for mut job in std::mem::take(&mut self.head_runs.ride.jobs) {
            let Some(laid) = job.laid.take() else {
                self.head_runs.ride.jobs.push(job);
                continue;
            };
            tokens += laid.ids.len();
            let back = match intact {
                true => self.take_back(&job.lane.run, &laid),
                false => Err(Unmade::Fault(ConversationError::Channel(format!(
                    "the wave that carried them failed: {e}"
                )))),
            };
            match back {
                Ok(()) => {
                    job.lane.read -= laid.riding.len();
                    self.job_refused(job, e.to_string());
                }
                Err(e) => self.finish_job(job, Err(e)),
            }
        }
        self.head_runs.ride.width = Some((tokens / 2).max(LEAST_TOKENS));
    }

    /// `job`'s next pass had no room: it waits for another wave, or ends with what it
    /// has.
    fn job_refused(&mut self, mut job: HeadJob, why: String) {
        job.refused += 1;
        match job.refused < REFUSALS {
            true => self.head_runs.ride.jobs.push(job),
            false => self.finish_job(job, Err(Unmade::NoRoom(why))),
        }
    }

    /// Keep what the last wave wrote.
    pub(in super::super) fn land_heads(&mut self) {
        if !std::mem::take(&mut self.head_runs.ride.rode) {
            return;
        }
        self.settle_native_head();
        for mut job in std::mem::take(&mut self.head_runs.ride.jobs) {
            let kept = match job.laid.take() {
                Some(laid) => self.keep_read(&mut job.lane, laid),
                None => Ok(()),
            };
            if kept.is_ok() {
                self.give_settled(&mut job);
            }
            match kept {
                Ok(()) if job.done() => self.finish_job(job, Ok(())),
                Ok(()) => self.head_runs.ride.jobs.push(job),
                Err(e) => self.finish_job(job, Err(e)),
            }
        }
    }

    /// `job` is over: its slot has the heads it read, and its range's run unless a fault
    /// left it other than its chain says. A turn that decodes on the slot is laid out
    /// again under them.
    fn finish_job(&mut self, job: HeadJob, outcome: Result<(), Unmade>) {
        if job.settles.is_some() {
            return self.finish_settling(job, outcome);
        }
        let of_range = job.opens_range();
        let HeadJob {
            slot, lane, asked, ..
        } = job;
        let (wanted, read) = (lane.sections.len(), lane.heads.len());
        // A slot retired meanwhile has nothing to read them.
        let Some(state) = self.slot_projection_state.get_mut(&slot) else {
            self.release_runs(Some(lane.run));
            return;
        };
        state.heads.extend(lane.heads);
        state.heads_asked = Some(Instant::now());
        // The question that waited for them can be admitted.
        self.settled_since_admit = true;
        let (held, bytes) = self.section_heads.census();
        tracing::info!(
            target: "candle_conversation::scheduler::section_heads",
            slot = slot.0,
            sections = wanted,
            read,
            run = lane.run.laid.len(),
            ms = asked.elapsed().as_millis() as u64,
            split = %lane.times,
            held,
            held_mib = bytes >> 20,
            "section heads read"
        );
        let sound = !matches!(outcome, Err(Unmade::Fault(_)));
        if let Err(e) = outcome {
            self.report_unmade(slot, wanted.saturating_sub(lane.read), e);
        }
        let old = match sound && of_range {
            true => self.head_runs.keep(slot, lane.run),
            false => Some(lane.run),
        };
        self.release_runs(old);
        if read > 0 {
            self.lay_out_again(slot);
        }
        self.trim_heads();
        let runs = self.take_idle_runs(IDLE_RUNS);
        self.release_runs(runs);
    }

    /// The slot of a job that settles has the heads it has read, once they are a group's
    /// tokens or the last.
    fn give_settled(&mut self, job: &mut HeadJob) {
        let Some(given) = job.settles else {
            return;
        };
        let new = &job.lane.sections[given..job.lane.read];
        let heads: PlacedHeads = new
            .iter()
            .filter_map(|p| Some((p.id, *job.lane.heads.get(&p.id)?)))
            .collect();
        let tokens: usize = heads
            .values()
            .map(|&k| self.section_heads.live_tokens(k))
            .sum();
        if tokens >= GROUP || job.done() {
            job.settles = Some(job.lane.read);
            self.give_heads(job.slot, heads);
        }
    }

    /// `job` read the range it settles, or could not. What entered meanwhile it reads too;
    /// then its run is the slot's. A range it could not finish keeps what it was given, and
    /// is not tried again until it takes other sections.
    fn finish_settling(&mut self, mut job: HeadJob, outcome: Result<(), Unmade>) {
        let slot = job.slot;
        if outcome.is_ok() {
            // What enters now is on the run that job reads on, and has no head yet.
            if self.head_runs.ride.of(slot).is_some() {
                self.head_runs.ride.jobs.push(job);
                return;
            }
            let entered = self.entered_since(slot, &job.lane);
            if !entered.is_empty() {
                job.lane.sections.extend(entered);
                self.head_runs.ride.jobs.push(job);
                return;
            }
        }
        let HeadJob { lane, asked, .. } = job;
        tracing::info!(
            target: "candle_conversation::scheduler::section_heads",
            slot = slot.0,
            sections = lane.sections.len(),
            read = lane.read,
            ms = asked.elapsed().as_millis() as u64,
            split = %lane.times,
            "range settled"
        );
        self.head_runs.ride.rest(slot);
        let left = lane.sections.len() - lane.read;
        let old = match outcome {
            Ok(()) if self.slot_projection_state.contains_key(&slot) => {
                self.head_runs.keep(slot, lane.run)
            }
            Ok(()) => Some(lane.run),
            Err(e) => {
                self.report_unmade(slot, left, e);
                Some(lane.run)
            }
        };
        self.release_runs(old);
        self.trim_heads();
    }

    /// Have the turns that decode on `slot` laid out again: it has other heads.
    pub(super) fn lay_out_again(&mut self, slot: SequenceId) {
        let views: Vec<SequenceId> = self
            .turn_views
            .iter()
            .filter(|(v, view)| view.parent_id == slot && self.decodes_live(**v))
            .map(|(&v, _)| v)
            .collect();
        for view in views {
            Self::queue_reprojection(&mut self.pending_relayouts, view);
        }
    }

    /// Let go of the heads no range has that are past what is kept of them.
    fn trim_heads(&mut self) {
        let placed = self.placed_heads();
        self.section_heads.trim(&placed, UNPLACED_BYTES);
    }

    /// Whether `view`'s turn decodes a reply of its own, which can be laid out again at
    /// any step: a played-back one's layouts fall where its recording's did.
    pub(in super::super) fn decodes_live(&self, view: SequenceId) -> bool {
        self.active_decodes
            .get(&view)
            .is_some_and(|d| !d.finished && d.recorded_reply.is_none())
    }

    /// Run waves of nothing but heads until `slot`'s are read, for a layout that can
    /// neither wait nor be laid out again.
    pub(in super::super) fn drive_heads(&mut self, slot: SequenceId) {
        let held = (self.wave_cohort_advanced, self.wave_section_advanced);
        (self.wave_cohort_advanced, self.wave_section_advanced) = (true, true);
        while let Some(i) = self.head_runs.ride.awaited(slot) {
            self.head_runs.ride.jobs[..=i].rotate_right(1);
            self.board_heads(false);
            if let Err(e) = self.decode_forward_cobatched(&[], &[], &[], &[], &[], &[]) {
                tracing::debug!(
                    target: "candle_conversation::scheduler::section_heads",
                    slot = slot.0,
                    "a wave of section heads did not run: {e}"
                );
            }
            self.land_heads();
        }
        (self.wave_cohort_advanced, self.wave_section_advanced) = held;
    }

    /// Let go of `slot`'s job and its run: the slot is retired.
    pub(in super::super) fn drop_heads(&mut self, slot: SequenceId) {
        let (gone, stay): (Vec<HeadJob>, Vec<HeadJob>) =
            std::mem::take(&mut self.head_runs.ride.jobs)
                .into_iter()
                .partition(|j| j.slot == slot);
        self.head_runs.ride.jobs = stay;
        self.head_runs.ride.rests.remove(&slot);
        for job in gone {
            self.session.prefill_landed(job.lane.run.seq.0);
            self.release_runs(Some(job.lane.run));
        }
        let run = self.head_runs.take(slot);
        self.release_runs(run);
    }
}

#[cfg(test)]
mod tests {
    use candle_nn::kv_cache::TIER_REFUSED_MARKER;

    use super::super::super::tests_fixtures::tests::make_test_scheduler;
    use super::super::chain::{Chain, HeadKey};
    use super::super::times::ReadTimes;
    use super::super::HeadRead;
    use super::*;

    const SLOT: SequenceId = SequenceId(41);

    fn section(stream: u64) -> Placed {
        Placed::of(StreamId(stream))
    }

    /// A job of [`SLOT`] over sections `streams`, `read` of them read, on run `seq`.
    fn job(seq: usize, streams: &[u64], read: usize) -> HeadJob {
        HeadJob::new(
            SLOT,
            Lane {
                run: Run {
                    seq: SequenceId(seq),
                    chain: Chain::new(7),
                    prompt: (0, 0),
                    laid: Vec::new(),
                },
                conversation: Conversation::new(),
                read_as: HeadRead::Header,
                sections: streams.iter().map(|&s| section(s)).collect(),
                heads: PlacedHeads::default(),
                read,
                trunk: None,
                times: ReadTimes::default(),
            },
        )
    }

    /// A scheduler whose [`SLOT`] has a pass of `ids` aboard, the last of its job.
    fn aboard(ids: &[u32]) -> (Scheduler, usize) {
        let (mut s, _tx) = make_test_scheduler();
        let seq = s.session.create_sequence().expect("a sequence");
        s.slot_projection_state.entry(SLOT).or_default();
        let mut j = job(seq, &[], 0);
        j.laid = Some(Boarded::of(ids));
        s.head_runs.ride.jobs.push(j);
        (s, seq)
    }

    fn streams(j: &HeadJob) -> Vec<u64> {
        j.lane.sections.iter().map(|p| p.stream.0).collect()
    }

    /// **A range that changes while it is read changes what is left of it**: of 1 to 4
    /// with two read, 3 has left and 5 entered.
    #[test]
    fn a_job_follows_its_range() {
        let mut j = job(1, &[1, 2, 3, 4], 2);
        j.want(&[section(2), section(4), section(5)]);
        assert_eq!(streams(&j), [1, 2, 4, 5]);
        assert_eq!(j.lane.read, 2);
        assert!(!j.done());
    }

    /// **A pass a wave wrote is kept before the next is formed**, and the job that has no
    /// more is over, its run its slot's.
    #[test]
    fn a_pass_that_rode_lands() {
        let (mut s, _) = aboard(&[]);
        s.land_heads();
        assert!(s.heads_wait(), "nothing rode");
        s.heads_rode();
        s.land_heads();
        assert!(!s.heads_wait());
        assert!(s.head_runs.reads_on(SLOT));
    }

    /// **A refused pass is one pass**: its job waits for the wave after next in a
    /// narrower one, and gives up only when refused again and again.
    #[test]
    fn a_refused_pass_waits_in_a_narrower_one() {
        let (mut s, _) = aboard(&[3; 1000]);
        let refusal = candle::Error::Msg(TIER_REFUSED_MARKER.into());
        s.heads_refused(&refusal);
        let ride = &s.head_runs.ride;
        assert_eq!((ride.width, ride.sits_out), (Some(500), true));
        assert_eq!((ride.jobs.len(), ride.jobs[0].refused), (1, 1));
        for _ in 1..REFUSALS {
            let mut j = s.head_runs.ride.jobs.remove(0);
            j.laid = Some(Boarded::of(&[3, 1, 4]));
            s.head_runs.ride.jobs.push(j);
            s.heads_refused(&refusal);
        }
        assert!(!s.heads_wait());
        assert!(s.head_runs.reads_on(SLOT), "what was read stands");
        assert_eq!(s.head_runs.ride.width, Some(LEAST_TOKENS));
    }

    /// A run whose rows may be half written is no slot's to read on.
    #[test]
    fn a_run_half_written_is_let_go_of() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.heads_refused(&candle::Error::Msg("a fault".into()));
        assert!(!s.heads_wait() && !s.head_runs.reads_on(SLOT));
    }

    /// **A wave carries what is laid, once.**
    #[test]
    fn a_wave_carries_what_is_laid_once() {
        let (mut s, seq) = aboard(&[3, 1, 4]);
        assert_eq!(s.heads_aboard(), (vec![seq], vec![vec![3, 1, 4]]));
        s.board_heads(true);
        assert_eq!(s.heads_aboard().0, [seq], "no wave took it: aboard still");
        s.heads_rode();
        assert_eq!(s.heads_aboard(), (vec![], vec![]));
    }

    /// **A pass reads no section it did not bring**: a full one's 96, a step's 16, and one
    /// at the least.
    #[test]
    fn a_pass_brings_what_it_can_read() {
        assert_eq!(
            [0, 64, 65, 1024, 6144, 9000].map(brought),
            [1, 1, 2, 16, 96, 96]
        );
    }

    /// **A range that opens is read ahead of one that settles**, which holds back no
    /// question of its slot.
    #[test]
    fn a_range_that_opens_goes_first() {
        let mut ride = HeadRide::default();
        ride.settle(SLOT, job(1, &[1, 2], 0).lane);
        assert_eq!((ride.of(SLOT), ride.settles_on(SLOT)), (None, false));
        ride.open(job(2, &[3], 0));
        ride.open(job(3, &[4], 0));
        let runs: Vec<usize> = ride.jobs.iter().map(|j| j.lane.run.seq.0).collect();
        assert_eq!(runs, [2, 3, 1]);
        assert_eq!(ride.of(SLOT), Some(0));
    }

    /// **Replies hold back no question.** Twenty jobs of replies leave room for all
    /// eight questions; an eighth question's job leaves none for a ninth, and a question
    /// whose job is over makes room again.
    #[test]
    fn replies_hold_back_no_question() {
        let mut ride = HeadRide::default();
        let asks = |ride: &mut HeadRide, slot| {
            let lane = job(slot, &[1], 0).lane;
            ride.open(HeadJob::new(SequenceId(slot), lane));
        };
        for reply in 100..120 {
            asks(&mut ride, reply);
        }
        let waiting = |n: usize| (0..n).map(SequenceId);
        assert!(ride.takes_a_question(waiting(0)));
        for question in 0..8 {
            assert!(ride.takes_a_question(waiting(question)));
            asks(&mut ride, question);
        }
        assert!(!ride.takes_a_question(waiting(8)));
        ride.jobs.retain(|j| j.slot != SequenceId(3));
        assert!(ride.takes_a_question(waiting(8)));
    }

    /// **A slot has the heads settled for the ones it had, and in the end their run.** A
    /// section that left meanwhile gets none.
    #[test]
    fn a_slot_has_what_settled_in_place_of_what_it_had() {
        let (mut s, _tx) = make_test_scheduler();
        let [run, whole] = [(); 2].map(|()| s.session.create_sequence().expect("a sequence"));
        s.head_runs.keep(SLOT, job(run, &[], 0).lane.run);
        let id = |stream| section(stream).id;
        let keys = |root: u64| -> Vec<HeadKey> {
            let mut chain = Chain::new(root);
            (1..=3).map(|n| chain.read(StreamId(n), None)).collect()
        };
        let (old, new) = (keys(7), keys(8));
        let state = s.slot_projection_state.entry(SLOT).or_default();
        state.heads = [(id(1), old[0]), (id(2), old[1])].into_iter().collect();
        let mut j = job(whole, &[1, 2, 3], 2);
        j.lane.heads = (1..=2).map(|n| (id(n), new[n as usize - 1])).collect();
        j.settles = Some(0);
        // Fewer than a group's tokens, and more to read: the slot has what it had.
        s.give_settled(&mut j);
        assert_eq!((j.settles, s.heads_of(SLOT)[&id(1)]), (Some(0), old[0]));
        j.lane.read = 3;
        s.give_settled(&mut j);
        let had: PlacedHeads = [(id(1), new[0]), (id(2), new[1])].into_iter().collect();
        assert_eq!((j.settles, s.heads_of(SLOT)), (Some(3), had));
        s.finish_settling(j, Ok(()));
        assert_eq!(s.head_runs.of(SLOT).map(|r| r.seq.0), Some(whole));
        assert!(!s.heads_wait());
        assert!(!s.head_runs.ride.settles_on(SLOT), "it is settled");
    }

    /// A slot retired while its heads ride keeps neither job nor run.
    #[test]
    fn a_retired_slot_keeps_no_job() {
        let (mut s, _) = aboard(&[3, 1, 4]);
        s.drop_heads(SequenceId(7));
        assert!(s.heads_wait(), "another slot's stay");
        s.drop_heads(SLOT);
        assert!(!s.heads_wait() && !s.head_runs.reads_on(SLOT));
    }
}
