//! Daemon load-state machine — what the loading screen reads.
//!
//! The counterpart of `zend/src/loading.rs`, with npcd's own phases. A restart
//! is not instant here: the weights are gigabytes, the redo log has to be
//! replayed, and the mind's layers have to be diffed against what the substrate
//! already holds. That is tens of seconds during which the console must show
//! something truthful rather than an empty shell or a spinner that means
//! nothing.
//!
//! # The phases, and why each is separately visible
//!
//! A single "starting…" tells an operator nothing about *where* a slow start is
//! slow, and the four phases fail for completely different reasons — a missing
//! GGUF, a corrupt segment, an unreadable mind directory. Naming each one turns
//! "npcd is hanging" into "npcd is on Replaying substrate, 40 000 of 250 000
//! turns", which is a fact somebody can act on.
//!
//! [`LoadProgress`] is the single source of truth. The loader advances it with
//! [`LoadProgress::set_step`], reports within a step via
//! [`LoadProgress::set_progress`], and finishes with
//! [`LoadProgress::mark_ready`]. `GET /v1/status` reads a snapshot.

use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

/// Phases of startup, in execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadStep {
    /// Fetch (if absent) and load the GGUF onto the card.
    Model,
    /// Replay the redo log at `substrate/` into the in-RAM substrate.
    Substrate,
    /// With `--cluster`, join the gateways (`docs/replicated_substrate.md`
    /// §7.6): dial each until one admits this member, every one has failed an
    /// attempt, or ten seconds have passed. Skipped standalone.
    Connecting,
    /// Catch up on what the group wrote while this member was away, and take
    /// a generation for what it wrote cut off (§7.2, §7.6). Skipped standalone
    /// and when no cluster was reached.
    #[serde(rename = "catchup")]
    CatchUp,
    /// Install every act into the schema's `tools` collection, one member each,
    /// so a turn can show the ones it is able to take. See `engine::tools::install`.
    ///
    /// **Before [`LoadStep::Layers`], and the order is load-bearing.** Every
    /// layer frames on the shared system prompt, and the acts are part of that
    /// prompt. A turn prefilled while they are still absent captures its KV —
    /// and the wide-Q signature the gather matches against — under a prompt that
    /// is not the one any character will ever think under. The documents would
    /// be *in* the substrate and subtly mismatched to every query made of them,
    /// which is the worst kind of wrong: nothing fails, and retrieval is quietly
    /// worse than it should be.
    Tools,
    /// Write each act's exemplars — its authored examples and the ways it is
    /// asked for — so provenance has something to rank the acts by. Each is
    /// written once and found again on every later start. See
    /// `engine::calibrate`.
    Calibrating,
    /// Diff the mind directory against what the substrate holds and ingest the
    /// difference — the step that puts a world's documents where a character can
    /// reach them.
    Layers,
    /// Bring the cast up: one inbox and one scheduled heartbeat per character.
    Waking,
}

impl LoadStep {
    /// Canonical order. Each phase depends on the one before it: the substrate
    /// needs the model's engine, the layers need the prompt the acts complete,
    /// and the cast needs the world it is about to think about.
    pub const ALL: &'static [LoadStep] = &[
        LoadStep::Model,
        LoadStep::Substrate,
        LoadStep::Connecting,
        LoadStep::CatchUp,
        LoadStep::Tools,
        LoadStep::Calibrating,
        LoadStep::Layers,
        LoadStep::Waking,
    ];

    /// The step's id on the wire — the `data-step` the console's overlay lists.
    pub fn id(self) -> &'static str {
        match self {
            LoadStep::Model => "model",
            LoadStep::Substrate => "substrate",
            LoadStep::Connecting => "connecting",
            LoadStep::CatchUp => "catchup",
            LoadStep::Tools => "tools",
            LoadStep::Calibrating => "calibrating",
            LoadStep::Layers => "layers",
            LoadStep::Waking => "waking",
        }
    }

    /// The line the overlay renders.
    pub fn label(self) -> &'static str {
        match self {
            LoadStep::Model => "Loading model",
            LoadStep::Substrate => "Replaying substrate",
            LoadStep::Connecting => "Connecting to the cluster",
            LoadStep::CatchUp => "Catching up",
            LoadStep::Layers => "Ingesting mind layers",
            LoadStep::Tools => "Installing tools",
            LoadStep::Calibrating => "Calibrating acts",
            LoadStep::Waking => "Waking the cast",
        }
    }

    /// The noun this step's counter counts, rendered as "N / M unit" beside the
    /// bar. Empty where the counter is a scaled fraction rather than a count of
    /// anything a person would name, in which case only the bar shows.
    pub fn unit(self) -> &'static str {
        match self {
            LoadStep::Model => "layers",
            LoadStep::Substrate => "turns",
            LoadStep::Connecting => "clusters",
            LoadStep::CatchUp => "records",
            LoadStep::Layers => "files",
            LoadStep::Tools => "tools",
            LoadStep::Calibrating => "examples",
            LoadStep::Waking => "characters",
        }
    }
}

/// The loading state at a moment.
#[derive(Clone, Debug, Serialize)]
pub struct LoadingSnapshot {
    pub current: LoadStep,
    pub label: &'static str,
    /// 0.0–1.0 within the current step.
    pub progress: f32,
    pub completed: Vec<LoadStep>,
    /// Absolute position inside the step. `total == 0` means nothing countable
    /// has been reported yet, and the bar reads zero rather than guessing.
    pub progressed: u64,
    pub total: u64,
    pub unit: String,
    /// A specific thing being worked on right now — the file being ingested, the
    /// character being woken. Sub-step detail, so one phase can name an
    /// arbitrary number of items without needing a phase each.
    pub detail: String,
    pub elapsed_ms: u64,
    /// Tokens prefilled so far in this phase, and the rate they arrived at.
    ///
    /// **Documents are the wrong unit for the question anyone actually asks.**
    /// A layer's documents differ by an order of magnitude in length, so "208 of
    /// 1267" says nothing about how fast the engine is going or how long the
    /// rest will take. Tokens are what the GPU actually processes, and tokens
    /// per second is the number that compares directly against the
    /// forward-batched gate's prefill rate — the same measurement, on the same
    /// card, so a slow ingest can be recognised as slow rather than merely
    /// long.
    ///
    /// `zend` has had exactly this since its upload pipeline was built
    /// (`zend::loading::IngestStats`); npcd copied the structure around it and
    /// left the counter out.
    pub prefill_tokens: u64,
    /// Cumulative tokens over the phase's elapsed wall time. `None` before any
    /// tokens have been counted, so the console shows nothing rather than a
    /// zero that reads as a stalled engine.
    pub prefill_tps: Option<f64>,
    /// The other tenants of the process this load is waiting for before the
    /// shared engine can be built — the last line of the overlay while any
    /// remain.
    pub waiting_for: Vec<&'static str>,
}

impl LoadingSnapshot {
    /// Whether a load at this point has shown the build works
    /// (`host::TenantStatus::proven`): the model loaded, the substrate opened,
    /// the acts installed and calibrated, and the ingest's widest forward —
    /// the prefill wave every document goes through — has sealed a document
    /// into the substrate. That wave is the one a build has failed at for every
    /// document while everything before it passed, so the proof waits for it.
    /// What is left after — the rest of the mind's documents, then waking the
    /// cast — is as long as the mind is: on a fresh substrate far longer than a
    /// supervisor's trial waits, and nothing more about the binary. A mind with
    /// nothing to ingest goes straight on to waking.
    pub fn proves_the_build(&self) -> bool {
        match self.current {
            LoadStep::Model
            | LoadStep::Substrate
            | LoadStep::Connecting
            | LoadStep::CatchUp
            | LoadStep::Tools
            | LoadStep::Calibrating => false,
            LoadStep::Layers => self.prefill_tokens > 0,
            LoadStep::Waking => true,
        }
    }
}

/// Shared, mutable load progress. A `None` snapshot means ready — the console
/// drops the overlay and shows the app.
pub struct LoadProgress {
    inner: Mutex<Inner>,
    /// See [`LoadingSnapshot::waiting_for`]. Apart from the step state: the
    /// wait sits inside the model step and does not reset with a step.
    waiting_for: Mutex<Vec<&'static str>>,
}

enum Inner {
    Loading {
        current: LoadStep,
        progressed: u64,
        total: u64,
        unit: String,
        detail: String,
        started: Instant,
        /// Cumulative tokens prefilled in this phase — see
        /// [`LoadingSnapshot::prefill_tokens`].
        prefill_tokens: u64,
    },
    Ready,
}

impl Default for LoadProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl LoadProgress {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner::Loading {
                current: LoadStep::Model,
                progressed: 0,
                total: 0,
                unit: LoadStep::Model.unit().to_string(),
                detail: String::new(),
                started: Instant::now(),
                prefill_tokens: 0,
            }),
            waiting_for: Mutex::new(Vec::new()),
        }
    }

    /// The tenants this load is waiting for now; empty once it is not.
    pub fn set_waiting_for(&self, tenants: &[&'static str]) {
        *self.waiting_for.lock().unwrap() = tenants.to_vec();
    }

    /// Enter a phase. Resets the counter and the detail line, because a count
    /// carried over from the previous phase is worse than no count — it reads as
    /// progress through the new one.
    pub fn set_step(&self, step: LoadStep) {
        let mut g = self.inner.lock().unwrap();
        let started = match &*g {
            Inner::Loading { started, .. } => *started,
            Inner::Ready => Instant::now(),
        };
        *g = Inner::Loading {
            current: step,
            progressed: 0,
            total: 0,
            unit: step.unit().to_string(),
            detail: String::new(),
            started,
            // Reset with the counter, for the reason the counter is: a token
            // total carried over from the previous phase reads as throughput in
            // this one.
            prefill_tokens: 0,
        };
    }

    /// Add tokens the engine has just prefilled.
    ///
    /// Called per document by the ingest, so the rate is live rather than
    /// arriving at the end — which is the whole point of watching a load that
    /// takes half an hour.
    pub fn add_prefill_tokens(&self, n: u64) {
        if let Inner::Loading { prefill_tokens, .. } = &mut *self.inner.lock().unwrap() {
            *prefill_tokens += n;
        }
    }

    /// Report position within the current phase.
    pub fn set_progress(&self, progressed: u64, total: u64) {
        if let Inner::Loading {
            progressed: p,
            total: t,
            ..
        } = &mut *self.inner.lock().unwrap()
        {
            *p = progressed;
            *t = total;
        }
    }

    /// Name the specific item being worked on.
    pub fn set_detail(&self, detail: impl Into<String>) {
        if let Inner::Loading { detail: d, .. } = &mut *self.inner.lock().unwrap() {
            *d = detail.into();
        }
    }

    /// Override the counted noun — the `Layers` phase counts whatever the
    /// layer being ingested counts, which the phase itself cannot know.
    pub fn set_unit(&self, unit: impl Into<String>) {
        if let Inner::Loading { unit: u, .. } = &mut *self.inner.lock().unwrap() {
            *u = unit.into();
        }
    }

    /// Startup is over. Every later snapshot is `None`.
    pub fn mark_ready(&self) {
        *self.inner.lock().unwrap() = Inner::Ready;
    }

    pub fn is_ready(&self) -> bool {
        matches!(&*self.inner.lock().unwrap(), Inner::Ready)
    }

    /// `None` once ready.
    pub fn snapshot(&self) -> Option<LoadingSnapshot> {
        let g = self.inner.lock().unwrap();
        let Inner::Loading {
            current,
            progressed,
            total,
            unit,
            detail,
            started,
            prefill_tokens,
        } = &*g
        else {
            return None;
        };
        let elapsed = started.elapsed().as_secs_f64();
        // Everything strictly before the current step, by the canonical order.
        // Derived rather than accumulated so a phase that is skipped entirely
        // still counts as done — which is the normal case for `Layers` on a
        // daemon with no mind directory.
        let completed = LoadStep::ALL
            .iter()
            .take_while(|s| *s != current)
            .copied()
            .collect();
        Some(LoadingSnapshot {
            current: *current,
            label: current.label(),
            progress: if *total == 0 {
                0.0
            } else {
                (*progressed as f32 / *total as f32).clamp(0.0, 1.0)
            },
            completed,
            progressed: *progressed,
            total: *total,
            unit: unit.clone(),
            detail: detail.clone(),
            elapsed_ms: started.elapsed().as_millis() as u64,
            prefill_tokens: *prefill_tokens,
            // `None` until tokens have actually been counted: a zero rate and
            // an unmeasured one look identical on a chart, and the difference
            // is "the engine has stalled" against "nothing has reported yet".
            prefill_tps: (*prefill_tokens > 0 && elapsed > 0.0)
                .then(|| *prefill_tokens as f64 / elapsed),
            waiting_for: self.waiting_for.lock().unwrap().clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step's id is its serialized name — one spelling on the wire, whichever
    /// way it is reached.
    #[test]
    fn every_step_id_is_its_serialized_name() {
        for step in LoadStep::ALL {
            assert_eq!(serde_json::to_value(step).unwrap(), step.id());
        }
    }

    #[test]
    fn a_fresh_progress_is_on_the_first_step_and_not_ready() {
        let p = LoadProgress::new();
        let s = p.snapshot().expect("loading");
        assert_eq!(s.current, LoadStep::Model);
        assert!(s.completed.is_empty());
        assert_eq!(s.progress, 0.0);
        assert!(!p.is_ready());
    }

    /// The completed list is derived from position, not accumulated as steps
    /// run. A phase that does no work — `Layers` with no mind directory — is
    /// still behind you once you are past it, and an accumulated list would
    /// leave a gap in the overlay's tick marks.
    #[test]
    fn completed_is_everything_before_the_current_step() {
        let p = LoadProgress::new();
        p.set_step(LoadStep::Layers);
        let s = p.snapshot().expect("loading");
        assert_eq!(
            s.completed,
            vec![
                LoadStep::Model,
                LoadStep::Substrate,
                LoadStep::Connecting,
                LoadStep::CatchUp,
                LoadStep::Tools,
                LoadStep::Calibrating
            ]
        );
    }

    /// **The acts are installed before the layers, and the order is
    /// load-bearing.**
    ///
    /// Every layer frames on the shared system prompt, and the acts are part of
    /// it. A document prefilled before they exist captures its KV under a
    /// prompt no character will ever think under — the turns land, nothing
    /// errors, and retrieval is quietly worse than it should be for the life of
    /// that substrate.
    #[test]
    fn the_prompt_is_complete_before_anything_is_prefilled_against_it() {
        let pos = |want: LoadStep| LoadStep::ALL.iter().position(|s| *s == want).unwrap();
        assert!(
            pos(LoadStep::Tools) < pos(LoadStep::Layers),
            "layers are ingested before the prompt they frame on is finished"
        );
        // And both sit after the substrate they write into, and before the cast
        // that reads them.
        assert!(pos(LoadStep::Substrate) < pos(LoadStep::Tools));
        // An act's exemplars are written against its installed entry.
        assert!(pos(LoadStep::Tools) < pos(LoadStep::Calibrating));
        assert!(pos(LoadStep::Layers) < pos(LoadStep::Waking));
        // The cluster is joined once the substrate — and the node it carries —
        // is open, and before anything is written that the group would share.
        assert!(pos(LoadStep::Substrate) < pos(LoadStep::Connecting));
        assert!(pos(LoadStep::Connecting) < pos(LoadStep::CatchUp));
        assert!(pos(LoadStep::CatchUp) < pos(LoadStep::Tools));
    }

    #[test]
    fn ready_has_no_snapshot() {
        let p = LoadProgress::new();
        p.mark_ready();
        assert!(p.snapshot().is_none());
        assert!(p.is_ready());
    }

    /// A count carried into the next phase reads as progress through it. This is
    /// the one piece of state that must not survive a transition.
    #[test]
    fn entering_a_step_clears_the_previous_steps_counter_and_detail() {
        let p = LoadProgress::new();
        p.set_progress(400, 500);
        p.set_detail("qwen3.5-9b.gguf");
        p.set_step(LoadStep::Substrate);
        let s = p.snapshot().expect("loading");
        assert_eq!((s.progressed, s.total), (0, 0));
        assert_eq!(s.progress, 0.0);
        assert_eq!(s.detail, "");
        assert_eq!(s.unit, "turns", "the unit follows the step it entered");
    }

    /// A total of zero is "nothing counted yet", not "zero of zero done" — the
    /// difference between a bar at 0% and a division by zero.
    #[test]
    fn an_uncounted_step_reads_zero_rather_than_dividing_by_zero() {
        let p = LoadProgress::new();
        p.set_progress(7, 0);
        assert_eq!(p.snapshot().unwrap().progress, 0.0);
    }

    #[test]
    fn progress_is_clamped_to_the_step() {
        let p = LoadProgress::new();
        p.set_progress(900, 500);
        assert_eq!(p.snapshot().unwrap().progress, 1.0);
    }

    /// Every step must name itself and its unit, or the overlay renders a blank
    /// line where a phase should be.
    #[test]
    fn every_step_has_a_label() {
        for s in LoadStep::ALL {
            assert!(!s.label().is_empty(), "{s:?} has no label");
        }
        assert_eq!(
            LoadStep::ALL.len(),
            8,
            "a step was added without a decision"
        );
    }

    /// Elapsed time runs across the whole load, not per phase — an operator
    /// watching a slow start wants "this has been going 90 seconds", and a timer
    /// that reset each phase would never show more than the current one.
    #[test]
    fn elapsed_survives_a_step_change() {
        let p = LoadProgress::new();
        std::thread::sleep(std::time::Duration::from_millis(12));
        p.set_step(LoadStep::Waking);
        assert!(p.snapshot().unwrap().elapsed_ms >= 10);
    }
}
