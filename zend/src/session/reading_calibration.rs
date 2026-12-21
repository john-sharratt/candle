//! The reading calibration's pass and its install
//! (`docs/kv_placed_unmask.md` §12).
//!
//! **Every member installs the stored cascade.** One task looks at the record
//! `reading_cascade/<trunk>` at load and every [`RECHECK`] after: a cascade
//! fitted for this trunk behind the frame the knowledge base is addressed
//! behind is installed in the scheduler
//! ([`ConversationEngine::install_reading_cascade`]), once a record; none, or
//! one fitted behind another frame, is removed, and a reading slot reads its
//! placed sections' first KV layer as stored.
//!
//! **One member fits it**, under its lease
//! (`ingest_lease::share_reading_cascade`), once the questions' calibration
//! has drained (`calibrate::reading::phase`) and when no pass has run behind
//! this frame: [`FIT_DRAWS`] draws and [`HELD_DRAWS`] apart, drawn from the
//! knowledge base as the run-off draws them (`session::reading_pairs`), each
//! laid out on production's sealed turn and read off its sealed slot with the
//! first KV layer's pass as the reference (`runoff::sealed_rows`), summed into
//! the cascade ([`CascadeTrainer`]) one at a time; its ridge chosen on the
//! held draws, it is stored and installed. Every pass is recorded with its
//! frame and share (`calibrate::reading::record`), so it is not run again
//! until the frame changes. The draws made show on the status
//! (`calibrate::reading::progress`).
//!
//! [`ConversationEngine::install_reading_cascade`]: candle_conversation::ConversationEngine::install_reading_cascade

use std::sync::Mutex as HostMutex;

use anyhow::Context;
use candle_conversation::members_frame_of;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::reading_adapter::runoff::cascade_train::RIDGES;
use candle_conversation::reading_adapter::runoff::{sealed_rows, CascadeTrainer, SealedRows};
use candle_conversation::reading_adapter::Draw;

use super::reading_pairs::{draw_request, needles, MAX_AFTER_TOKENS};
use super::sealed_fresh::SealedFreshReq;
use super::*;
use crate::calibrate::reading::phase::pass_may_go_now;
use crate::calibrate::reading::record::{self, hex};
use crate::calibrate::reading::{cascade_config, progress, FIT_DRAWS, HELD_DRAWS};
use crate::ingest_lease::{self, Share};

/// How long the task sleeps between looks at the record.
const RECHECK: Duration = Duration::from_secs(600);

/// The collection whose frame a cascade is fitted behind: the knowledge
/// base's files.
const FITTED_COLLECTION: &str = "files";

/// Whether the task has been started.
static STARTED: AtomicBool = AtomicBool::new(false);

/// The digest of the record installed in this member's scheduler, none with
/// none installed.
static INSTALLED: HostMutex<Option<u64>> = HostMutex::new(None);

/// Start the task, once, behind the load.
pub(super) fn run_reading_cascade(session: Arc<ZendSession>, state: Arc<InferenceState>) {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async move {
        loop {
            if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
                return;
            }
            let (s, st) = (Arc::clone(&session), Arc::clone(&state));
            match tokio::task::spawn_blocking(move || tend(&s, &st)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::warn!(
                    target: "zend::calibrate",
                    "the reading cascade: {e:#}",
                ),
                Err(e) => tracing::warn!(
                    target: "zend::calibrate",
                    "the reading cascade's pass panicked: {e}",
                ),
            }
            tokio::time::sleep(RECHECK).await;
        }
    });
}

/// What a cascade fitted here is fitted against: the model's trunk, and the
/// frame its knowledge base is addressed behind, when one is recorded.
fn fitted_against(state: &InferenceState) -> ([u8; 32], Option<ContentHash>) {
    let frame = members_frame_of(&state.engine.conversation().shared(), FITTED_COLLECTION);
    (state.engine.model_key().trunk, frame)
}

/// Whether a pass is owed behind `frame`: none has run behind it.
fn pass_owed(attempt: Option<(ContentHash, f64)>, frame: ContentHash) -> bool {
    attempt.is_none_or(|(at, _)| at != frame)
}

/// Install the stored cascade when it reads here, remove one that does not,
/// and fit one when none does and a pass is owed and may go.
fn tend(session: &ZendSession, state: &InferenceState) -> anyhow::Result<()> {
    let (trunk, frame) = fitted_against(state);
    let conversation = state.engine.conversation();
    let stored = record::stored(&conversation, &trunk).filter(|s| Some(s.frame) == frame);
    if let Some(stored) = stored {
        match install(state, Some(&stored)) {
            Ok(()) => return Ok(()),
            // A cascade this build cannot read is removed, and one it can is
            // fitted in its place.
            Err(e) => tracing::warn!(
                target: "zend::calibrate",
                "the stored reading cascade could not be installed: {e:#}",
            ),
        }
    }
    install(state, None)?;
    let Some(frame) = frame else {
        return Ok(());
    };
    if !pass_owed(record::attempted(&conversation, &trunk), frame) || !pass_may_go_now() {
        return Ok(());
    }
    fit(session, state, trunk, frame)
}

/// Install `stored`'s cascade, or with `None` remove the installed one;
/// nothing when the scheduler already holds it.
fn install(state: &InferenceState, stored: Option<&record::Stored>) -> anyhow::Result<()> {
    let mut installed = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    let want = stored.map(|s| s.digest);
    if *installed == want {
        return Ok(());
    }
    let map = stored.map(record::Stored::map).transpose()?;
    state.engine.install_reading_cascade(map.map(Arc::new))?;
    *installed = want;
    match stored {
        Some(s) => tracing::info!(
            target: "zend::calibrate",
            share = s.share,
            "the reading cascade is installed",
        ),
        None => tracing::info!(
            target: "zend::calibrate",
            "no reading cascade is installed: a reading slot's first KV layer reads as stored",
        ),
    }
    Ok(())
}

/// The progress shown while a pass runs, ended however it ends.
struct Showing;

impl Showing {
    fn began(total: usize) -> Self {
        progress::global().began(total as u64);
        Showing
    }
}

impl Drop for Showing {
    fn drop(&mut self) {
        progress::global().ended();
    }
}

/// One draw laid out on production's sealed turn and read off its sealed
/// slot.
fn draw_rows(session: &ZendSession, req: &SealedFreshReq) -> anyhow::Result<SealedRows> {
    let mut placed = req.after.clone();
    placed.extend(req.file.iter().cloned());
    session.restore_recorded_files(&placed)?;
    let half = session.sealed_half(&SealedFreshReq {
        n: 1,
        ..req.clone()
    })?;
    sealed_rows(half.engine(), half.dump(), half.layout())
}

/// A pass: the draws made and summed, the cascade solved, stored and
/// installed, and the pass recorded.
fn fit(
    session: &ZendSession,
    state: &InferenceState,
    trunk: [u8; 32],
    frame: ContentHash,
) -> anyhow::Result<()> {
    let _lease = match ingest_lease::share_reading_cascade(&hex(&trunk)) {
        Share::Mine(guard) => guard,
        Share::Left(_) => return Ok(()),
    };
    // Under the lease: another member may have passed since this one looked.
    let conversation = state.engine.conversation();
    if !pass_owed(record::attempted(&conversation, &trunk), frame) {
        return Ok(());
    }
    let files = session
        .recorded_files()
        .context("the model is not loaded")?;
    let pool = needles(&files);
    let wanted = FIT_DRAWS + HELD_DRAWS;
    if pool.len() < wanted {
        tracing::info!(
            target: "zend::calibrate",
            needles = pool.len(),
            wanted,
            "the reading cascade: the knowledge base holds too few files to fit it yet",
        );
        return Ok(());
    }
    // The draw is the trunk's own, so a pass run again draws the same draws.
    let mut draw = Draw::new(u64::from_le_bytes(trunk[..8].try_into()?));
    let picked = draw.sample(pool.len(), wanted);
    let draws: Vec<_> = picked
        .into_iter()
        .enumerate()
        .map(|(i, at)| {
            let (req, what) = draw_request(&mut draw, &files, pool[at], MAX_AFTER_TOKENS);
            (req, what, i < FIT_DRAWS)
        })
        .collect();
    tracing::info!(
        target: "zend::calibrate",
        fit = FIT_DRAWS,
        held = HELD_DRAWS,
        "the reading cascade: a pass",
    );
    let _showing = Showing::began(wanted);
    let mut trainer = CascadeTrainer::new(cascade_config(), 1, None)?;
    let mut failed = 0usize;
    for (req, what, fitted_on) in &draws {
        if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
            return Ok(());
        }
        match draw_rows(session, req).and_then(|rows| trainer.add(*fitted_on, rows)) {
            Ok(()) => {}
            Err(e) => {
                failed += 1;
                tracing::warn!(
                    target: "zend::calibrate",
                    what = %what,
                    "the reading cascade: a draw failed: {e:#}",
                );
            }
        }
        progress::global().drew();
    }
    let trained = trainer
        .finish(&RIDGES)
        .with_context(|| format!("{wanted} draws, {failed} failed"))?;
    record::note_attempt(&conversation, &trunk, frame, trained.held_share)?;
    record::store(
        &conversation,
        &trunk,
        frame,
        trained.held_share,
        wanted - failed,
        &trained.map,
    )?;
    tracing::info!(
        target: "zend::calibrate",
        share = trained.held_share,
        rows = trained.rows,
        failed,
        "the reading cascade is fitted and stored",
    );
    let stored = record::stored(&conversation, &trunk).context("the cascade just stored")?;
    install(state, Some(&stored))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pass is owed behind a frame none has run behind**, whatever its
    /// share was.
    #[test]
    fn a_pass_is_owed_behind_a_new_frame() {
        let a = ContentHash { lo: 1, hi: 2 };
        let b = ContentHash { lo: 1, hi: 3 };
        assert!(pass_owed(None, a));
        assert!(!pass_owed(Some((a, 0.05)), a));
        assert!(!pass_owed(Some((a, 0.61)), a));
        assert!(pass_owed(Some((a, 0.61)), b));
    }
}
