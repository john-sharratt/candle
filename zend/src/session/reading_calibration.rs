//! The reading adapter's calibration pass and its install
//! (`docs/kv_reading_adapter.md` §8.1).
//!
//! **Every member installs the stored adapter.** One task looks at the record
//! `reading_adapter/<trunk>` at load and every [`RECHECK`] after: an adapter
//! fitted for this trunk behind the frame the knowledge base is addressed
//! behind is installed in the model ([`ConversationEngine::install_reading_adapter`]),
//! once a record; none, or one fitted behind another frame, is removed, and the
//! attention reads base V.
//!
//! **One member fits it**, under its lease (`ingest_lease::share_reading_adapter`),
//! once the question calibration has drained (`calibrate::reading::phase`) and
//! when no pass has run behind this frame: [`FIT_PAIRS`] pairs drawn and
//! [`HELD_OUT_PAIRS`] apart, as the fit binary draws them
//! (`session::reading_pairs`), [`FILES_IN_FLIGHT`] at once as the calibration
//! works its files; every head's class statistics summed pair by pair, the
//! class core solved at [`RANK`], and stored when its held-out share clears
//! [`SHARE_FLOOR`]. Every pass is recorded with its frame and share
//! (`calibrate::reading::record`), so a pass under the floor is not run again
//! until the frame changes. The pairs drawn show on the status
//! (`calibrate::reading::progress`).

use std::sync::atomic::AtomicUsize;
use std::sync::{Mutex as HostMutex, MutexGuard};

use anyhow::Context;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::reading_adapter::class_core::{pair_classes, CorePass, CLASSES};
use candle_conversation::reading_adapter::stored::hex;
use candle_conversation::reading_adapter::{Draw, Fitted, StoredAdapter};
use candle_conversation::KvSide;

use super::reading_pairs::{draw_request, needles, MAX_AFTER_TOKENS};
use super::*;
use crate::calibrate::reading::phase::pass_may_go_now;
use crate::calibrate::reading::{progress, record, FIT_PAIRS, HELD_OUT_PAIRS, RANK, SHARE_FLOOR};
use crate::calibrate::tuning::FILES_IN_FLIGHT;
use crate::ingest_lease::{self, Share};

/// How long the task sleeps between looks at the record.
const RECHECK: Duration = Duration::from_secs(600);

/// Whether the task has been started.
static STARTED: AtomicBool = AtomicBool::new(false);

/// The digest of the record installed in this member's model, none with none
/// installed.
static INSTALLED: HostMutex<Option<u64>> = HostMutex::new(None);

/// Start the task, once, behind the load.
pub(super) fn run_reading_adapter(session: Arc<ZendSession>, state: Arc<InferenceState>) {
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
                    "the reading adapter: {e:#}",
                ),
                Err(e) => tracing::warn!(
                    target: "zend::calibrate",
                    "the reading adapter's pass panicked: {e}",
                ),
            }
            tokio::time::sleep(RECHECK).await;
        }
    });
}

/// Whether `adapter` was fitted for `trunk` behind `frame`.
fn reads_here(adapter: &StoredAdapter, trunk: &[u8; 32], frame: Option<ContentHash>) -> bool {
    adapter.fitted.trunk == *trunk && frame == Some(adapter.fitted.frame)
}

/// Whether a pass is owed for `trunk` behind `frame`: none has run behind it.
fn pass_owed(attempt: Option<(ContentHash, f64)>, frame: ContentHash) -> bool {
    attempt.is_none_or(|(at, _)| at != frame)
}

/// Install the stored adapter when it reads here, remove one that does not,
/// and fit one when none does and a pass is owed and may go.
fn tend(session: &ZendSession, state: &InferenceState) -> anyhow::Result<()> {
    let Some((trunk, frame)) = session.fitted_against() else {
        return Ok(());
    };
    let conversation = state.engine.conversation();
    let stored =
        record::stored(&conversation, &trunk).filter(|(a, _)| reads_here(a, &trunk, frame));
    if let Some((adapter, digest)) = stored {
        match install(state, Some((&adapter, digest))) {
            Ok(()) => return Ok(()),
            // An adapter this model cannot read — another head shape — is
            // removed, and one it can read is fitted in its place.
            Err(e) => tracing::warn!(
                target: "zend::calibrate",
                "the stored reading adapter could not be installed: {e:#}",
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

/// Install `adapter` (its record's digest beside it), or with `None` remove
/// the installed one; nothing when the model already holds it.
fn install(state: &InferenceState, adapter: Option<(&StoredAdapter, u64)>) -> anyhow::Result<()> {
    let mut installed = INSTALLED.lock().unwrap_or_else(|e| e.into_inner());
    let want = adapter.map(|(_, digest)| digest);
    if *installed == want {
        return Ok(());
    }
    let host = adapter.map(|(a, _)| a.host()).transpose()?;
    state.engine.install_reading_adapter(host)?;
    *installed = want;
    match adapter {
        Some((a, _)) => tracing::info!(
            target: "zend::calibrate",
            share = a.fitted.share,
            pairs = a.fitted.pairs,
            layers = a.fitted.kv_layers,
            "the reading adapter is installed",
        ),
        None => tracing::info!(
            target: "zend::calibrate",
            "the reading adapter is removed: the attention reads base V",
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

/// A pass: the pairs drawn and summed, the class core solved, stored and
/// installed when it clears the floor, and recorded either way.
fn fit(
    session: &ZendSession,
    state: &InferenceState,
    trunk: [u8; 32],
    frame: ContentHash,
) -> anyhow::Result<()> {
    let _lease = match ingest_lease::share_reading_adapter(&hex(&trunk)) {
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
    let wanted = FIT_PAIRS + HELD_OUT_PAIRS;
    if pool.len() < wanted {
        tracing::info!(
            target: "zend::calibrate",
            needles = pool.len(),
            wanted,
            "the reading adapter: the knowledge base holds too few files to fit it yet",
        );
        return Ok(());
    }
    // The draw is the trunk's own, so a pass run again draws the same pairs.
    let mut draw = Draw::new(u64::from_le_bytes(trunk[..8].try_into()?));
    let picked = draw.sample(pool.len(), wanted);
    let draws: Vec<_> = picked
        .into_iter()
        .enumerate()
        .map(|(i, at)| {
            let (req, what) = draw_request(&mut draw, &files, pool[at], MAX_AFTER_TOKENS);
            (req, what, i >= FIT_PAIRS)
        })
        .collect();
    let width = FILES_IN_FLIGHT.count().clamp(1, wanted);
    tracing::info!(
        target: "zend::calibrate",
        pairs = FIT_PAIRS,
        held_out = HELD_OUT_PAIRS,
        width,
        "the reading adapter: a pass",
    );
    let _showing = Showing::began(wanted);
    let pass = HostMutex::new(CorePass::new());
    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..width {
            s.spawn(|| loop {
                if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
                    return;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((req, what, held_out)) = draws.get(i) else {
                    return;
                };
                let added = session.draw_pair(req, |pair| {
                    let classes = pair_classes(pair);
                    let layers = pair.matched.layers;
                    // Each layer read outside the pass's lock: only the sums
                    // are shared.
                    for layer in 0..layers {
                        let rows = pair.layer(layer, KvSide::V)?;
                        lock(&pass).add_layer(layers, layer, &rows, &classes, *held_out)?;
                    }
                    lock(&pass).count_pair(*held_out);
                    Ok(())
                });
                if let Err(e) = added {
                    failed.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        target: "zend::calibrate",
                        what = %what,
                        "the reading adapter: a pair failed: {e:#}",
                    );
                }
                progress::global().drew();
            });
        }
    });
    if crate::ingest_cancel::cancelled() || state.leaving.is_leaving() {
        return Ok(());
    }
    let pass = pass.into_inner().unwrap_or_else(|e| e.into_inner());
    let (fit_pairs, held_pairs) = pass.pairs();
    anyhow::ensure!(
        fit_pairs > 0 && held_pairs > 0,
        "{fit_pairs} fitting and {held_pairs} held-out pairs of {wanted} drawn ({} failed)",
        failed.into_inner()
    );
    let solved = pass.solve(RANK)?;
    record::note_attempt(&conversation, &trunk, frame, solved.share)?;
    if solved.share < SHARE_FLOOR {
        tracing::info!(
            target: "zend::calibrate",
            share = solved.share,
            floor = SHARE_FLOOR,
            pairs = solved.pairs,
            "the reading adapter explains too little held out: none stored, the attention \
             reads base V",
        );
        return Ok(());
    }
    let layout = solved
        .cores
        .first()
        .and_then(|l| l.first())
        .map(|c| c.layout)
        .context("a pass with no head")?;
    let fitted = Fitted {
        trunk,
        frame,
        rank: layout.r,
        classes: CLASSES,
        kv_layers: solved.cores.len(),
        n_kv_head: solved.cores[0].len(),
        head_dim: layout.d,
        share: solved.share,
        pairs: solved.pairs,
    };
    let adapter = StoredAdapter::from_cores(fitted, &solved.cores)?;
    record::store(&conversation, &adapter)?;
    tracing::info!(
        target: "zend::calibrate",
        share = solved.share,
        pairs = solved.pairs,
        "the reading adapter is fitted and stored",
    );
    install(state, Some((&adapter, record::digest(&adapter.to_json()?))))
}

fn lock(pass: &HostMutex<CorePass>) -> MutexGuard<'_, CorePass> {
    pass.lock().unwrap_or_else(|e| e.into_inner())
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
        assert!(!pass_owed(Some((a, 0.31)), a));
        assert!(pass_owed(Some((a, 0.31)), b));
    }
}
