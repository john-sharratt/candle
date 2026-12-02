//! The daemon's single background ingest worker — the ONLY thing that runs
//! an ingest pass after startup.
//!
//! Several things ask for a pass — startup, a record branch moving in the log
//! (`crate::substrate_git`), a tool round that published a branch — and any
//! of them can ask while another pass runs. `repo_scan`'s process-global
//! pricing statics (`SCAN_KV_BASELINE` / `SCAN_LIVE_CONVS`, re-anchored once
//! per pool call on the assumption that the call is one fresh,
//! non-overlapping pass) and `ingest_report`'s last-write-wins publish are
//! both sound only when passes never overlap. Serialising every pass behind
//! one worker task is what makes that true.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Notify;
use tokio::task::JoinHandle;

/// Raised by every request for a pass, lowered as a pass begins: a request
/// that arrived while one runs. The layers built on others read it between
/// units ([`preempted`]) and stop, so the pass ends and the next one starts
/// from the bottom — a moved branch is read into the layers that read the
/// branches before any layer above them reads another unit.
static PREEMPT: AtomicBool = AtomicBool::new(false);

/// Raised once the process's first pass is done: until then the backlog is
/// empty only because nothing has been counted yet, and the memory is not
/// settled (`crate::settled`).
static FIRST_PASS_DONE: AtomicBool = AtomicBool::new(false);

/// Whether the process's first ingest pass has finished.
pub fn first_pass_done() -> bool {
    FIRST_PASS_DONE.load(Ordering::SeqCst)
}

/// Ask for a pass through `wake`: what every caller holding the worker's
/// `Notify` calls, so a pass in flight learns it is wanted again.
pub fn request(wake: &Notify) {
    PREEMPT.store(true, Ordering::SeqCst);
    wake.notify_one();
}

/// Whether a pass was asked for since this one began.
pub fn preempted() -> bool {
    PREEMPT.load(Ordering::SeqCst)
}

/// How long after a pass that left calibrations owed the next is asked for.
pub const OWED_RETRY_AFTER: Duration = Duration::from_secs(60);

/// Wake the worker through `wake` once `after` has passed — a wake, not a
/// request, so a pass in flight then is not stopped for it.
///
/// **What a pass left owed is taken up again without a branch move.** A
/// calibration pass runs only after an ingest pass, and an ingest pass only
/// when something asks for one; a section whose draft fell short was owed until
/// the next commit, and the memory stayed unsettled that long (BlackWorld,
/// 2026-12-01: 10 owed for over half an hour on a quiet repository). Each retry
/// counts against the section, which is owed no more once its tries run out,
/// so the retries end.
pub fn wake_after(wake: Arc<Notify>, after: Duration) {
    let spawned = std::thread::Builder::new()
        .name("zend-ingest-retry".into())
        .spawn(move || {
            std::thread::sleep(after);
            if !crate::ingest_cancel::cancelled() {
                wake.notify_one();
            }
        });
    if let Err(e) = spawned {
        tracing::warn!("ingest worker: the owed retry was not scheduled (no thread): {e}");
    }
}

/// A running ingest worker. Dropping this without calling [`stop`](Self::stop)
/// leaves the task running detached — always call `stop` during shutdown.
pub struct IngestWorker {
    wake: Arc<Notify>,
    stop: Arc<AtomicBool>,
    task: JoinHandle<()>,
}

/// Spawn the worker on the ambient Tokio runtime. It sleeps until woken, then
/// runs one `pass()`, which answers whether it changed a layer.
///
/// `wake` is supplied by the caller (rather than returned only on
/// [`IngestWorker`]) so the origin watchers and the session can each hold a
/// clone and wake the worker without reaching back through it.
/// `tokio::sync::Notify::notify_one` stores one permit when nothing is
/// waiting, so a wake that lands before the worker's first `.await`, or while
/// a pass is already running, is coalesced rather than lost.
///
/// `pass` is blocking (git reads, worker-pool spin-up, GPU prefill/decode), so
/// it runs on `spawn_blocking` rather than the async task itself.
pub fn spawn(
    wake: Arc<Notify>,
    pass: Arc<dyn Fn() -> bool + Send + Sync + 'static>,
) -> IngestWorker {
    let stop = Arc::new(AtomicBool::new(false));
    let wake_loop = Arc::clone(&wake);
    let stop_loop = Arc::clone(&stop);
    let task = tokio::spawn(async move {
        loop {
            wake_loop.notified().await;
            if stop_loop.load(Ordering::Relaxed) || crate::ingest_cancel::cancelled() {
                break;
            }
            PREEMPT.store(false, Ordering::SeqCst);
            let started = std::time::Instant::now();
            let p = Arc::clone(&pass);
            let changed = match tokio::task::spawn_blocking(move || p()).await {
                Ok(changed) => changed,
                Err(_) => {
                    tracing::error!("ingest worker: pass panicked");
                    false
                }
            };
            tracing::info!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                changed,
                "ingest worker: pass complete",
            );
            FIRST_PASS_DONE.store(true, Ordering::SeqCst);
        }
    });
    IngestWorker { wake, stop, task }
}

impl IngestWorker {
    /// Ask for a pass. Cheap and synchronous — callable from anywhere,
    /// including a blocking-pool callback.
    pub fn wake(&self) {
        request(&self.wake);
    }

    /// Stop after the in-flight pass reaches its next unit boundary, and join.
    ///
    /// Never `abort()`: Tokio cannot cancel the `spawn_blocking` closure a
    /// pass runs on, so aborting would return here while a pool is still
    /// minting conversations and writing turns — breaking the daemon
    /// shutdown's "the drain runs on the loader thread OR here, never both"
    /// invariant. The pools already stop cooperatively at a unit boundary on
    /// `crate::ingest_cancel::cancelled()` (the caller is expected to
    /// have raised that before calling `stop`), which is what bounds this
    /// await.
    pub async fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        self.wake.notify_one();
        if self.task.await.is_err() {
            tracing::warn!("ingest worker: task panicked during shutdown");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A wake after a delay arrives then, not before.**
    #[test]
    fn a_wake_after_arrives_once_the_delay_has_passed() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        rt.block_on(async {
            let wake = Arc::new(Notify::new());
            let started = std::time::Instant::now();
            wake_after(Arc::clone(&wake), Duration::from_millis(50));
            wake.notified().await;
            assert!(started.elapsed() >= Duration::from_millis(50));
        });
    }
}
