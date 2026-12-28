//! The accumulator the hot path records into.
//!
//! Separate from a caller-owned [`ProfileAccumulator`] because the spans are
//! scattered through code that has no profiler to thread through it.
//!
//! **Per-thread storage, process-wide readout.** The record path touches only
//! this thread's accumulator, so the hot path never contends: a wave engine
//! records from the scheduler thread while the persistence thread records its
//! own drain, and neither waits on the other. The readout
//! ([`pipeline_snapshot_and_reset`]) aggregates every thread's table, which is
//! what lets a daemon expose the totals over an API from a request handler that
//! is not the thread that produced them — the first thing a thread-local-only
//! readout gets wrong, because it answers "empty" rather than "not mine".
//!
//! A thread that exits merges its totals into a retired table rather than
//! dropping them, so work done on a short-lived pool thread is still counted.

#[cfg(feature = "profile")]
use super::accumulator::ProfileAccumulator;
use super::accumulator::ProfileSnapshot;
use super::mark::ProfileMark;

#[cfg(feature = "profile")]
mod store {
    use super::ProfileAccumulator;
    use std::sync::{Arc, Mutex, OnceLock, Weak};

    type Shared = Arc<Mutex<ProfileAccumulator>>;

    /// Every live thread's accumulator, weakly held so a thread that exits is
    /// pruned rather than leaked.
    fn live() -> &'static Mutex<Vec<Weak<Mutex<ProfileAccumulator>>>> {
        static LIVE: OnceLock<Mutex<Vec<Weak<Mutex<ProfileAccumulator>>>>> = OnceLock::new();
        LIVE.get_or_init(|| Mutex::new(Vec::new()))
    }

    /// Totals inherited from threads that have exited.
    fn retired() -> &'static Mutex<ProfileAccumulator> {
        static RETIRED: OnceLock<Mutex<ProfileAccumulator>> = OnceLock::new();
        RETIRED.get_or_init(|| Mutex::new(ProfileAccumulator::new()))
    }

    /// Holds one thread's accumulator and, on thread exit, folds whatever it
    /// still holds into [`retired`] so the work is not silently uncounted.
    struct Handle(Shared);

    impl Drop for Handle {
        fn drop(&mut self) {
            let Ok(mine) = self.0.lock() else { return };
            if let Ok(mut r) = retired().lock() {
                r.merge(&mine);
            }
        }
    }

    thread_local! {
        static LOCAL: Handle = {
            let acc: Shared = Arc::new(Mutex::new(ProfileAccumulator::new()));
            if let Ok(mut l) = live().lock() {
                l.push(Arc::downgrade(&acc));
            }
            Handle(acc)
        };
    }

    /// Run `f` against this thread's accumulator. Uncontended by construction —
    /// only this thread writes here, and the readout's brief lock is the sole
    /// other visitor.
    #[inline]
    pub(super) fn with_local<R>(f: impl FnOnce(&mut ProfileAccumulator) -> R) -> Option<R> {
        LOCAL
            .try_with(|h| h.0.lock().ok().map(|mut a| f(&mut a)))
            .ok()
            .flatten()
    }

    /// Snapshot and clear every thread's table plus the retired one, merged.
    pub(super) fn snapshot_and_reset_all() -> super::ProfileSnapshot {
        collect_all(true)
    }

    /// Read every thread's accumulator **without** clearing it.
    pub(super) fn snapshot_all() -> super::ProfileSnapshot {
        collect_all(false)
    }

    fn collect_all(reset: bool) -> super::ProfileSnapshot {
        let mut out = super::ProfileSnapshot::default();
        if let Ok(mut r) = retired().lock() {
            out.merge(&r.snapshot());
            if reset {
                r.reset();
            }
        }
        let Ok(mut l) = live().lock() else { return out };
        // Prune threads that have gone while collecting from those that remain.
        l.retain(|w| match w.upgrade() {
            Some(acc) => {
                if let Ok(mut a) = acc.lock() {
                    out.merge(&a.snapshot());
                    if reset {
                        a.reset();
                    }
                }
                true
            }
            None => false,
        });
        out
    }
}

/// A single span this long is named in the log as it ends.
#[cfg(feature = "profile")]
const LONG_SPAN: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether one run of a span is worth a line of its own. A duration that sums
/// several runs (`count` above one) says nothing about any of them.
#[cfg(feature = "profile")]
fn is_long(elapsed: std::time::Duration, count: u64) -> bool {
    count == 1 && elapsed >= LONG_SPAN
}

/// Name a long span and the thread it held.
///
/// **A table of sums hides the one that matters.** A forward that stands still for
/// seven seconds among eight hundred of a tenth reads as an average nobody
/// questions. Spans nest, so the innermost name logged at one moment is where the
/// time went.
#[cfg(feature = "profile")]
#[cold]
fn report_long(name: &'static str, elapsed: std::time::Duration) {
    let thread = std::thread::current();
    tracing::warn!(
        target: "candle_transformers::profile",
        span = name,
        ms = elapsed.as_millis() as u64,
        thread = thread.name().unwrap_or("unnamed"),
        "a span ran long"
    );
}

/// Record elapsed time for a pipeline span.
#[cfg(feature = "profile")]
#[inline(always)]
pub fn pipeline_record(name: &'static str, start: ProfileMark) {
    pipeline_record_duration(name, start.elapsed(), 1);
}

/// Record an already measured duration for a pipeline span.
#[cfg(feature = "profile")]
#[inline(always)]
pub fn pipeline_record_duration(name: &'static str, elapsed: std::time::Duration, count: u64) {
    if is_long(elapsed, count) {
        report_long(name, elapsed);
    }
    store::with_local(|a| a.record_duration(name, elapsed, count));
}

/// No-op when profiling is disabled.
#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn pipeline_record(_name: &'static str, _start: ProfileMark) {}

/// No-op when profiling is disabled.
#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn pipeline_record_duration(_name: &'static str, _elapsed: std::time::Duration, _count: u64) {}

/// Snapshot and reset the pipeline profiler across **every** thread.
///
/// Snapshot-and-reset in one call is deliberate: it makes two consecutive
/// readings a well-defined interval, so a caller can bracket exactly the window
/// it cares about — the seconds a rate collapsed, rather than an average since
/// process start that buries it.
#[cfg(feature = "profile")]
pub fn pipeline_snapshot_and_reset() -> ProfileSnapshot {
    store::snapshot_and_reset_all()
}

/// Returns empty snapshot when profiling is disabled.
#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn pipeline_snapshot_and_reset() -> ProfileSnapshot {
    ProfileSnapshot::default()
}

/// Read the pipeline profiler across every thread **without clearing it**.
///
/// For a caller that wants one stage's breakdown out of a longer run: take this
/// before and after, and subtract. [`pipeline_snapshot_and_reset`] would give the
/// same interval but destroy every *other* span in the process — which is what a
/// gap-fill's op breakdown was doing to the whole engine table, leaving it
/// covering only the window since the last gap-fill rather than the run.
#[cfg(feature = "profile")]
pub fn pipeline_snapshot() -> ProfileSnapshot {
    store::snapshot_all()
}

/// Returns empty snapshot when profiling is disabled.
#[cfg(not(feature = "profile"))]
#[inline(always)]
pub fn pipeline_snapshot() -> ProfileSnapshot {
    ProfileSnapshot::default()
}

#[cfg(all(test, feature = "profile"))]
mod tests {
    use super::is_long;
    use std::time::Duration;

    /// One run of a second is long; a sum of runs never is.
    #[test]
    fn one_run_of_a_second_is_long() {
        assert!(is_long(Duration::from_millis(1_000), 1));
        assert!(!is_long(Duration::from_millis(999), 1));
        assert!(!is_long(Duration::from_secs(60), 2));
    }
}
