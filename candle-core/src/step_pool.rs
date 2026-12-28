//! The threads the forward's own thread splits its host work over.
//!
//! **Never rayon's global pool.** A parallel iterator run from a thread outside a
//! pool is queued there and waited for, and a worker takes from that queue only
//! once it has nothing of its own left. Whatever else the process splits over the
//! global pool — two dozen conversations choosing their files at once — therefore
//! runs to its end first, and the card stands idle behind a copy of a few
//! megabytes: on BlackWorld (2026-12-28), 32 conversations opening together, one
//! gather of per-layer rows that takes 17 ms took 6.3 s, and two of the compaction's
//! holder sweeps took 1.7 and 2.5 s.
//!
//! So what the thread that runs forwards splits, it splits here ([`run`]), and
//! nothing that takes long belongs here: a background job on this pool is the same
//! queue again.

use std::sync::LazyLock;

use rayon::{ThreadPool, ThreadPoolBuilder};

/// The fewest threads the pool has.
const LEAST_THREADS: usize = 2;

/// Half the machine's logical processors: the work is copies and short searches,
/// which wait on memory that more threads do not make faster.
fn threads(processors: usize) -> usize {
    (processors / 2).max(LEAST_THREADS)
}

static POOL: LazyLock<ThreadPool> = LazyLock::new(|| {
    ThreadPoolBuilder::new()
        .num_threads(threads(num_cpus::get()))
        .thread_name(|i| format!("step-{i}"))
        .build()
        .expect("the threads a forward's host work is split over")
});

/// Run `work` with every parallel iterator in it split over the step's threads.
pub fn run<R: Send>(work: impl FnOnce() -> R + Send) -> R {
    POOL.install(work)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    use rayon::prelude::*;

    use super::*;

    #[test]
    fn half_the_processors_and_two_at_the_least() {
        assert_eq!([1, 4, 5, 32].map(threads), [2, 2, 2, 16]);
    }

    /// **A global pool with every worker taken holds nothing up here.** Each of its
    /// workers stands at a barrier until the sum has been answered.
    #[test]
    fn a_step_runs_while_the_global_pool_is_full() {
        let workers = rayon::current_num_threads();
        let taken = Arc::new(Barrier::new(workers + 1));
        let release = Arc::new(Barrier::new(workers + 1));
        for _ in 0..workers {
            let (taken, release) = (taken.clone(), release.clone());
            rayon::spawn(move || {
                taken.wait();
                release.wait();
            });
        }
        taken.wait();
        let (tx, rx) = channel();
        thread::spawn(move || {
            let sum: u64 = run(|| (0..10_000u64).into_par_iter().sum());
            tx.send(sum).expect("the test waits for it");
        });
        let sum = rx.recv_timeout(Duration::from_secs(20));
        release.wait();
        assert_eq!(sum, Ok(49_995_000));
    }
}
