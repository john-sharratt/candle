//! One path of the knowledge base worked on by one thread at a time: a pass
//! sealing it and writing its record, or a reseal retiring what it was sealed
//! as.
//!
//! A pass reads a file's records, seals it, and writes the record that names
//! the seal; a reseal reads the file's records, ends their members'
//! generations and retires them. Run together, the reseal ended the seal the
//! pass had just made and the pass recorded it after: a live record over
//! members that no longer stood. Each holds the path's claim from the records
//! it reads to the last it writes, so one follows the other whole.
//!
//! A claim is waited for at most as long as one file's seal. A thread holds one
//! at a time, so no two wait on each other.

use std::collections::HashSet;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// The paths claimed, and the wake of whoever waits for one.
static CLAIMED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static RELEASED: Condvar = Condvar::new();

fn claimed() -> MutexGuard<'static, Option<HashSet<String>>> {
    CLAIMED.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The claim on a path, released as it drops.
#[must_use = "the path is released as the claim drops"]
pub struct FileClaim(String);

/// Claim `path`, once whoever holds it lets it go.
pub fn claim(path: &str) -> FileClaim {
    let mut held = claimed();
    while !held
        .get_or_insert_with(HashSet::new)
        .insert(path.to_string())
    {
        held = RELEASED.wait(held).unwrap_or_else(PoisonError::into_inner);
    }
    FileClaim(path.to_string())
}

impl Drop for FileClaim {
    fn drop(&mut self) {
        if let Some(held) = claimed().as_mut() {
            held.remove(&self.0);
        }
        RELEASED.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{channel, RecvTimeoutError};
    use std::thread;
    use std::time::Duration;

    use super::*;

    /// **A path is claimed by one at a time, and another path is not waited
    /// for**: the second claim is had only once the first is dropped.
    #[test]
    fn a_path_is_claimed_by_one_at_a_time() {
        let first = claim("claim-test/a.rs");
        drop(claim("claim-test/b.rs"));
        let (tx, rx) = channel();
        let waiting = thread::spawn(move || {
            let _second = claim("claim-test/a.rs");
            tx.send(()).unwrap();
        });
        assert_eq!(
            rx.recv_timeout(Duration::from_millis(100)),
            Err(RecvTimeoutError::Timeout)
        );
        drop(first);
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Ok(()));
        waiting.join().unwrap();
    }
}
