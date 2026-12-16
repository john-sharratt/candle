//! What the assistant may spend (`docs/gateway_deception.md` §10): at most
//! [`AT_ONCE`] turns decoding at once and [`PER_DAY`] in a UTC day, across
//! every attacker. A turn holds its place in the first until it is answered.

use std::sync::{Arc, Mutex};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// The most turns decoding at once.
pub const AT_ONCE: usize = 2;
/// The most turns in a UTC day.
pub const PER_DAY: u32 = 40;

/// Why a turn may not be taken now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refused {
    /// [`AT_ONCE`] are decoding.
    Busy,
    /// The day's [`PER_DAY`] are spent.
    Spent,
}

/// A turn's place among the [`AT_ONCE`], given back when it drops.
pub struct Turn {
    _permit: OwnedSemaphorePermit,
}

pub struct Budget {
    running: Arc<Semaphore>,
    /// The day counted, and the turns taken in it.
    day: Mutex<(u64, u32)>,
}

impl Default for Budget {
    fn default() -> Self {
        Budget {
            running: Arc::new(Semaphore::new(AT_ONCE)),
            day: Mutex::new((0, 0)),
        }
    }
}

impl Budget {
    /// A turn on `day` (days since the epoch), or why not.
    pub fn take(&self, day: u64) -> Result<Turn, Refused> {
        let mut counted = self.day.lock().unwrap_or_else(|e| e.into_inner());
        if counted.0 != day {
            *counted = (day, 0);
        }
        if counted.1 >= PER_DAY {
            return Err(Refused::Spent);
        }
        let permit = Arc::clone(&self.running)
            .try_acquire_owned()
            .map_err(|_| Refused::Busy)?;
        counted.1 += 1;
        Ok(Turn { _permit: permit })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Two at once; a third is busy until one is answered.**
    #[test]
    fn two_decode_at_once() {
        let b = Budget::default();
        let one = b.take(7).unwrap();
        let _two = b.take(7).unwrap();
        assert!(matches!(b.take(7), Err(Refused::Busy)));
        drop(one);
        assert!(b.take(7).is_ok());
    }

    /// **Forty a day, and a new day starts again.** A busy refusal spends
    /// nothing.
    #[test]
    fn forty_a_day() {
        let b = Budget::default();
        for _ in 0..PER_DAY {
            drop(b.take(7).unwrap());
        }
        assert!(matches!(b.take(7), Err(Refused::Spent)));
        assert!(b.take(8).is_ok());
        let b = Budget::default();
        let _held: Vec<Turn> = (0..AT_ONCE).map(|_| b.take(7).unwrap()).collect();
        assert!(matches!(b.take(7), Err(Refused::Busy)));
        assert_eq!(b.day.lock().unwrap().1, AT_ONCE as u32);
    }
}
