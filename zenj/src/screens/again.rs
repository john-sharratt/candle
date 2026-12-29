//! When the screens are opened again after a fault: soon after one that comes
//! alone, and further apart while each opening fails in its turn.

use std::time::{Duration, Instant};

const SOON: Duration = Duration::from_secs(2);
const LONGEST: Duration = Duration::from_secs(30);
/// Open this long, and a fault is one that comes alone.
const HELD: Duration = Duration::from_secs(60);

pub struct Again {
    opened: Instant,
    wait: Duration,
    due: Option<Instant>,
}

impl Again {
    pub fn new(now: Instant) -> Again {
        Again {
            opened: now,
            wait: SOON,
            due: None,
        }
    }

    /// The screens are gone: how long until they are opened again.
    pub fn fault(&mut self, now: Instant) -> Duration {
        if now.duration_since(self.opened) >= HELD {
            self.wait = SOON;
        }
        let wait = self.wait;
        self.wait = (wait * 2).min(LONGEST);
        self.due = Some(now + wait);
        wait
    }

    /// When they are to be opened, while they are not.
    pub fn due(&self) -> Option<Instant> {
        self.due
    }

    /// They are being opened.
    pub fn opening(&mut self, now: Instant) {
        (self.opened, self.due) = (now, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A fault that comes alone is mended in two seconds, and one after
    /// another further apart**, never more than half a minute.
    #[test]
    fn it_waits_longer_while_opening_fails() {
        let mut at = Instant::now();
        let mut again = Again::new(at);
        assert_eq!(again.due(), None);
        for s in [2, 4, 8, 16, 30, 30] {
            let wait = again.fault(at);
            assert_eq!(wait.as_secs(), s);
            assert_eq!(again.due(), Some(at + wait));
            at += wait;
            again.opening(at);
            assert_eq!(again.due(), None);
        }
        at += HELD;
        assert_eq!(again.fault(at).as_secs(), 2);
    }
}
