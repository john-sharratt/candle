//! Where a section restored from the log spends its time on the scheduler:
//! resolving its chunks' cold references, reading its index page, and
//! installing it in the substrate.

use std::time::Duration;

/// A batch of restores' time, by part.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct RestoreSplit {
    pub(super) refs: Duration,
    pub(super) page: Duration,
    pub(super) install: Duration,
}

impl RestoreSplit {
    /// `refs_ms=… page_ms=… install_ms=…`.
    pub(super) fn line(&self) -> String {
        format!(
            "refs_ms={} page_ms={} install_ms={}",
            self.refs.as_millis(),
            self.page.as_millis(),
            self.install.as_millis()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_part_reads_in_milliseconds() {
        let split = RestoreSplit {
            refs: Duration::from_micros(2_500),
            page: Duration::from_millis(40),
            install: Duration::from_millis(7),
        };
        assert_eq!(split.line(), "refs_ms=2 page_ms=40 install_ms=7");
    }
}
