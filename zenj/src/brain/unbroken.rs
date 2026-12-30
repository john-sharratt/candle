//! Work that breaks is work that failed: the browser is held while a piece of
//! work goes on and given back when it answers, so one that panicked and
//! answered nothing would hold it for good.

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// What a panic said.
fn said(panic: &(dyn Any + Send)) -> &str {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    text.or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("it said nothing")
}

/// What `work` answers; its failure, saying so, when it panics.
pub fn unbroken<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    // What the work shared is behind locks taken again whatever became of
    // their holder, and the rest of it goes with the work.
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or_else(|p| Err(format!("ZenJ broke off, a fault of its own: {}", said(&*p))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A panic is an answer**: what it said, formatted or plain; work that
    /// ends is answered as it was.
    #[test]
    fn a_panic_is_a_failure_said() {
        assert_eq!(unbroken(|| Ok(7)), Ok(7));
        assert_eq!(unbroken::<u8>(|| Err("no".into())), Err("no".into()));
        assert_eq!(
            unbroken::<u8>(|| panic!("at {}", 5)),
            Err("ZenJ broke off, a fault of its own: at 5".into())
        );
        assert_eq!(
            unbroken::<u8>(|| panic!("plain")),
            Err("ZenJ broke off, a fault of its own: plain".into())
        );
    }
}
