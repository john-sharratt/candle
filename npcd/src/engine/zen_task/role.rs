//! The roles a mission's task may run as (`docs/drone_hall.md` §4, §7): what a
//! routine's `task:` names, and the acts a mission that runs one lends its
//! carrier.
//!
//! The role is zend's `repo_task_start` `role`, and zend decides from it what
//! the task may change and where. npcd asks for one only through a routine, so
//! the grammar offers no role a caller should not have.

/// Every role a routine's task may name.
pub const ROLES: &[&str] = &["researcher", "coder", "guide-keeper", "journal-keeper"];

/// The role a research task — one a carrier starts to answer what its task
/// asks — always runs as: it changes nothing.
pub const RESEARCHER: &str = "researcher";

/// What a mission that runs a task lends its carrier, wherever it stands: the
/// acts that answer and steer its task, and research.
pub const RUN_GRANTS: &[&str] = &["task_reply", "task_nudge", "research"];

/// Whether `role` is one a routine's task may name.
pub fn is_role(role: &str) -> bool {
    ROLES.contains(&role)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A routine names one of four roles**, and research runs as the one
    /// that changes nothing.
    #[test]
    fn a_routine_names_one_of_the_roles() {
        assert!(ROLES.iter().all(|r| is_role(r)));
        assert!(!is_role("reviewer"), "a reviewer is a task's own to start");
        assert!(!is_role("admin"));
        assert!(is_role(RESEARCHER));
    }
}
