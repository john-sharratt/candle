//! What each arm's question is asked as. The memory arms and A0/A1 ask the
//! question alone: their turns run with no tools, so there is nothing to
//! instruct, and selection reads the question as it is written. R1, R2 and P1
//! carry the files their retrieval packed ahead of the question and, as the
//! memory arms, no instruction: told to answer from its files or say it does
//! not know, one side was coached where the other was not. T1 is told to read
//! the repository with its tools as it needs to, and CT1 is told the same.

use crate::arms::Arm;

/// T1's and CT1's instruction.
pub const TOOLS_PREFIX: &str = "Use the tools to read the repository as needed, then answer. \
     If you cannot find it, say so.";

/// `question` as `arm` asks it, R1's after `files`, its packed files block.
pub fn prompt(arm: Arm, question: &str, files: &str) -> String {
    match arm {
        Arm::R1 | Arm::R2 | Arm::P1 => format!("{files}{question}"),
        Arm::T1 | Arm::CT1 => format!("{TOOLS_PREFIX}\n\n{question}"),
        _ => question.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The memory arms ask the question alone**; R1 carries its files
    /// ahead of it, T1 an instruction.
    #[test]
    fn each_arm_asks_under_its_instruction() {
        let files = "=== a.rs ===\nfn x() {}\n\n";
        assert_eq!(prompt(Arm::C1, "Where?", files), "Where?");
        assert_eq!(prompt(Arm::A1, "Where?", files), "Where?");
        assert_eq!(
            prompt(Arm::R1, "Where?", files),
            "=== a.rs ===\nfn x() {}\n\nWhere?"
        );
        assert_eq!(
            prompt(Arm::R2, "Where?", files),
            prompt(Arm::R1, "Where?", files),
            "R2 asks as R1 does: only how much its files block holds differs"
        );
        assert_eq!(
            prompt(Arm::T1, "Where?", files),
            "Use the tools to read the repository as needed, then answer. If you cannot find \
             it, say so.\n\nWhere?"
        );
        assert_eq!(
            prompt(Arm::CT1, "Where?", files),
            prompt(Arm::T1, "Where?", files),
            "CT1 asks as T1 does: only the memory differs"
        );
    }
}
