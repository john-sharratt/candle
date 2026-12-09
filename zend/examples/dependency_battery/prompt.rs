//! What each arm's question is asked as. The memory arms and A0/A1 ask the
//! question alone: their turns run with no tools, so there is nothing to
//! instruct, and selection reads the question as it is written. R1 and P1
//! carry the files their retrieval packed ahead of the question and are told
//! to answer from them; T1 is told to read the repository with its tools.

use crate::arms::Arm;

/// R1's instruction, after the files its retrieval packed.
pub const RETRIEVED_PREFIX: &str = "Answer from the files above and what you know of the \
     repository — call no tool. If you do not know, say so.";

/// T1's instruction.
pub const TOOLS_PREFIX: &str = "Use the tools to read the repository as needed, then answer. \
     If you cannot find it, say so.";

/// `question` as `arm` asks it, R1's after `files`, its packed files block.
pub fn prompt(arm: Arm, question: &str, files: &str) -> String {
    match arm {
        Arm::R1 | Arm::P1 => format!("{files}{RETRIEVED_PREFIX}\n\n{question}"),
        Arm::T1 => format!("{TOOLS_PREFIX}\n\n{question}"),
        _ => question.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The memory arms ask the question alone**; R1 carries files and its
    /// instruction, T1 its instruction.
    #[test]
    fn each_arm_asks_under_its_instruction() {
        let files = "=== a.rs ===\nfn x() {}\n\n";
        assert_eq!(prompt(Arm::C1, "Where?", files), "Where?");
        assert_eq!(prompt(Arm::A1, "Where?", files), "Where?");
        assert_eq!(
            prompt(Arm::R1, "Where?", files),
            "=== a.rs ===\nfn x() {}\n\nAnswer from the files above and what you know of the \
             repository — call no tool. If you do not know, say so.\n\nWhere?"
        );
        assert_eq!(
            prompt(Arm::T1, "Where?", files),
            "Use the tools to read the repository as needed, then answer. If you cannot find \
             it, say so.\n\nWhere?"
        );
    }
}
