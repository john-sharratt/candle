//! The published conversions of one file that are one model to a substrate.
//!
//! A release is published at several widths, each its own file with its own
//! SHA-256, and a card may run a wider one than the conversion a substrate was
//! first written under. The weights are the same release's, rounded less, so
//! its K/V, signatures and index pages are read as the first conversion's are,
//! as a substrate written under one Flash-Next expert width is read under
//! another (`docs/shared_model_host.md` §4.1).
//!
//! **Named file by file, by content.** Nothing is inferred from a name or a
//! repository: a conversion is one of these exact files, and any other file —
//! another tune, a re-upload under the same name — is another model.
//!
//! The first conversion of each group is what every one of them is known by: its
//! SHA-256 in the weights and trunk digests ([`super::WeightFiles`]), and its
//! file name where a prompt names the model ([`release_file`]). A prompt is the
//! front of every sealed section's prefix, so a name that moved with the width
//! would seal the whole knowledge base again.

/// One published file.
struct Conversion {
    file: &'static str,
    /// Lowercase hex SHA-256 of the whole file.
    sha256: &'static str,
}

/// The conversions of one file of a release, the one it is known by first.
type Group = &'static [Conversion];

/// `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`, the trunk.
const QWEN4_35B_TRUNK: Group = &[
    Conversion {
        file: "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        sha256: "15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05",
    },
    Conversion {
        file: "Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        sha256: "5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f",
    },
];

/// The same repository's draft head.
const QWEN4_35B_DRAFT_HEAD: Group = &[
    Conversion {
        file: "mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        sha256: "81a51bab19ea053589b42350408b6b0d8248fb49ee410c2f8d028791db90a780",
    },
    Conversion {
        file: "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf",
        sha256: "44d2cfd56bbfc06edadb1252c1cac610a91fd341d169e42ee2e3b831b3d599c3",
    },
];

/// `mradermacher/Qwen4-35B-A3B-StyleTune-GGUF`, read for its LM head.
const QWEN4_35B_STYLETUNE: Group = &[
    Conversion {
        file: "Qwen4-35B-A3B-StyleTune.Q4_K_M.gguf",
        sha256: "466989f2b687903e2220b1df43beb188091c5fd135ff067e2fe1b1f84571900b",
    },
    Conversion {
        file: "Qwen4-35B-A3B-StyleTune.Q8_0.gguf",
        sha256: "2a3194e54ccf9e352656d1716f3f9d3a94a1112f039460d154c8f88d79cf5851",
    },
];

const GROUPS: &[Group] = &[QWEN4_35B_TRUNK, QWEN4_35B_DRAFT_HEAD, QWEN4_35B_STYLETUNE];

/// The first conversion of the group `is` finds a member of.
fn first_of(is: impl Fn(&Conversion) -> bool) -> Option<&'static Conversion> {
    GROUPS.iter().find(|g| g.iter().any(&is)).map(|g| &g[0])
}

/// The SHA-256 a source of `sha256` is known by in a digest: its group's first
/// conversion's, or its own.
pub(super) fn known_sha256(sha256: &str) -> &str {
    first_of(|c| c.sha256 == sha256).map_or(sha256, |c| c.sha256)
}

/// The file name a prompt names the model of `file` by: its group's first
/// conversion's, or its own.
pub fn release_file(file: &str) -> &str {
    first_of(|c| c.file == file).map_or(file, |c| c.file)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn a_conversion_is_known_by_its_groups_first() {
        let trunk = QWEN4_35B_TRUNK;
        assert_eq!(known_sha256(trunk[1].sha256), trunk[0].sha256);
        assert_eq!(known_sha256(trunk[0].sha256), trunk[0].sha256);
        assert_eq!(
            release_file("Qwen4-35B-A3B-Uncensored-Q8_0.gguf"),
            "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
        );
    }

    /// A file in no group is itself, however like a member it is named.
    #[test]
    fn any_other_file_is_itself() {
        let other = "ab".repeat(32);
        assert_eq!(known_sha256(&other), other);
        for file in [
            "Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
            "Qwen3.8-Flash-Next.gguf",
        ] {
            assert_eq!(release_file(file), file);
        }
    }

    /// Every digest is a whole SHA-256 in lowercase hex, and no file is in two
    /// groups.
    #[test]
    fn the_groups_are_well_formed_and_disjoint() {
        let all: Vec<&Conversion> = GROUPS.iter().flat_map(|g| g.iter()).collect();
        for c in &all {
            assert_eq!(c.sha256.len(), 64, "{}", c.file);
            assert!(
                c.sha256
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "{}",
                c.file
            );
        }
        let shas: HashSet<&str> = all.iter().map(|c| c.sha256).collect();
        let files: HashSet<&str> = all.iter().map(|c| c.file).collect();
        assert_eq!((shas.len(), files.len()), (all.len(), all.len()));
    }
}
