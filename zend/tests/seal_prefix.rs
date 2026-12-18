//! The prompt every knowledge-base section is sealed behind, pinned.
//!
//! A file's sections are sealed behind the birth prefix up to the `files`
//! range (`candle_conversation::conversation::member_seal`): each ungated
//! section's tokens, each gated section's slot as one hole, each section
//! tree's default branch padded to its nodes' slots, and the ranges before
//! it. Their content address hashes all of it, so a change to any of these —
//! a default option's text, a trailing newline a `|+` scalar keeps, a gated
//! section split in two — gives every file of the knowledge base a new
//! address, and every member re-ingests it.
//!
//! The fingerprint below is what that prefix is built from. A member with a
//! recorded members frame addresses every file behind the frame, whatever the
//! prompt becomes; one without records the frame from this prefix. When it
//! changes before every member has recorded its frame, the change re-ingests
//! the knowledge base there: make it only deliberately, and update the pinned
//! digest in the same change.

use candle_conversation::models::Dialect;
use candle_conversation::projection::{Builder, SystemPromptItem};
use sha2::{Digest, Sha256};

const PROJECTION_YAML: &str = include_str!("../src/prompts/projection.yaml");

/// The collection whose members' prefix is pinned.
const FILES_COLLECTION: &str = "files";

fn production() -> Builder {
    Builder::from_yaml_with_vars_and_dialect(
        PROJECTION_YAML,
        &[("workspace", "test"), ("model", "test-model")],
        Some(&Dialect::chat_ml()),
    )
    .expect("projection.yaml must parse")
}

/// What the birth prefix ahead of the `files` collection is built from, one
/// line per item: an ungated section's text and slot, a gated one's slot, a
/// collection's range and lead, and each tree node's default text and slot.
fn birth_fingerprint(builder: &Builder) -> String {
    let mut out = String::new();
    for item in &builder.schema().system_prompt.items {
        match item {
            SystemPromptItem::Section(s) => match s.depends_on {
                None if !s.content.is_empty() => out.push_str(&format!(
                    "section {} {:?} {}\n",
                    s.name, s.content, s.min_tokens
                )),
                _ => out.push_str(&format!("hole {} {}\n", s.name, s.min_tokens)),
            },
            SystemPromptItem::Collection(c) => {
                if c.name == FILES_COLLECTION {
                    break;
                }
                let lead: Vec<&str> = c.lead.iter().map(|l| l.content.as_str()).collect();
                out.push_str(&format!(
                    "collection {} {:?} {:?} {:?}\n",
                    c.name, c.range, c.summary_range, lead
                ));
            }
            SystemPromptItem::SectionTree(tree) => {
                for node in &tree.nodes {
                    let chosen = node.dim.map_or(0, |d| tree.dims[d].default_option as usize);
                    let text = match (&node.collection, &node.glue) {
                        (None, None) => node.options.get(chosen).map_or("", |o| o.content.as_str()),
                        _ => "",
                    };
                    out.push_str(&format!(
                        "node {} {:?} {}\n",
                        node.name, text, node.min_tokens
                    ));
                }
            }
        }
    }
    out
}

/// **The prompt the knowledge base is sealed behind does not move while a
/// member may still record its frame from it.** A substrate records its
/// members frame (`candle_conversation::conversation::members_frame`) from
/// the prompt as it stands the first time a file is addressed; until every
/// member has, a change to this digest re-ingests every file there.
#[test]
fn the_knowledge_bases_seal_prefix_is_pinned() {
    let fingerprint = birth_fingerprint(&production());
    let digest = Sha256::digest(fingerprint.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hex, "6424cc49334056b9c5cf07297545a506ca7450210c4eba32564c74f8377c1b1a",
        "the knowledge base's seal prefix changed — a member that has not recorded its \
         members frame re-ingests every file:\n{fingerprint}"
    );
}
