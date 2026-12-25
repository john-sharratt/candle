//! A file's members sealed again, for sealed-fresh's `reseal` arm
//! (`session/sealed_fresh.rs`), under a probe version of its record — same
//! text, same sections, same policies — in one of two contexts:
//!
//! - **behind the prompt** ([`reseal_behind`]): a knowledge-base member is
//!   sealed behind the birth prefix up to `files_open`, which leaves the tool
//!   catalog's members out, and the prompt that reads it places them ahead of
//!   it; sealed again behind the sections the prompt places before the file,
//!   the member's K/V is computed in the context it is read in;
//! - **as the ingest seals it now** ([`reseal_led`]): behind the collection's
//!   prefix, the collection's lead and the file's listings as this process
//!   holds them (`files::lead`), each member behind the ones before it.
//!   A member's address leaves its lead out (`MembersPrefix::addressed`), so a
//!   stored member is restored whatever lead it was first sealed behind; this
//!   arm prefills, never restores, and tells a stored member's K/V from the
//!   K/V the ingest's seal computes today.

use std::slice;

use anyhow::Context;
use candle_conversation::files::names::chunk_name;
use candle_conversation::files::{files_owner, ChunkRecord, FileRecord, MemberRef};
use candle_conversation::projection::{Conversation, PrefixItem, SectionId};
use candle_conversation::{MemberSpec, MembersPrefix, SealAs, SealedMember, Sequence};

use crate::files::lead::lead_of;
use crate::files::{records, FILES_COLLECTION};

/// The blob a probe record of `blob` is named under.
pub fn probe_blob(blob: &str) -> String {
    format!("{blob}~probe")
}

/// The blob a probe of `blob` sealed under `kind` is named under.
fn probe_blob_as(blob: &str, kind: SealAs) -> String {
    match kind {
        SealAs::Member => probe_blob(blob),
        SealAs::Boundary => format!("{}~q8", probe_blob(blob)),
    }
}

/// `record`'s members as a probe's specs: each named under `blob`, its text
/// from `texts`.
fn probe_specs(record: &FileRecord, blob: &str, texts: &[String]) -> Vec<MemberSpec> {
    record
        .chunks
        .iter()
        .zip(texts)
        .map(|(c, text)| MemberSpec {
            name: chunk_name(&record.path, blob, c.lines),
            content: text.clone(),
        })
        .collect()
}

/// The probe record of `record` whose members, named under `blob`, are
/// `sealed`; written into the substrate.
fn put_probe(
    conversation: &Conversation,
    record: &FileRecord,
    blob: String,
    sealed: &[SealedMember],
) -> anyhow::Result<FileRecord> {
    let probe = FileRecord {
        content_key: format!("{}~{blob}", record.content_key),
        blob,
        chunks: record
            .chunks
            .iter()
            .zip(sealed)
            .map(|(c, m)| ChunkRecord {
                lines: c.lines,
                member: MemberRef {
                    address: m.address,
                    tokens: m.tokens as u32,
                },
            })
            .collect(),
        ..record.clone()
    };
    records::put(conversation, &probe)?;
    Ok(probe)
}

/// `record`'s members as their text: each stored member's tokens decoded,
/// checked to encode back to the same ids, so a seal of the text is a seal of
/// exactly those tokens.
pub(super) fn member_texts(
    conversation: &Conversation,
    base: &Sequence,
    decode: impl Fn(&[u32]) -> anyhow::Result<String>,
    record: &FileRecord,
) -> anyhow::Result<Vec<String>> {
    record
        .chunks
        .iter()
        .map(|c| chunk_name(&record.path, &record.blob, c.lines))
        .map(|name| {
            let id = conversation
                .read()
                .owned_section_named(files_owner(), &name)
                .with_context(|| format!("member {name} is not held here"))?;
            let ids = conversation.read().section_tokens_of(id).to_vec();
            let text = decode(&ids)?;
            let again = base
                .member_token_ids(&text)
                .map_err(|e| anyhow::anyhow!("encoding {name}: {e}"))?;
            anyhow::ensure!(
                again == ids,
                "member {name} does not encode back to its own {} ids",
                ids.len()
            );
            Ok(text)
        })
        .collect()
}

/// Seal `record`'s members again behind `prefix` under `kind`'s policy, under
/// a probe record of it, and write that record; the probe record.
pub fn reseal_behind(
    conversation: &Conversation,
    base: &Sequence,
    decode: impl Fn(&[u32]) -> anyhow::Result<String>,
    record: &FileRecord,
    prefix: &[PrefixItem],
    kind: SealAs,
) -> anyhow::Result<FileRecord> {
    let texts = member_texts(conversation, base, decode, record)?;
    let blob = probe_blob_as(&record.blob, kind);
    let specs = probe_specs(record, &blob, &texts);
    // The prompt as placed already holds the hole ahead of the file, so the
    // members are sealed straight after it, as they were placed.
    let behind = MembersPrefix {
        prefix: prefix.to_vec(),
        range: None,
        level: base.collection_kv_level(FILES_COLLECTION),
        lead: Vec::new(),
        lead_tokens: 0,
        frame: None,
    };
    let sealed = base
        .seal_members_behind(&behind, &specs, kind)
        .map_err(|e| anyhow::anyhow!("sealing the probe's members: {e}"))?;
    put_probe(conversation, record, blob, &sealed)
}

/// A file resealed as the ingest seals it now ([`reseal_led`]): its probe
/// record, and the lead its listings put ahead of it.
pub struct LedReseal {
    pub probe: FileRecord,
    /// The listings' sections the members were sealed behind, after the
    /// collection's own lead — none when this process holds neither listing.
    pub listing_sections: usize,
    pub listing_tokens: usize,
}

/// Seal `record`'s members again as the ingest seals the file now, under
/// `kind`'s policy, as a probe record, prefilled whatever is stored.
///
/// Each member is sealed behind exactly what [`MembersPrefix::behind`] puts
/// ahead of it in the ingest's seal — the collection's prefix, its range's
/// hole, the collection's lead, the file's listings and the members before it
/// — given as the member's prefix, so its address names all of it and no
/// stored stream is restored in its place.
pub fn reseal_led(
    conversation: &Conversation,
    base: &Sequence,
    decode: impl Fn(&[u32]) -> anyhow::Result<String>,
    record: &FileRecord,
    kind: SealAs,
) -> anyhow::Result<LedReseal> {
    let texts = member_texts(conversation, base, decode, record)?;
    let blob = probe_blob_as(&record.blob, kind);
    let specs = probe_specs(record, &blob, &texts);
    let listings = lead_of(conversation, &record.path, &record.branches);
    let listing_sections = listings.len();
    let listing_tokens: usize = listings.iter().map(|&s| base.section_tokens(s)).sum();
    let ingest = base
        .members_prefix(FILES_COLLECTION)
        .map_err(|e| anyhow::anyhow!("the files collection's prefix: {e}"))?
        .led_by(listings, listing_tokens);
    let mut sealed: Vec<SealedMember> = Vec::with_capacity(specs.len());
    for spec in &specs {
        let tokens = base
            .member_token_ids(&spec.content)
            .map_err(|e| anyhow::anyhow!("encoding {}: {e}", spec.name))?
            .len();
        let earlier: Vec<SectionId> = sealed.iter().map(|m| m.section).collect();
        let through = sealed.iter().map(|m| m.tokens).sum::<usize>() + tokens;
        let behind = MembersPrefix {
            prefix: ingest.behind(through, &earlier),
            range: None,
            level: ingest.level,
            lead: Vec::new(),
            lead_tokens: 0,
            frame: None,
        };
        sealed.extend(
            base.seal_members_behind(&behind, slice::from_ref(spec), kind)
                .map_err(|e| anyhow::anyhow!("sealing the probe's {}: {e}", spec.name))?,
        );
    }
    Ok(LedReseal {
        probe: put_probe(conversation, record, blob, &sealed)?,
        listing_sections,
        listing_tokens,
    })
}

/// One piece of a dumped prompt as the reseal reads it: the section it is,
/// or the hole of positions it leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DumpedPiece {
    Section(u32),
    Hole(usize),
    /// Glue or a turn: neither sealed ahead of a file nor a hole.
    Other,
}

/// What `dump`-ordered `pieces` place ahead of the first of `members`: the
/// prompt before the file, its sections and its holes.
pub fn prefix_before(pieces: &[DumpedPiece], first_member: u32) -> anyhow::Result<Vec<PrefixItem>> {
    let at = pieces
        .iter()
        .position(|p| *p == DumpedPiece::Section(first_member))
        .context("the file's first section is not in the prompt")?;
    Ok(pieces[..at]
        .iter()
        .filter_map(|p| match *p {
            DumpedPiece::Section(id) => Some(PrefixItem::Section(SectionId::new(id))),
            DumpedPiece::Hole(positions) => Some(PrefixItem::Hole(positions)),
            DumpedPiece::Other => None,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The prefix is every section and hole ahead of the file's first
    /// section**, in order, glue left out.
    #[test]
    fn the_prefix_is_every_section_and_hole_ahead_of_the_first_section() {
        let pieces = [
            DumpedPiece::Section(1),
            DumpedPiece::Other,
            DumpedPiece::Hole(500),
            DumpedPiece::Section(5),
            DumpedPiece::Section(7),
            DumpedPiece::Section(8),
        ];
        assert_eq!(
            prefix_before(&pieces, 7).unwrap(),
            vec![
                PrefixItem::Section(SectionId::new(1)),
                PrefixItem::Hole(500),
                PrefixItem::Section(SectionId::new(5)),
            ]
        );
        assert!(prefix_before(&pieces, 99).is_err());
    }

    #[test]
    fn a_probe_blob_is_named_apart_from_its_file() {
        assert_eq!(probe_blob("abc"), "abc~probe");
    }
}
