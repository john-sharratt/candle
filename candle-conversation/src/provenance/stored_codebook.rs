//! The gallery dedup codebook as the substrate keeps it
//! (`docs/gallery_dedup.md` §1.1): one keyed object a signature format,
//! `gallery_codebook/<stamp>`, its blob `{"b": "<base64>"}` of the tables
//! ([`Codebook::to_bytes`]).
//!
//! A code means something only under the codebook that named it, so the
//! codebook is the substrate's: every member reads the one the substrate holds,
//! and a member that trains one because the substrate holds none writes it.

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::json;

use super::gallery_arena::Codebook;
use crate::persistence::record::CustomObjectPayload;
use crate::persistence::SharedSubstrate;

/// Every key a codebook is kept under begins with this.
pub const PREFIX: &str = "gallery_codebook/";

/// The key the codebook of signatures signed under `stamp` is kept under.
pub fn key(stamp: u64) -> String {
    format!("{PREFIX}{stamp:016x}")
}

/// The codebook the substrate holds for signatures signed under `stamp`, if
/// it holds one this build can read. One it cannot is reported and read as
/// none.
pub fn codebook_of(shared: &SharedSubstrate, stamp: u64) -> Option<Codebook> {
    let object = shared.custom_object(&key(stamp))?;
    match decode(&object.blob) {
        Ok(book) => Some(book),
        Err(e) => {
            tracing::warn!(
                target: "candle_conversation::provenance::gallery_arena",
                key = key(stamp),
                "the substrate's gallery codebook cannot be read ({e}); it is read as none"
            );
            None
        }
    }
}

/// Whether the substrate holds a codebook for `stamp`, read or not.
pub fn holds_codebook(shared: &SharedSubstrate, stamp: u64) -> bool {
    shared.custom_object(&key(stamp)).is_some()
}

/// The object `book` is kept as, for signatures signed under `stamp`.
pub fn codebook_object(stamp: u64, book: &Codebook) -> CustomObjectPayload {
    CustomObjectPayload::new(
        key(stamp),
        json!({ "b": STANDARD.encode(book.to_bytes()), "id": format!("{:016x}", book.id()) }),
    )
}

/// The codebook a blob holds.
fn decode(blob: &serde_json::Value) -> Result<Codebook, String> {
    let text = blob
        .get("b")
        .and_then(serde_json::Value::as_str)
        .ok_or("the blob has no \"b\"")?;
    let bytes = STANDARD
        .decode(text)
        .map_err(|e| format!("\"b\" is not base64: {e}"))?;
    Codebook::from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::Admit;

    /// **A codebook written is the codebook read back**, under its stamp's
    /// key alone: the same id and the same tables, sixteen hex digits a stamp.
    #[test]
    fn a_codebook_is_read_back_as_written() {
        let dir = tempfile::tempdir().unwrap();
        let shared = SharedSubstrate::open_in(dir.path(), Admit::Unbound).unwrap();
        assert!(codebook_of(&shared, 0xab).is_none());
        assert!(!holds_codebook(&shared, 0xab));
        let points: Vec<u64> = (0..256u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let book = Codebook::train(&points, 2, 4, 4, 3, 11);
        shared
            .put_custom_object(codebook_object(0xab, &book))
            .unwrap();
        let back = codebook_of(&shared, 0xab).unwrap();
        assert_eq!(back.id(), book.id());
        assert_eq!(back.to_bytes(), book.to_bytes());
        assert!(holds_codebook(&shared, 0xab));
        assert!(codebook_of(&shared, 0xac).is_none());
        assert_eq!(key(0xab), "gallery_codebook/00000000000000ab");
    }

    /// A blob this build cannot read is read as no codebook.
    #[test]
    fn an_unreadable_codebook_is_none() {
        let dir = tempfile::tempdir().unwrap();
        let shared = SharedSubstrate::open_in(dir.path(), Admit::Unbound).unwrap();
        shared
            .put_custom_object(CustomObjectPayload::new(key(1), json!({ "b": "AAAA" })))
            .unwrap();
        assert!(holds_codebook(&shared, 1));
        assert!(codebook_of(&shared, 1).is_none());
    }
}
