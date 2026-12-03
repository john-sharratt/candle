//! which timelines are exempt as transient by design.
//!
//! Only a timeline carrying a `TRANSIENT_BY_DESIGN_KEYS` marker is exempt:
//! unrelated metadata and an unknown timeline are not.

use super::*;

#[cfg(test)]
pub(super) mod tests {
    use super::{is_transient_by_design, TRANSIENT_BY_DESIGN_KEYS};

    use candle_conversation::persistence::identity::RecordIdentity;

    use candle_conversation::projection::{GroupId, LayerId, TimelineId};

    use candle_conversation::substrate::Substrate;

    use std::collections::BTreeMap;

    pub(in super::super) fn timeline(raw: u64) -> TimelineId {
        TimelineId::from_raw(raw).expect("a valid timeline id")
    }

    pub(in super::super) fn registered(sub: &mut Substrate, raw: u64) -> TimelineId {
        let tl = timeline(raw);
        sub.register_timeline(
            tl,
            LayerId::from_raw(1).expect("layer"),
            GroupId::from_raw(1).expect("group"),
        );
        tl
    }

    /// **The marker is what separates "shed by design" from "lost".**
    ///
    /// Both land in the log as a turn with a decl, tokens, a block range and no
    /// `Chunk` records, so the metadata key is the whole of the difference.
    #[test]
    fn only_a_marked_timeline_is_transient_by_design() {
        let mut sub = Substrate::new();
        let marked = registered(&mut sub, 11);
        let plain = registered(&mut sub, 22);

        let mut custom = BTreeMap::new();
        custom.insert(TRANSIENT_BY_DESIGN_KEYS[0].to_string(), "aes_gcm/3".into());
        sub.merge_custom(marked, &custom, RecordIdentity::NONE);

        assert!(
            is_transient_by_design(&sub, marked),
            "a calibration exemplar sheds its K/V by design"
        );
        assert!(
            !is_transient_by_design(&sub, plain),
            "an ordinary conversation with no K/V has lost it"
        );
    }

    /// An unrelated metadata key is not the marker. The store's conversations
    /// carry several (`identity`, `uploads`, the repo-map content hash), and
    /// exempting on "has any metadata" would hide every real loss.
    #[test]
    fn unrelated_metadata_does_not_exempt_a_timeline() {
        let mut sub = Substrate::new();
        let tl = registered(&mut sub, 33);
        let mut custom = BTreeMap::new();
        custom.insert("identity".to_string(), "req-1".into());
        custom.insert("hash".to_string(), "deadbeef".into());
        sub.merge_custom(tl, &custom, RecordIdentity::NONE);
        assert!(!is_transient_by_design(&sub, tl));
    }

    /// A timeline the log never registered cannot be exempt — an unknown
    /// timeline is not evidence of intent.
    #[test]
    fn an_unknown_timeline_is_not_exempt() {
        let sub = Substrate::new();
        assert!(!is_transient_by_design(&sub, timeline(44)));
    }
}
