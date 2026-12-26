//! The key a head is held under.
//!
//! A run computes heads one behind another, and a [`Chain`] names what each was
//! computed behind: the prompt the range stands behind, then every section the
//! run has read with that section's own key. A section that stays placed keeps
//! its key, whatever has left since; one that enters takes the key its run
//! gives it. So two conversations that opened on the same files name the same
//! heads, up to where their files part.

use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;

use super::store::PlacedHeads;
use crate::persistence::streams::StreamId;
use crate::projection::SectionId;

/// What a head was computed from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(in super::super) struct HeadKey(pub(super) u64);

impl HeadKey {
    /// `stamp`, a section's content, told apart by the head laid over it.
    fn stamped(self, stamp: (u64, usize)) -> (u64, usize) {
        let mut h = DefaultHasher::new();
        h.write_u64(stamp.0);
        h.write_u64(self.0);
        (h.finish(), stamp.1)
    }
}

/// `stamp`, the content of section `id`, as `heads` has it read.
pub(in super::super) fn headed_stamp(
    heads: &PlacedHeads,
    id: SectionId,
    stamp: (u64, usize),
) -> (u64, usize) {
    heads.get(&id).map_or(stamp, |k| k.stamped(stamp))
}

/// What a run has read so far.
#[derive(Clone)]
pub(super) struct Chain {
    root: u64,
    read: DefaultHasher,
    streams: Vec<StreamId>,
}

impl Chain {
    /// A run that has read the prompt `root` and no section.
    pub(super) fn new(root: u64) -> Self {
        let mut read = DefaultHasher::new();
        read.write_u64(root);
        Self {
            root,
            read,
            streams: Vec::new(),
        }
    }

    /// The run reads section `stream` next: the key of its head, `held` when
    /// it was given one before.
    pub(super) fn read(&mut self, stream: StreamId, held: Option<HeadKey>) -> HeadKey {
        self.read.write_u64(stream.0);
        let key = held.unwrap_or_else(|| HeadKey(self.read.finish()));
        self.read.write_u64(key.0);
        self.streams.push(stream);
        key
    }

    /// The prompt it was read behind.
    pub(super) fn root(&self) -> u64 {
        self.root
    }

    /// The sections read, in order.
    pub(super) fn streams(&self) -> &[StreamId] {
        &self.streams
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(root: u64, streams: &[u64]) -> Vec<HeadKey> {
        let mut c = Chain::new(root);
        streams.iter().map(|&s| c.read(StreamId(s), None)).collect()
    }

    /// **Two runs share the keys of the sections they have in common from the
    /// start**, and part where their sections do.
    #[test]
    fn runs_share_the_keys_of_their_common_start() {
        let (a, b) = (keys(7, &[1, 2, 3]), keys(7, &[1, 2, 4]));
        assert_eq!(a[..2], b[..2]);
        assert_ne!(a[2], b[2]);
    }

    /// **The same section behind another prompt, or behind other sections, is
    /// another head.**
    #[test]
    fn a_key_names_what_stands_before_it() {
        let here = keys(7, &[1, 2])[1];
        assert_ne!(here, keys(8, &[1, 2])[1]);
        assert_ne!(here, keys(7, &[3, 2])[1]);
        assert_ne!(here, keys(7, &[2])[0]);
    }

    /// **A run read again over the keys it gave is where it was**: what enters
    /// next takes the same key either way.
    #[test]
    fn a_run_read_again_is_where_it_was() {
        let given = keys(7, &[1, 2, 3]);
        let mut again = Chain::new(7);
        for (s, &k) in [1, 2].into_iter().zip(&given) {
            assert_eq!(again.read(StreamId(s), Some(k)), k);
        }
        assert_eq!(again.read(StreamId(3), None), given[2]);
        assert_eq!(again.streams(), [1, 2, 3].map(StreamId));
    }

    /// A head tells a section's stamp apart, and its length stands.
    #[test]
    fn a_head_is_part_of_a_sections_stamp() {
        let (a, n) = HeadKey(1).stamped((42, 9));
        assert_eq!(n, 9);
        assert_ne!(a, 42);
        assert_ne!(a, HeadKey(2).stamped((42, 9)).0);
        assert_eq!(a, HeadKey(1).stamped((42, 9)).0);
    }
}
