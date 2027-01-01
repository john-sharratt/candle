//! Deterministic 128-bit content hashing for the persistence layer.
//!
//! Used to content-address system-prompt section streams: a section's stream id is derived from a
//! rolling hash chain over the section tokens, so any template change forks
//! a new stream and an unchanged section is a durable prefix-cache hit.
//!
//! The hash is self-contained — no external crate — and deterministic
//! across runs and platforms. It is *not* cryptographic: content addressing
//! needs collision resistance for non-adversarial token streams, not
//! preimage resistance.

use serde::{Deserialize, Serialize};

use super::streams::{ContentAddress, StreamId};

/// A 128-bit content hash. Two little-endian `u64` lanes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct ContentHash {
    #[serde(default)]
    pub lo: u64,
    #[serde(default)]
    pub hi: u64,
}

impl ContentHash {
    /// The all-zero hash — the seed of an empty [`ContentChain`].
    pub const ZERO: ContentHash = ContentHash { lo: 0, hi: 0 };

    /// The 16 raw little-endian bytes (lo then hi).
    pub fn to_bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..8].copy_from_slice(&self.lo.to_le_bytes());
        b[8..16].copy_from_slice(&self.hi.to_le_bytes());
        b
    }

    /// Reconstruct from the 16 raw little-endian bytes.
    pub fn from_bytes(b: [u8; 16]) -> ContentHash {
        let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
        ContentHash { lo, hi }
    }
}

const MUL0: u64 = 0xff51afd7ed558ccd;
const MUL1: u64 = 0xc4ceb9fe1a85ec53;
const SEED0: u64 = 0x243f6a8885a308d3;
const SEED1: u64 = 0x13198a2e03707344;

/// Final avalanche mix (the SplitMix64 finalizer).
fn avalanche(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

/// Streaming 128-bit content hasher.
#[derive(Clone)]
pub struct ContentHasher {
    lane0: u64,
    lane1: u64,
    len: u64,
    buf: [u8; 8],
    buf_len: usize,
}

impl Default for ContentHasher {
    fn default() -> ContentHasher {
        ContentHasher::new()
    }
}

impl ContentHasher {
    /// A fresh hasher.
    pub fn new() -> ContentHasher {
        ContentHasher {
            lane0: SEED0,
            lane1: SEED1,
            len: 0,
            buf: [0; 8],
            buf_len: 0,
        }
    }

    fn mix_word(&mut self, w: u64) {
        self.lane0 = (self.lane0 ^ w).rotate_left(31).wrapping_mul(MUL0);
        self.lane1 = (self.lane1 ^ w.rotate_left(29))
            .rotate_left(17)
            .wrapping_mul(MUL1);
    }

    /// Absorb a byte slice.
    pub fn update(&mut self, mut data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            while self.buf_len < 8 && !data.is_empty() {
                self.buf[self.buf_len] = data[0];
                self.buf_len += 1;
                data = &data[1..];
            }
            if self.buf_len == 8 {
                let w = u64::from_le_bytes(self.buf);
                self.mix_word(w);
                self.buf_len = 0;
            }
        }
        while data.len() >= 8 {
            let w = u64::from_le_bytes(data[0..8].try_into().unwrap());
            self.mix_word(w);
            data = &data[8..];
        }
        for &b in data {
            self.buf[self.buf_len] = b;
            self.buf_len += 1;
        }
    }

    /// Absorb one `u32` token (little-endian).
    pub fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    /// Finalize. Does not consume the hasher.
    pub fn finish(&self) -> ContentHash {
        let mut lane0 = self.lane0;
        let mut lane1 = self.lane1;
        if self.buf_len > 0 {
            let mut tail = [0u8; 8];
            tail[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            let w = u64::from_le_bytes(tail);
            lane0 = (lane0 ^ w).rotate_left(31).wrapping_mul(MUL0);
            lane1 = (lane1 ^ w.rotate_left(29))
                .rotate_left(17)
                .wrapping_mul(MUL1);
        }
        lane0 ^= self.len;
        lane1 = lane1.wrapping_add(self.len.rotate_left(32));
        ContentHash {
            lo: avalanche(lane0 ^ lane1),
            hi: avalanche(lane1.wrapping_add(lane0).rotate_left(23)),
        }
    }
}

/// Hash a byte slice.
pub fn hash_bytes(data: &[u8]) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(data);
    h.finish()
}

/// Hash a token sequence (each token absorbed as 4 little-endian bytes).
pub fn hash_tokens(tokens: &[u32]) -> ContentHash {
    let mut h = ContentHasher::new();
    for &t in tokens {
        h.update_u32(t);
    }
    h.finish()
}

/// The rolling content-address chain over prompt sections (§5.2).
///
/// `chain[0] = ZERO`, `chain[i] = H(chain[i-1] ++ section_i_tokens)`. The
/// `ContentAddress` of section *i* is `(chain[i-1], H(section_i_tokens))`.
#[derive(Clone, Default)]
pub struct ContentChain {
    prev: ContentHash,
}

impl ContentChain {
    /// A fresh chain seeded at `ContentHash::ZERO`.
    pub fn new() -> ContentChain {
        ContentChain {
            prev: ContentHash::ZERO,
        }
    }

    /// The chain as it stood when its prefix hash was `prefix`: whatever is
    /// pushed onto it chains on exactly as it would onto the chain that ended
    /// there. A chain is its one running hash, so a recorded hash stands in for
    /// every item it covers.
    pub fn resumed(prefix: ContentHash) -> ContentChain {
        ContentChain { prev: prefix }
    }

    /// The current prefix hash — `chain[i-1]`, covering every section
    /// pushed so far.
    pub fn prefix(&self) -> ContentHash {
        self.prev
    }

    /// Append one section's tokens. Returns that section's
    /// [`ContentAddress`] and advances the chain.
    pub fn push_section(&mut self, section_tokens: &[u32]) -> ContentAddress {
        let prefix_hash = self.prev;
        let section_hash = hash_tokens(section_tokens);
        let mut h = ContentHasher::new();
        h.update(&prefix_hash.to_bytes());
        for &t in section_tokens {
            h.update_u32(t);
        }
        self.prev = h.finish();
        ContentAddress {
            prefix_hash,
            section_hash,
        }
    }

    /// Append a hole of `positions` empty positions: what comes after is read
    /// that much further on, so its K/V — and so its address — depends on it
    /// (`docs/placed_section_layout.md` §3.1b). A hole of none leaves the chain
    /// as it was.
    pub fn push_hole(&mut self, positions: usize) {
        if positions == 0 {
            return;
        }
        let mut h = ContentHasher::new();
        h.update(&self.prev.to_bytes());
        h.update(HOLE_TAG);
        h.update(&(positions as u64).to_le_bytes());
        self.prev = h.finish();
    }
}

/// What a hole hashes as ahead of its size, so no section's tokens can hash
/// as one.
const HOLE_TAG: &[u8] = b"\xffhole";

/// How a section's K/V is sealed, hashed into every stream that holds what a
/// seal computes: a section's stream ([`section_stream_id`]) and a prompt
/// branch's checkpoint ([`branch_checkpoint_stream_id`]). A seal computed
/// another way is another stream, so a restore never reads K/V or a state of
/// a recipe the engine no longer seals — it misses, and ingest seals the
/// section again. What a section is about is not part of it: the content chain
/// and every calibration keyed by content stay where they are.
///
/// The recipe: each section's first two KV layers are its own, prefilled from
/// the section alone, and every layer above is computed behind the prefix it
/// is sealed after (`docs/kv_placed_unmask.md` §13).
pub const SEAL_RECIPE: &[u8] = b"own-kv-layers-2+header-1";

/// Derive the [`StreamId`] of a content-addressed prompt-section stream: the
/// low half of the hash of its address and the [`SEAL_RECIPE`].
///
/// Stream id 0 is reserved (the header's "N/A" value), so a derived zero is
/// bumped to 1.
pub fn section_stream_id(addr: ContentAddress) -> StreamId {
    let mut h = ContentHasher::new();
    h.update(SEAL_RECIPE);
    h.update(&addr.prefix_hash.to_bytes());
    h.update(&addr.section_hash.to_bytes());
    let raw = h.finish().lo;
    StreamId(if raw == 0 { 1 } else { raw })
}

/// Derive the [`StreamId`] of an identity-addressed turn stream from its
/// `(timeline_id, turn_index)` coordinates.
pub fn turn_stream_id(timeline_id: u64, turn_index: u32) -> StreamId {
    let mut h = ContentHasher::new();
    h.update(b"turn");
    h.update(&timeline_id.to_le_bytes());
    h.update(&turn_index.to_le_bytes());
    let raw = h.finish().lo;
    StreamId(if raw == 0 { 1 } else { raw })
}

/// Derive the [`StreamId`] of a timeline's recurrent-state snapshot stream.
///
/// One per conversation — no turn coordinate, because the snapshot record is
/// a single tail: each seal's snapshot supersedes the previous one under this
/// same key. Purity matters the same way it does for [`turn_stream_id`]: the
/// resume path *computes* this from the timeline it is opening and looks the
/// location up, so the id never needs to be inverted.
pub fn snapshot_stream_id(timeline_id: u64) -> StreamId {
    let mut h = ContentHasher::new();
    h.update(b"recurrent-snapshot");
    h.update(&timeline_id.to_le_bytes());
    let raw = h.finish().lo;
    StreamId(if raw == 0 { 1 } else { raw })
}

/// Derive the [`StreamId`] of a **prompt branch's** recurrent checkpoint — the
/// state after the whole system prompt, for one selector assignment.
///
/// Keyed by the branch's cumulative content prefix, not by
/// `SectionTree::pack`. The pack names a branch only within one build of one
/// schema: `SectionId`s are assigned in declaration order, so editing a
/// section's text, or inserting one above it, leaves every pack key pointing at
/// a branch whose tokens have changed. Restoring under that key would seed a
/// conversation with the state of a prompt it is not running — which reads as a
/// perfectly fluent model that has quietly misremembered its instructions.
///
/// The content prefix is the same chain the sealed K/V is addressed by
/// ([`ContentChain`]), and the [`SEAL_RECIPE`] the same, so a checkpoint and
/// the K/V it accompanies go stale together, by construction.
pub fn branch_checkpoint_stream_id(prefix: ContentHash) -> StreamId {
    let mut h = ContentHasher::new();
    h.update(SEAL_RECIPE);
    h.update(b"branch-checkpoint");
    h.update(&prefix.to_bytes());
    let raw = h.finish().lo;
    StreamId(if raw == 0 { 1 } else { raw })
}

/// The prefix hash an **owned section** is addressed under: the pre-collection
/// content prefix salted with the owning timeline and the section's name.
///
/// A prompt section's address is `(prefix, content)`, so two conversations that
/// submit the same text over the same prefix would share one stream — and then
/// one conversation's removal would tombstone the other's K/V. Salting the
/// prefix makes the stream unique to `(owner, name)`: it is never shared, so
/// tombstoning it can only ever affect its owner. The name is length-framed so
/// `("ab", "c")` and `("a", "bc")` style splits cannot alias.
pub fn owned_section_prefix(owner_timeline: u64, name: &str, prefix: ContentHash) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(b"owned-section");
    h.update(&owner_timeline.to_le_bytes());
    h.update(&(name.len() as u32).to_le_bytes());
    h.update(name.as_bytes());
    h.update(&prefix.to_bytes());
    h.finish()
}

/// The prefix hash a **shared section** is addressed under: the content chain
/// it is sealed after, domain-separated from every other address
/// (`docs/shared_journal_sections.md` §3). No owner and no name: two
/// conversations that would compute the same K/V address the same stream.
pub fn shared_section_prefix(prefix: ContentHash) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(b"shared-section");
    h.update(&prefix.to_bytes());
    h.finish()
}

/// The prefix hash a knowledge-base member **sealed under the boundary
/// policy** is addressed under: [`shared_section_prefix`]'s chain, in a domain
/// of its own. Its stream holds Q8 K/V where a member's holds the adaptive
/// policy's, so the two must not share an address — a seal would otherwise
/// restore the other's bytes.
pub fn boundary_member_prefix(prefix: ContentHash) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(b"boundary-member");
    h.update(&prefix.to_bytes());
    h.finish()
}

/// The prefix hash a **view spot** is addressed under: the content chain it is
/// sealed behind, in a domain of its own (`docs/perception_view.md` §7). No
/// character and no world is named, so two characters whose worlds sent the
/// same text for the same spot hold one section.
pub fn view_spot_prefix(behind: ContentHash) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(b"view-spot");
    h.update(&behind.to_bytes());
    h.finish()
}

/// The prefix hash a **kept** view spot is addressed under: [`view_spot_prefix`]'s
/// chain and the `seal` it is from, in a domain of its own. Two seals of one text are
/// two streams, so ending the one nobody reads any more never ends the other.
pub fn kept_spot_prefix(behind: ContentHash, seal: u64) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(b"kept-view-spot");
    h.update(&behind.to_bytes());
    h.update(&seal.to_le_bytes());
    h.finish()
}

/// Both halves of a section's address as one hash: what a section is held by
/// when its id is chosen by what it is sealed behind as well as its tokens.
pub fn address_hash(address: ContentAddress) -> ContentHash {
    let mut h = ContentHasher::new();
    h.update(&address.prefix_hash.to_bytes());
    h.update(&address.section_hash.to_bytes());
    h.finish()
}

/// The snapshot stream a section's **end state** is kept under — the
/// recurrent state the section's seal ended on, for the section a chain
/// continues it with (`docs/shared_journal_sections.md` §4.1, §5). A third
/// kind on [`RecordType::Snapshot`](super::record::RecordType::Snapshot),
/// told apart from a conversation's snapshot and a branch's checkpoint by its
/// stream id alone.
pub fn section_end_state_stream_id(section: StreamId) -> StreamId {
    let mut h = ContentHasher::new();
    h.update(b"section-end-state");
    h.update(&section.0.to_le_bytes());
    let raw = h.finish().lo;
    StreamId(if raw == 0 { 1 } else { raw })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A hole hashes as exactly these bytes**: the chain so far, the hole's
    /// tag, its size little-endian. A hole of none is no hole.
    #[test]
    fn a_hole_hashes_the_documented_bytes() {
        let mut chain = ContentChain::new();
        chain.push_section(&[1, 2, 3]);
        let before = chain.prefix();
        chain.push_hole(100);
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(&before.to_bytes());
        raw.extend_from_slice(b"\xffhole");
        raw.extend_from_slice(&100u64.to_le_bytes());
        assert_eq!(chain.prefix(), hash_bytes(&raw));

        let mut none = ContentChain::new();
        none.push_section(&[1, 2, 3]);
        none.push_hole(0);
        assert_eq!(none.prefix(), before, "a hole of none changes nothing");

        let mut other = ContentChain::new();
        other.push_section(&[1, 2, 3]);
        other.push_hole(99);
        assert_ne!(other.prefix(), chain.prefix(), "the size is in the address");
    }

    /// **A chain resumed from a recorded hash carries on as the chain that
    /// ended there**: sections and holes pushed after it give the same hash.
    #[test]
    fn a_resumed_chain_carries_on_as_the_whole_chain() {
        let mut whole = ContentChain::new();
        whole.push_section(&[1, 2, 3]);
        whole.push_hole(40);
        let recorded = whole.prefix();
        whole.push_hole(7);
        whole.push_section(&[9, 9]);
        let mut resumed = ContentChain::resumed(recorded);
        resumed.push_hole(7);
        resumed.push_section(&[9, 9]);
        assert_eq!(resumed.prefix(), whole.prefix());
    }

    /// **A boundary-sealed member is addressed apart from a member** over the
    /// same chain: the hash of its own domain, then the chain.
    #[test]
    fn a_boundary_member_is_addressed_apart_from_a_member() {
        let chain = hash_bytes(b"chain");
        let mut h = ContentHasher::new();
        h.update(b"boundary-member");
        h.update(&chain.to_bytes());
        assert_eq!(boundary_member_prefix(chain), h.finish());
        assert_ne!(boundary_member_prefix(chain), shared_section_prefix(chain));
    }

    /// A shared section's prefix is the hash of exactly these bytes: the
    /// domain, then the chain — no owner, no name.
    #[test]
    fn shared_section_prefix_hashes_the_documented_bytes() {
        let prefix = hash_tokens(&[1, 2, 3]);
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"shared-section");
        raw.extend_from_slice(&prefix.to_bytes());
        assert_eq!(shared_section_prefix(prefix), hash_bytes(&raw));
        assert_ne!(shared_section_prefix(prefix), prefix);
        assert_ne!(
            shared_section_prefix(prefix),
            shared_section_prefix(hash_tokens(&[1, 2, 4]))
        );
    }

    /// **A view spot is addressed by exactly these bytes**: the domain, then the
    /// chain it is sealed behind — and held by the two halves of that address.
    #[test]
    fn a_view_spot_hashes_the_documented_bytes() {
        let behind = hash_tokens(&[1, 2, 3]);
        let mut raw: Vec<u8> = b"view-spot".to_vec();
        raw.extend_from_slice(&behind.to_bytes());
        assert_eq!(view_spot_prefix(behind), hash_bytes(&raw));
        assert_ne!(view_spot_prefix(behind), shared_section_prefix(behind));

        let mut raw: Vec<u8> = b"kept-view-spot".to_vec();
        raw.extend_from_slice(&behind.to_bytes());
        raw.extend_from_slice(&[7, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(kept_spot_prefix(behind, 7), hash_bytes(&raw));

        let address = ContentAddress {
            prefix_hash: view_spot_prefix(behind),
            section_hash: hash_tokens(&[4, 5]),
        };
        let mut raw: Vec<u8> = address.prefix_hash.to_bytes().to_vec();
        raw.extend_from_slice(&address.section_hash.to_bytes());
        assert_eq!(address_hash(address), hash_bytes(&raw));
    }

    /// A section's end-state stream is the low half of the hash of the domain
    /// and the section's stream id, apart from every other snapshot stream.
    #[test]
    fn section_end_state_stream_id_hashes_the_documented_bytes() {
        let section = StreamId(0x0123_4567_89ab_cdef);
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"section-end-state");
        raw.extend_from_slice(&section.0.to_le_bytes());
        assert_eq!(
            section_end_state_stream_id(section),
            StreamId(hash_bytes(&raw).lo)
        );
        assert_ne!(section_end_state_stream_id(section), section);
        assert_ne!(
            section_end_state_stream_id(section),
            snapshot_stream_id(section.0)
        );
    }

    /// The salted prefix is the hash of exactly these bytes, in this order.
    #[test]
    fn owned_section_prefix_hashes_the_documented_bytes() {
        let prefix = hash_tokens(&[1, 2, 3]);
        let mut raw: Vec<u8> = Vec::new();
        raw.extend_from_slice(b"owned-section");
        raw.extend_from_slice(&7u64.to_le_bytes());
        raw.extend_from_slice(&5u32.to_le_bytes());
        raw.extend_from_slice(b"mails");
        raw.extend_from_slice(&prefix.to_bytes());
        assert_eq!(owned_section_prefix(7, "mails", prefix), hash_bytes(&raw));
    }

    #[test]
    fn owned_section_prefix_is_unique_per_owner_name_and_prefix() {
        let p = hash_tokens(&[1, 2, 3]);
        let base = owned_section_prefix(7, "a", p);
        assert_eq!(base, owned_section_prefix(7, "a", p));
        assert_ne!(base, owned_section_prefix(8, "a", p));
        assert_ne!(base, owned_section_prefix(7, "b", p));
        assert_ne!(base, owned_section_prefix(7, "a", hash_tokens(&[1, 2, 4])));
        assert_ne!(base, p, "the salt must move the address off the shared one");
    }

    #[test]
    fn hash_is_deterministic() {
        assert_eq!(hash_bytes(b"hello world"), hash_bytes(b"hello world"));
        assert_eq!(hash_tokens(&[1, 2, 3, 4]), hash_tokens(&[1, 2, 3, 4]));
    }

    #[test]
    fn distinct_inputs_distinct_hashes() {
        assert_ne!(hash_bytes(b"hello"), hash_bytes(b"hellp"));
        assert_ne!(hash_bytes(b"hello"), hash_bytes(b"hello "));
        assert_ne!(hash_tokens(&[1, 2, 3]), hash_tokens(&[1, 3, 2]));
        assert_ne!(hash_tokens(&[1, 2, 3]), hash_tokens(&[1, 2, 3, 0]));
    }

    /// A branch checkpoint's stream id follows its **content**, which is the
    /// whole reason it is not keyed by `SectionTree::pack`: a pack key survives
    /// an edit to the prompt it names, and restoring under it would seed a
    /// conversation with the state of a prompt it is not running.
    #[test]
    fn branch_checkpoint_stream_id_follows_the_content_prefix() {
        let a = hash_tokens(&[1, 2, 3]);
        let b = hash_tokens(&[1, 2, 4]);
        assert_ne!(
            branch_checkpoint_stream_id(a),
            branch_checkpoint_stream_id(b),
            "a one-token prompt change must land on a different checkpoint"
        );
        assert_eq!(
            branch_checkpoint_stream_id(a),
            branch_checkpoint_stream_id(a),
            "the same branch must resolve to the same record every time, or every \
             restart recomputes the whole pass"
        );
    }

    /// A section's stream and a branch's checkpoint are the hash of the seal
    /// recipe ahead of what they hashed before, so a store sealed under another
    /// recipe restores neither.
    #[test]
    fn the_seal_recipe_leads_the_section_and_checkpoint_streams() {
        assert_eq!(SEAL_RECIPE, b"own-kv-layers-2+header-1");
        let addr = ContentAddress {
            prefix_hash: ContentHash { lo: 1, hi: 2 },
            section_hash: ContentHash { lo: 3, hi: 4 },
        };
        let mut raw: Vec<u8> = b"own-kv-layers-2+header-1".to_vec();
        raw.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        raw.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(section_stream_id(addr), StreamId(hash_bytes(&raw).lo));
        let mut raw: Vec<u8> = b"own-kv-layers-2+header-1branch-checkpoint".to_vec();
        raw.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            branch_checkpoint_stream_id(ContentHash { lo: 1, hi: 2 }),
            StreamId(hash_bytes(&raw).lo)
        );
    }

    /// The two recurrent-state streams share `RecordType::Snapshot` and are told
    /// apart **only** by stream id, so a collision between their namespaces
    /// would cross a conversation's snapshot with a prompt branch's checkpoint.
    #[test]
    fn branch_and_conversation_snapshot_streams_do_not_collide() {
        // The same underlying number fed to both derivations.
        let n = 0x1234_5678_9ABC_DEF0u64;
        let conv = snapshot_stream_id(n);
        let branch = branch_checkpoint_stream_id(ContentHash { lo: n, hi: 0 });
        assert_ne!(
            conv, branch,
            "the two snapshot namespaces overlap — one kind of record would \
             supersede the other under the single-tail rule"
        );
    }

    #[test]
    fn empty_hash_is_not_zero() {
        // An empty input still mixes the length and seeds.
        assert_ne!(hash_bytes(b""), ContentHash::ZERO);
    }

    #[test]
    fn streaming_matches_oneshot() {
        let data: Vec<u8> = (0..200u32).map(|i| (i % 251) as u8).collect();
        let oneshot = hash_bytes(&data);
        for split in [1usize, 7, 8, 9, 64, 199] {
            let mut h = ContentHasher::new();
            h.update(&data[..split]);
            h.update(&data[split..]);
            assert_eq!(h.finish(), oneshot, "split at {split}");
        }
    }

    #[test]
    fn bytes_roundtrip() {
        let h = hash_bytes(b"roundtrip");
        assert_eq!(ContentHash::from_bytes(h.to_bytes()), h);
    }

    #[test]
    fn chain_cascade_property() {
        // Sections A, B, C. Changing B must change B's and C's stream ids
        // but leave A's untouched.
        let a = [10u32, 11, 12];
        let b = [20u32, 21, 22];
        let b2 = [20u32, 99, 22];
        let c = [30u32, 31];

        let mut base = ContentChain::new();
        let addr_a = base.push_section(&a);
        let addr_b = base.push_section(&b);
        let addr_c = base.push_section(&c);

        let mut alt = ContentChain::new();
        let addr_a2 = alt.push_section(&a);
        let addr_b2 = alt.push_section(&b2);
        let addr_c2 = alt.push_section(&c);

        // A unchanged -> identical address and stream id.
        assert_eq!(addr_a, addr_a2);
        assert_eq!(section_stream_id(addr_a), section_stream_id(addr_a2));
        // B changed -> different.
        assert_ne!(addr_b, addr_b2);
        assert_ne!(section_stream_id(addr_b), section_stream_id(addr_b2));
        // C unchanged content but changed prefix -> cascades.
        assert_ne!(addr_c, addr_c2);
        assert_ne!(section_stream_id(addr_c), section_stream_id(addr_c2));
    }

    #[test]
    fn unchanged_chain_reproduces_ids() {
        let sections = [vec![1u32, 2, 3], vec![4u32, 5], vec![6u32, 7, 8, 9]];
        let run = |chain: &mut ContentChain| -> Vec<StreamId> {
            sections
                .iter()
                .map(|s| section_stream_id(chain.push_section(s)))
                .collect()
        };
        let mut c1 = ContentChain::new();
        let mut c2 = ContentChain::new();
        assert_eq!(run(&mut c1), run(&mut c2));
    }

    #[test]
    fn turn_stream_ids_distinct_and_nonzero() {
        let a = turn_stream_id(7, 0);
        let b = turn_stream_id(7, 1);
        let c = turn_stream_id(8, 0);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert_ne!(a.0, 0);
    }

    #[test]
    fn section_and_turn_ids_never_zero() {
        // The reserved-zero bump path is exercised structurally.
        let mut chain = ContentChain::new();
        for i in 0..50u32 {
            let id = section_stream_id(chain.push_section(&[i, i + 1]));
            assert_ne!(id.0, 0);
        }
    }
}
