# A KV slot's name is not its address

**Status: built (29 December 2026).** The code is `candle-nn/src/kv_cache/chunked/gid_pool/piece.rs` (the entries), `compact/moves.rs` (a pass's moves) and `compact/follow.rs` (the records, on the card).

## 1. The fault this removes

A `ChunkGid` was `arena × GID_STRIDE + slot`: the name was the place. So a slot that moved changed its name, and every holder of the name had to be found. There was no index from a gid to its holders. A pass swept the holders it knew of, and one it missed went on naming the old slot.

That was harmless for the holder, whose reference kept the old slot alive. It was fatal for the resident `KvHead` record, which all of a chunk's holders share: patched to the new slot it was wrong for the holder left behind, and left alone it was wrong for the others. Until `a0b3a86ad` (28 September 2026) the card patched the records in place, and the Flash-Next probe answered 8/8, 5/8, 8/8, 5/8.

Minting a new record for each moved chunk made both sides right. It also put the work on one host thread, for every chunk of every pass.

**The defect was never where the record is patched. It is that a name can be right for one holder and wrong for another.**

## 2. The design

**A piece has a name that never changes, and one entry that says where it stands.**

- An entry holds a piece's place (arena and slot) and its reference count. A `ChunkGid` names an entry. `raw()`, `arena_idx()` and `chunk_idx()` read it.
- An arena's per-slot word is the slot's piece while the slot is occupied and the free-list link while it is not. That is the way back from a slot to its name, which a pass plans from.
- The last reference dropped frees the slot the entry names then, and the entry. An entry's memory is never given back, only its use, so a walk racing a drop reads an entry and never freed memory.

**A move writes one entry.** Every holder follows at that instant, whoever and wherever it is. There is no sweep, no witness count, no holder a pass can miss, and no rewritten `HeadGids`.

**The record is patched in place, on the card.** All its holders name the new place, so one word is right for all of them. One launch of `kv_record_rebase.cu` takes the pass's moves as `(old address, difference)`, sorted, walks the record arenas and looks each band address up. It is the launch an arena that moves whole already used, with a row covering one address instead of a region.

**A record is a piece too.** Its entry keeps its device address as well, which a move writes. Its address is cached in every slice header (`kvheads_ptr`), so a moved record's headers are serialised again.

**A pass holds a reference to every piece it moves**, from the claim to the publish, so an old slot cannot be let go of and claimed by another while it is planned. Until the records' rewrite is launched a pass can be abandoned: nothing is published and each claim goes back as it is dropped.

## 3. What a reader must hold

A holder that computed an address used to keep it valid by keeping its gid: the old slot lived as long as the reference did. Now the reference follows the piece, and the old slot is free as soon as the pass ends. **So whoever keeps an address, rather than a name, across a point where a pass can run must stop the piece from moving.** A pass runs on the scheduler's thread, between forwards. Every place that computes an address from a gid was read for this (29 December 2026):

| Reader | Why it is safe |
|---|---|
| A forward and its launches; the draft walk | the pass holds the arena window, and drains the device before it moves anything |
| A live slot's decode buffer | its entries that name a moved record, or a moved band inline, are marked (`SequenceState::mark_moved`) |
| **A decode buffer parked between two sequences** | known to no pass. It keeps the compaction epoch it was parked at and checks its headers when that has moved on (`types/decode_table.rs`) |
| The warm lift, cold loads, seals, quantizes, forks | on the scheduler's thread, and finished before they return |
| A gap quantize | the pass refuses while one is outstanding |
| The hot→warm copy, on the persistence thread | the group registers every band and record it reads (`HeldChunks`) while it still holds the locations, and a pass steps around them |
| The section persist, on the persistence thread | takes its addresses and gathers under a location hold, which refuses the pass |
| A place kept as a map's key | within one call, or registered in `HeldChunks`, where the piece does not move |

The parked buffer is the one that a compaction of new gids protected by accident: its chunks compared unequal once a pass had rewritten them. With permanent names they compare equal, and only the header is wrong.

## 4. Proving it

1. **The old corruption, as a test** (`gap/cycle_tests.rs`, `a_slot_moved_alone_is_followed_by_holders_no_pass_is_told_of`). A clone of each band is held where no pass knows of it, the slots are packed, and what the pass vacated is claimed again and zeroed. The clones, the block tables and the records name one place, and the bytes there are the ones it held.
2. The kernel alone, for whole arenas and for single slots, byte for byte (`compact/follow.rs`).
3. References cloned and dropped on other threads while pieces move, and last drops racing moves (`gid_pool/tests_piece.rs`).
4. The live and the parked buffers' headers after a move (`types/tests_moved.rs`).
5. The engine probe's story gate, several times in a row, on the recurrent model that failed. This is a model gate, and belongs to the night (`nightly.md` §1).
