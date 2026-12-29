# A KV slot's name is not its address

**Status: designed (29 December 2026), not built.** What runs today is `vram_span_partition.md` §6: a slot that moves alone gets a new gid, every holder of the old one is found and rewritten, and each chunk is given a new record. An arena that moves whole already works as this document proposes (`compact/whole.rs`).

## 1. The fault this removes

A `ChunkGid` is `arena × GID_STRIDE + slot`: the name is the place. So a slot that moves changes its name, and every holder of the name has to be found. There is no index from a gid to its holders. A pass sweeps the holders it knows of, and one it misses goes on naming the old slot.

That is harmless for the holder, whose reference keeps the old slot alive. It was fatal for the resident `KvHead` record, which all of a chunk's holders share: patched to the new slot it was wrong for the holder left behind, and left alone it was wrong for the others. Until `a0b3a86ad` (28 September 2026) the card patched the records in place, and the Flash-Next probe answered 8/8, 5/8, 8/8, 5/8.

Minting a new record for each moved chunk made both sides right. It also put the work on one host thread, for every chunk of every pass: 69,000 records in one pass held 32 replies for 2.9 s (BlackWorld, 2026-12-29, a dev build).

**The defect was never where the record is patched. It is that a name can be right for one holder and wrong for another.**

## 2. The design

**A piece has a name that never changes, and one entry that says where it stands.**

- A *cell* holds a piece's place (arena and slot) and its reference count. A `ChunkGid` names a cell. `arena_idx()` and `chunk_idx()` read the cell.
- An arena's per-slot word, which is the reference count today, is the slot's cell while the slot is occupied and the free-list link while it is not. That is the way back from a slot to its name, which a pass plans from.
- The last reference dropped frees the slot the cell names then, and the cell.

**A move writes one cell.** Every holder follows at that instant, whoever and wherever it is. There is no sweep, no witness count, no holder a pass can miss, and no rewritten `HeadGids`.

**The record is patched in place, on the card.** All its holders name the new place, so one word is right for all of them. One launch takes the pass's moves as `(old address, new address)`, sorted, and walks the record arenas as `kv_record_rebase.cu` does, looking each band address up. The minting, its slot reservation and its fill go.

**A record is a piece too.** Its address is cached in every slice header (`kvheads_ptr`), so a moved record's headers are re-serialised, as they are today.

## 3. What a reader must hold

Today a holder that computed an address keeps it valid by keeping its gid: the old slot lives as long as the reference does. Under this design the reference follows the piece, and the old slot is free as soon as the pass ends. **So whoever keeps an address, rather than a name, across a point where a pass can run must stop the piece from moving.**

The means exist: `HeldChunks` pins slots against a pass, `try_hold_chunk_locations` holds every location, and a pass refuses while a gap quantize or a migrate writes. What changes is that relying on the reference alone is no longer enough. Every place that computes an address from a gid is audited for this before the switch, and each is one of:

| Reader | Why it is safe |
|---|---|
| A forward and its launches | the pass holds the arena window, and drains the device before it moves anything |
| The cached decode buffers | dropped for any slot whose live windows name a moved piece |
| Hot→warm migrate, cold writes, the warm lift | to audit: each must hold its slots, or resolve and finish inside a location hold |
| A raw id kept in a map | to audit: a raw id is a cell's, valid while a reference is held, and never an address |

## 4. Proving it

1. **The old corruption, as a test.** A chunk with two holders, one of which no pass is told about, is moved. Both read the piece's bytes, and the record addresses the slot both name. Under the patching of September the second holder reads another chunk's bytes.
2. The kernel alone, against a host rewrite of the same records, byte for byte.
3. The concurrent case: references cloned and dropped on other threads through a run of passes, with every slot's owner checked after each.
4. The engine probe's story gate, several times in a row, on the recurrent model that failed.
5. The time of a pass against the minting one, on the same moves.

The first three are the change's own tests. The fourth is a model gate, and belongs to the night (`nightly.md` §1).

## 5. Order of the work

1. Cells under `ChunkGid`, with moves still made by new gids: no behaviour changes.
2. The audit of §3, each reader fixed or shown safe.
3. Moves by cell, with the record launch. The sweep, `compact_map` and `compact_mint` are deleted in the same change.
