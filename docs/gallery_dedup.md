# Gallery dedup overlay

The provenance gallery holds every scanned turn's folded signatures on the
card (`docs/gallery_residency.md`). Most of a turn's tokens are near
duplicates of tokens before them in the same turn — code repeats its
identifiers, prose its framing — and a near duplicate votes as the token it
repeats. The overlay keeps those off the card. **The substrate keeps every
token**: the overlay decides only which of a turn's tokens the arena uploads,
and a reader asking for them all gets them all.

Code: `candle-conversation/src/provenance/gallery_arena/dedup/`.

## 1. Naming a token: the codebook

A token's signature is a sign vector (24 words, 1,536 bits); the scan's
measure of two tokens voting alike is Hamming agreement. A **two-level binary
codebook** names each token by its nearest code:

- binary k-means under Hamming distance, each code the per-bit majority of its
  members, starts chosen farthest-point from a seeded sample;
- 64 coarse codes, each split into up to 64 fine codes over its members —
  4,096 codes for 128 comparisons a token;
- trained over **every fold group** of the signature, so one mask per turn
  serves every reader whatever groups it weighs;
- 4 rounds a level, on at most 200,000 tokens: every `k`-th turn whole, `k`
  spreading the sample over the corpus. ~1 s.

Signatures are already bits: nothing is hashed.

### 1.1 One codebook a signature format, kept in the substrate

A code means something only under the codebook that named it, so the codebook
is the substrate's, not a process's: one keyed object a signature format,
`gallery_codebook/<stamp>` (`stamp` the history header's signing stamp,
`sig_v2::SigParams::stamp`, sixteen hex digits;
`provenance::stored_codebook`). Its blob is `{"b": "<base64>", "id":
"<hex>"}`, `b` the tables, little-endian — `width`, `coarse`, `fanout` (u32
each), the coarse codes (`coarse × width` u64), then each coarse code's fine
count (u32) and fine codes — and its id, which every code and mask names, is
the first eight bytes of the tables' content hash
(`persistence::content_hash::hash_bytes`), so every member and every build
computes it alike.

Every member installs the object as it is applied — at load, from recovery or
replication — and the arena names with the installed codebook. A member that
reads by code and finds none installed trains one from the corpus it is
reading (§1) and writes the object; if two members train at once the later
write wins everywhere, and codes and masks named under the other are stale by
their id and named again (§2.2). A codebook is replaced only by a write;
nothing retrains one that is installed, so a restart names nothing anew.

## 2. Keeping a turn's tokens: the mask

`Keep::FirstPerCode(n)` keeps, within each turn, the **first** `n` tokens of
each code to appear. The first, not the nearest the code: the nearest are a
code's most average members, and kept instead they cost retrieval in every
setting measured.

The mask is a bit per token with per-word prefix counts, so a kept token's
place among the kept ones — its **rank** — is O(1). A turn's pages pack its
kept tokens in order, kept token `r` at page `r / 32`, slot `r % 32`; the scan
index maps each window token it keeps to its rank and skips the rest. A
deduped scan is therefore exactly the raw scan of its kept tokens
(`a_deduped_scan_is_the_raw_scan_of_its_kept_tokens`).

Masks are computed before a scan index's, a lock score's or a preload's
uploads and cached per turn under (content fingerprint, keep, codebook), so a
turn evicted and uploaded again is not renamed. A turn whose codes the
substrate holds under the installed codebook (§2.2) takes its mask from them
— two bytes a token read, where naming reads the turn's 256-byte records —
and only the turns without are named, together, on the card (§2.1).

Measured (`provenance_gates dedup`, 200 calibrated `code_reading` files,
1.54 M tokens, 600 questions, production rule `[0,1,1] + 0.5 × [0,0,1]`):

| setting | kept | R@1 | R@10 | MRR |
|---|---|---|---|---|
| every token | 100% | 0.355 | 0.687 | 0.460 |
| every 4th (control) | 25.0% | 0.292 | 0.637 | 0.395 |
| random 1 in 4 (control) | 25.0% | 0.278 | 0.627 | 0.383 |
| 64×64 over groups 1–2, 1 per code per turn | 23.0% | 0.362 | 0.668 | 0.457 |
| **64×64 over every group, 1 per code per turn** | **27.9%** | **0.363** | **0.677** | **0.463** |
| 64×64 over every group, 2 per code per turn | 44.2% | 0.367 | 0.682 | 0.465 |

Dropping a code found in many files, as carrying no signal, was measured and
refused: at every cutoff it cost most of the retrieval (a token sits ~22% of
its bits from its code, so codes are regions every file reaches).

### 2.1 Naming on the card

Naming a token is 128 comparisons of 24 words — 6,144 32-bit popcounts — and
sm_120 has no 1-bit tensor-core instruction to take them
(`provenance_signature_v2.md` §14), so it is the CUDA cores' work. Named on the
host it was the first reading's largest cost: a conversation's first turn on
BlackWorld named 12,956 turns, 20.5 M tokens, in 9.1 s of a 25.7 s first token
(2026-12-20). `prov_dedup_codes.cu` names them in four launches
(`dedup/card_naming.rs` sends the tokens' sign words alone, 2¹⁸ tokens a
naming):

1. the coarse codes, from shared memory as broadcasts, each block counting its
   tokens per coarse code;
2. a plan: each coarse code's first place in the order, and its tokens cut into
   tiles of 256 of one coarse code each;
3. the tokens ordered by coarse code, places reserved a warp and then a block
   at a time;
4. the fine codes, a tile a block, its coarse code's fine codes in shared
   memory.

Two lanes take a token, twelve words each, their partial distances added by
shuffle; of each lane's two groups of six words, one is folded first by
carry-save adders to three popcounts (Harley–Seal) on the logic pipe, the other
takes a popcount a word on the XU pipe, so the two pipes share the work.
Measured on BlackWorld's RTX PRO 5000 (`candle-kernels/microbench/dedup_codes_bench.cu`,
2 M tokens, codes identical to the host's in every variant):

| naming | ms | of the 2.94 ms popcount floor |
|---|---|---|
| one pass, each lane reading its coarse code's fine codes from global memory | 10.86 | 27% |
| four passes, 1 lane a token, a popcount a word | 3.12 | 94% |
| four passes, 4 lanes, a popcount a word | 2.90 | 101% |
| four passes, 2 lanes, every group folded | 2.73 | 108% |
| **four passes, 2 lanes, one group of two folded** | **2.37** | **124%** |

At one lane the fine codes read from global memory were 12 KB a token of L2
traffic; ordering the tokens by coarse code puts a tile's fine codes in shared
memory once. Unfolded, the coarse and fine passes keep the XU pipe 98% busy;
folded entirely, the logic pipe saturates instead; half and half leaves both
below it. One atomic a token on 64 cursors serialised the ordering at 408 µs;
reserved a warp and then a block at a time it is 43 µs. 20.5 M tokens name in
about 25 ms.

A naming's buffers — the codebook's tables, the words, the scratch and the
codes — are carves of the wave thread's transient tier, opened for the naming
and given up with it, as every gallery launch's are. Taken from held ground
instead, whose arenas are provisioned for what forwards take, they pushed the
forwards' own scratch to the driver, outside the reservation, and the decode's
split-KV pool found no VRAM: on BlackWorld on 2026-12-20, draft walks, turns
and calibration readings failed for as long as the namings ran.

Named on the card, the first turn after a restart on 2026-12-20 named every
one of 23,391 turns, 44.9 M tokens, in 4.2 s: 3.1 s reading their records from
the log, 0.73 s sending their sign words up and naming them, 0.05 s their masks
— and the first token waited 13.7 s against the morning's 25.7 s. What is left
is the reading, which §2.2 takes off the request path.

### 2.2 A turn's codes, kept in the substrate

The codes are a turn's own record beside its signatures: `RecordType::
DedupCodes`, keyed by the turn's stream id in the header, last writer wins —
a sibling of `WideQSig` and `TurnIndexPage`, carried, relocated, superseded,
tombstoned and replicated as they are. Payload, little-endian: magic `PDC1`,
the codebook id (u64), the identity of the `WideQSig` record the codes name
(origin u64, oseq u64), the token count (u32), then a u16 code a token. Codes
are valid while both still name what is installed: the codebook's id is the
installed one's and the record named is the stream's current signature
window. A rewritten window, or a replaced codebook, leaves them stale, and
they are read as absent until they are named again.

**They are named at the seal** (`scheduler::seal_codes`), on the scheduler
thread where the arena lives: the seal holds the window's signatures already,
so naming them is one naming on the card (§2.1) and reads nothing from the
log. A turn's codes follow its window into the queued writes as the record
naming the window identity just minted (`Conversation::enqueue_wide_q_sigs`); a
knowledge-base member's are held with its signatures and written straight
after them, under the identity minted at that append
(`Conversation::write_held_section_sigs`). Either is written by the member
that wrote the window, so a turn is named once in the cluster and every other
member receives its codes by replication. No other thread writes them.

There is no backfill: a turn sealed before codes were kept, a window adopted
by another turn (written again under a new record), and one sealed while the
arena held no codebook are read without codes, and their readers name them
(§2.1) — a read never writes — until they are sealed again.

## 3. Readers, and a turn several read

Each scan segment carries its `keep` from the reading policy:

- a belief group's content competitions: `scan.gallery_keep`;
- its calibration competition: `scan.calibration_gallery_keep`;
- a collection (tools): its policy's `scan.gallery_keep`;
- the three-phase selection's lock (`docs/provenance_selection_v2.md` §9.10):
  `three_phase::formulas::LOCK_KEEP`, two per code — the content's keep, so
  the knowledge base is held once. Its run over a section is over the
  section's kept tokens, packed in order. Phases 2 and 3 read every token of
  the sections they read from pages staged for their launch, never from the
  gallery, so they widen nothing it holds.

YAML: `gallery_keep: all` or `gallery_keep: 1` (tokens per code), likewise
`calibration_gallery_keep`. Default `all`.

zend's schema (`zend/src/prompts/projection.yaml`) sets `default_policy:`
to two per code for content and calibration questions alike, so every
layer inherits it, and the tool catalog back to `all`. Measured on
BlackWorld (2026-10-29):

| reader | per code | result |
|---|---|---|
| `code_reading` content, the daemon's own overlay (scan route) | 1 | R@1 / R@10 / MRR 0.363 / 0.668 / 0.454 against 0.362 / 0.683 / 0.462 |
| same | **2** | **0.370 / 0.698 / 0.471** |
| same, calibration questions too | **2** | **0.372 / 0.702 / 0.473** |
| tool catalog (32 project asks) | 2 | hit@1 / hit@3 / MRR 0.750 / 0.812 / 0.808 |
| same | all | 0.781 / 0.844 / 0.831 |
| dialogue (selected turns of the 32 asks) | 2 | every ask's selection identical to `all` |

`code_reading`'s 5,636 resident turns held 3.01 GiB of pages with every
token and 1.12 GiB at two per code. The tool catalog's turns are nearly all
one page whatever is dropped, so keeping them whole costs almost nothing.

Keeps **cover** like fold groups do: `All` covers everything, more per code
covers fewer. A resident turn serves a read whose keep its own covers; one
held narrower is uploaded again under the union. A turn's keep is therefore
never narrower than any reader's — a reader never sees fewer tokens than it
asked for — and a turn two readers read under different keeps settles on the
wider once both have read it. The index fingerprint includes each segment's
keep, so an index over a turn's kept tokens never stands in for a reader
asking for more.

A keep with no codebook trained holds every token and is recorded as `All`.

The overlay is the arena's: a host scan (no CUDA) reads every token.

## 4. The scan route

`POST /v1/substrate/zend/scan` takes `per_code` (absent or `0` for every
token), so the offline gates measure the overlay on the daemon's own arena.
The chunk-exclusion learn scans under the live keeps.
