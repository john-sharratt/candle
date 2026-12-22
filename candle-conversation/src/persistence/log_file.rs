//! The append-only redo-log file.
//!
//! A single pre-grown file: a 4 KB superblock followed by 4 KB-aligned
//! records. Writes are buffered into a group-commit staging buffer and
//! flushed as one sequential write; `commit` additionally `fsync`s for
//! durability. Records are never rewritten in place — only the
//! superblock is (file identity, format version, and the advisory
//! `HeaderIndex` hint recovery anchors its backward chain on).
//!
//! **Nothing goes through the page cache** ([`UnbufferedFile`]). The log
//! grows by gigabytes a conversation and is read back cold, if at all, so a
//! cached copy of it is RAM taken from the expert tiers for nothing — and a
//! cached handle open on the file serialises the cold-load path's direct reads
//! of it. Every write is whole sectors from an aligned buffer: records and the
//! superblock are already 4 KB-aligned in the file, and the bytes are staged
//! aligned. Every read rounds out to whole sectors.

use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;

use super::aligned_stage::AlignedStage;
use super::record::{crc32, decode_record, verify_record_crc, Record, ALIGN};
use super::{PersistenceError, Result};
use candle::direct_io::{AlignedScratch, DirectFile};
use candle::direct_write::{Access, UnbufferedFile};

/// The aligned window every unbuffered transfer streams through — a record
/// written from its parts ([`LogFile::append_parts`]), a flush, a read: a 65 MB
/// recurrent snapshot moves in pieces of this, so the scratch is one window,
/// never a buffer the size of the largest transfer.
const PARTS_WINDOW: usize = 4 << 20;

/// Size of the file superblock — the first block, holding file identity,
/// the format version, and the latest `HeaderIndex` hint.
pub const SUPERBLOCK_SIZE: u64 = 4096;

/// File-level magic — ASCII `"SLOG"`, little-endian. Distinct from the
/// per-record magic.
pub const FILE_MAGIC: u32 = 0x474f_4c53;

/// On-disk file-format version.
///
/// Bumped to `2` for the per-half turn split — `TurnDecl` gained the
/// `user_content_start` / `user_content_end` / `assistant_content_start`
/// content boundaries and reload semantics changed to window the turn's
/// content halves out of the in-memory `TurnEntryData`.  Old (v1) logs
/// are rejected on open, forcing a clean rebuild rather than silently
/// loading pre-split records into the new substrate shape.
///
/// Bumped to `3` when Q0_V K blocks moved to the K codebook. Earlier logs
/// sealed every Q0_V block, K included, with the V codebook, and their
/// records carry no codebook tag. Decoding those K bytes with the K codebook
/// gives plausible but wrong keys with no error, so v2 logs are rejected on
/// open.
pub const FILE_FORMAT_VERSION: u32 = 3;

/// The file is grown ahead in extents of this size so appends write into
/// already-allocated space — one `set_len` per extent instead of per record.
/// 64 MiB keeps grow syscalls rare even filling a multi-GiB segment at NVMe
/// bandwidth (a 4 GiB segment grows ~64 times, not ~4096). The only cost of a
/// large extent is a transient over-allocated tail on the *active* segment;
/// `seal_and_rotate` truncates that tail to the logical end when the segment
/// seals, so sealed segments never carry the slack on disk.
const GROW_EXTENT: u64 = 64 << 20;

/// The extent used until the file has passed [`GROW_EXTENT`].
///
/// **A log that never seals never gives its tail back.** The note above is true
/// of a segment that reaches `seal_and_rotate`, and every *long-lived* log does.
/// A throwaway does not: an ephemeral conversation, a test substrate, a
/// summarisation scratch log writes one record and is abandoned — and paid a
/// full 64 MiB for it, because the very first byte rounded up to a whole
/// extent.
///
/// Measured on this machine: 15,823 orphaned temp directories in `%TEMP%`, most
/// of them one 64 MiB file holding a few kilobytes of records. 467 GB, which
/// was half the disk.
///
/// Growing in 1 MiB steps until the file is itself 64 MiB costs 64 extra
/// `set_len` calls spread over the first 64 MiB of a segment — against the 64 a
/// 4 GiB segment already pays, and against nothing at all for the throwaways,
/// which now cost what they use. The rarity argument the constant above rests
/// on is a claim about *large* files, and it is untouched.
const INITIAL_EXTENT: u64 = 1 << 20;

/// Decoded superblock contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Superblock {
    pub format_version: u32,
    /// `(offset, padded_size)` of the newest committed `HeaderIndex`
    /// record — the anchor of recovery's backward digest chain (§5.6).
    /// `(0, 0)` means no index has been written. A **hint**, not
    /// authoritative: recovery validates the record it points at and
    /// falls back to the full forward walk on any mismatch, so a stale
    /// or garbage value (including the retired checkpoint offset that
    /// logs written by earlier builds carry in these bytes, with a
    /// zero size alongside it) costs a fallback, never corruption.
    pub last_index: (u64, u64),
}

impl Superblock {
    fn encode(&self) -> [u8; SUPERBLOCK_SIZE as usize] {
        let mut b = [0u8; SUPERBLOCK_SIZE as usize];
        b[0..4].copy_from_slice(&FILE_MAGIC.to_le_bytes());
        b[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        b[8..16].copy_from_slice(&self.last_index.0.to_le_bytes());
        b[16..24].copy_from_slice(&self.last_index.1.to_le_bytes());
        // Bytes 24..SUPERBLOCK_SIZE-4 are reserved (zero). They are
        // covered by the CRC, so a reader validates whatever a writer
        // put there without interpreting it.
        let crc = crc32(&b[0..SUPERBLOCK_SIZE as usize - 4]);
        b[SUPERBLOCK_SIZE as usize - 4..].copy_from_slice(&crc.to_le_bytes());
        b
    }

    fn decode(b: &[u8]) -> Result<Superblock> {
        if b.len() < SUPERBLOCK_SIZE as usize {
            return Err(PersistenceError::Truncated {
                need: SUPERBLOCK_SIZE as usize,
                have: b.len(),
            });
        }
        let magic = u32::from_le_bytes(b[0..4].try_into().unwrap());
        if magic != FILE_MAGIC {
            return Err(PersistenceError::BadMagic {
                expected: FILE_MAGIC,
                found: magic,
            });
        }
        let stored = u32::from_le_bytes(
            b[SUPERBLOCK_SIZE as usize - 4..SUPERBLOCK_SIZE as usize]
                .try_into()
                .unwrap(),
        );
        let computed = crc32(&b[0..SUPERBLOCK_SIZE as usize - 4]);
        if stored != computed {
            return Err(PersistenceError::BadChecksum {
                header: stored,
                computed,
            });
        }
        let format_version = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if format_version != FILE_FORMAT_VERSION {
            return Err(PersistenceError::Corrupt(format!(
                "unsupported log format version {format_version}"
            )));
        }
        let last_index = (
            u64::from_le_bytes(b[8..16].try_into().unwrap()),
            u64::from_le_bytes(b[16..24].try_into().unwrap()),
        );
        Ok(Superblock {
            format_version,
            last_index,
        })
    }
}

/// An open append-only log file.
pub struct LogFile {
    /// Every write and every small read (superblock, single-record lookups,
    /// recovery's walk), unbuffered.
    file: UnbufferedFile,
    /// Aligned staging for what `file` writes and the sectors it reads.
    scratch: AlignedScratch,
    /// The cold-load fast path's handles on the same file
    /// ([`LogFile::direct_file`]): many overlapped ones, so its concurrent
    /// stripe reads queue at the drive together and the NVMe controller DMAs
    /// straight into sector-aligned host scratch.
    ///
    /// Shared (`Arc`) so a cold-load can hold the handle set for its whole
    /// duration without borrowing this `LogFile` — see
    /// [`LogFile::shared_direct`].
    direct: Arc<DirectFile>,
    superblock: Superblock,
    /// Durable logical end — offset where the next record will land.
    write_offset: u64,
    /// Physical file length (pre-grown; always `>= write_offset`).
    allocated: u64,
    /// Group-commit staging buffer — appended records not yet flushed —
    /// sector-aligned, so a flush writes it to `file` as it stands.
    pending: AlignedStage,
    /// Bytes flushed to the file since the last `fsync`: a flush bounds the
    /// staging buffer without being a commit, and the next commit must still
    /// sync them even though nothing is staged.
    unsynced: bool,
    /// When true this handle was opened read-only ([`LogFile::open_read_only`]):
    /// the OS file has no write access and the superblock is never healed on
    /// open, so it is safe to point at a segment another process holds open for
    /// append (e.g. the running daemon's active segment). Every write path
    /// asserts on it.
    read_only: bool,
}

impl LogFile {
    /// Create a fresh log file, writing the superblock. Fails if the path
    /// already exists.
    pub fn create(path: &Path) -> Result<LogFile> {
        let file = UnbufferedFile::open(path, Access::CreateNew)?;
        let superblock = Superblock {
            format_version: FILE_FORMAT_VERSION,
            last_index: (0, 0),
        };
        let direct = Arc::new(DirectFile::open(path)?);
        let mut log = LogFile {
            file,
            scratch: AlignedScratch::new(),
            direct,
            superblock,
            write_offset: SUPERBLOCK_SIZE,
            allocated: 0,
            pending: AlignedStage::new(),
            unsynced: false,
            read_only: false,
        };
        log.grow_to(SUPERBLOCK_SIZE)?;
        log.write_superblock()?;
        log.file.sync_all()?;
        Ok(log)
    }

    /// Open an existing log file and validate its superblock. The write
    /// offset is left at the start of the record region; a recovery pass
    /// must call [`LogFile::set_write_offset`] once the true tail is known.
    ///
    /// The superblock is rewritten on every index flush, so a crash can
    /// tear it. A torn superblock (valid magic, bad CRC) is **self-healed**:
    /// it holds nothing authoritative — only the format version and the
    /// advisory index hint — so it is rewritten fresh with a zero hint and
    /// recovery takes the full-walk path. A wrong magic stays a hard error
    /// (the file isn't a substrate log), and a valid-CRC superblock with an
    /// unsupported version stays a hard error (a genuinely old format).
    pub fn open(path: &Path) -> Result<LogFile> {
        let file = UnbufferedFile::open(path, Access::ReadWrite)?;
        let allocated = file.len()?;
        let direct = Arc::new(DirectFile::open(path)?);
        let mut log = LogFile {
            file,
            scratch: AlignedScratch::new(),
            direct,
            superblock: Superblock {
                format_version: FILE_FORMAT_VERSION,
                last_index: (0, 0),
            },
            write_offset: SUPERBLOCK_SIZE,
            allocated,
            pending: AlignedStage::new(),
            unsynced: false,
            read_only: false,
        };
        let head = log.read_at(0, SUPERBLOCK_SIZE as usize)?;
        match Superblock::decode(&head) {
            Ok(sb) => log.superblock = sb,
            Err(PersistenceError::BadChecksum { .. }) => {
                tracing::warn!(
                    "torn superblock (magic valid, CRC mismatch) — rewriting it; \
                     recovery falls back to the full walk"
                );
                log.write_superblock()?;
                log.file.sync_data()?;
            }
            Err(e) => return Err(e),
        }
        Ok(log)
    }

    /// Open an existing log for inspection **without any write access**. The OS
    /// handle is read-only and the superblock is never healed on open, so this
    /// is safe to point at a live segment another process holds open for append
    /// (e.g. the running daemon's active segment) — it cannot race the writer's
    /// superblock or truncate a tail out from under it.
    ///
    /// A torn superblock (valid magic, bad CRC) is **not** rewritten: its hint
    /// is treated as absent, exactly as the healed hint would be, so reads that
    /// need the tail take the full-walk path. A wrong magic, or a valid-CRC
    /// superblock with an unsupported version, is still a hard error — same as
    /// [`LogFile::open`]. Every write path on the returned handle asserts.
    pub fn open_read_only(path: &Path) -> Result<LogFile> {
        let file = UnbufferedFile::open(path, Access::ReadOnly)?;
        let allocated = file.len()?;
        let direct = Arc::new(DirectFile::open(path)?);
        let mut log = LogFile {
            file,
            scratch: AlignedScratch::new(),
            direct,
            superblock: Superblock {
                format_version: FILE_FORMAT_VERSION,
                last_index: (0, 0),
            },
            write_offset: SUPERBLOCK_SIZE,
            allocated,
            pending: AlignedStage::new(),
            unsynced: false,
            read_only: true,
        };
        let head = log.read_at(0, SUPERBLOCK_SIZE as usize)?;
        match Superblock::decode(&head) {
            Ok(sb) => log.superblock = sb,
            // Torn superblock: leave the zero-hint default. We cannot — and must
            // not — rewrite it under the live writer; recovery takes the full walk.
            Err(PersistenceError::BadChecksum { .. }) => {}
            Err(e) => return Err(e),
        }
        Ok(log)
    }

    /// The cache-bypassing read handle on this log. Used by the
    /// cold-load fast path to submit stripe reads in parallel via
    /// [`DirectFile::read_stripes_concurrent`].
    pub fn direct_file(&self) -> &DirectFile {
        &self.direct
    }

    /// A shared owner of this log's cache-bypassing handle set. The handles
    /// stay open for as long as any owner holds them, independently of this
    /// `LogFile` — which is what lets a cold-load keep reading a segment the
    /// read pool has since let go of.
    pub fn shared_direct(&self) -> Arc<DirectFile> {
        Arc::clone(&self.direct)
    }

    /// The decoded superblock.
    pub fn superblock(&self) -> Superblock {
        self.superblock
    }

    /// The logical end of what is written to the file — the offset the next
    /// staged record follows. Durable only once a commit has synced it: a
    /// flush writes without syncing ([`Self::needs_commit`]).
    pub fn write_offset(&self) -> u64 {
        self.write_offset
    }

    /// Physical (pre-grown) file length.
    pub fn allocated_len(&self) -> u64 {
        self.allocated
    }

    /// Set the write offset — used by recovery once the true tail is known.
    /// Any pre-grown bytes beyond it are free space, overwritten by appends.
    pub fn set_write_offset(&mut self, offset: u64) {
        assert!(
            offset >= SUPERBLOCK_SIZE,
            "write offset is inside the superblock"
        );
        assert!(
            self.pending.is_empty(),
            "set_write_offset with un-flushed records"
        );
        self.write_offset = offset;
    }

    /// Read `len` bytes at `offset`. Errors if the file does not hold that
    /// many bytes there.
    pub fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; len];
        self.read_into(offset, &mut buf)?;
        Ok(buf)
    }

    /// Fill `dest` from `offset`, through the whole sectors around it, a
    /// [`PARTS_WINDOW`] at a time — so the scratch stays one window, however
    /// large a cold load's stripe is.
    ///
    /// **A read of a staged record flushes it first.** [`Self::stage`] hands
    /// out a record's offset before its bytes reach the file, and the index
    /// takes that offset at once: a turn's index page is settled at its
    /// location the moment it is appended. The file past `write_offset` is
    /// pre-grown zeros, so read before the flush, the record was indexed but
    /// unreadable — "expected JSON header starting with '{', found 0x00" —
    /// until the next commit. The flush writes without syncing, and only when
    /// the read reaches into what is staged.
    fn read_into(&mut self, offset: u64, dest: &mut [u8]) -> Result<()> {
        if offset + dest.len() as u64 > self.write_offset {
            self.flush()?;
        }
        let need = dest.len();
        for (i, piece) in dest.chunks_mut(PARTS_WINDOW).enumerate() {
            let at = offset + (i * PARTS_WINDOW) as u64;
            self.file
                .read_span(at, piece, &mut self.scratch)
                .map_err(|e| {
                    if e.kind() == ErrorKind::UnexpectedEof {
                        PersistenceError::Truncated { need, have: 0 }
                    } else {
                        PersistenceError::Io(e)
                    }
                })?;
        }
        Ok(())
    }

    /// Write `bytes` — whole sectors — at `offset`, through the aligned
    /// scratch a [`PARTS_WINDOW`] at a time, so the scratch stays one window
    /// however much a flush writes.
    fn write_aligned(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        for (i, piece) in bytes.chunks(PARTS_WINDOW).enumerate() {
            self.scratch.ensure(piece.len())?;
            let buf = self.scratch.as_mut_slice(piece.len());
            buf.copy_from_slice(piece);
            self.file
                .write_at(offset + (i * PARTS_WINDOW) as u64, buf)?;
        }
        Ok(())
    }

    /// Stage one already-encoded, 4 KB-aligned record into the group-commit
    /// buffer. Returns the file offset the record will occupy once flushed.
    pub fn stage(&mut self, record_bytes: &[u8]) -> u64 {
        assert!(!self.read_only, "stage on a read-only LogFile");
        assert!(
            record_bytes.len().is_multiple_of(ALIGN),
            "record bytes must be 4 KB-aligned"
        );
        let offset = self.write_offset + self.pending.len() as u64;
        self.pending.extend_from_slice(record_bytes);
        offset
    }

    /// Write one record straight to the file from its parts — `head`, the
    /// payload slices in order, then `pad` zero bytes — and return the offset it
    /// occupies. Anything staged is flushed first, so records land in append
    /// order. Like [`Self::flush`], this writes without syncing: the record is
    /// durable at the next [`Self::commit`].
    ///
    /// For a record large enough that copying it into the group-commit buffer
    /// would cost more than the buffer saves: a ~65 MB recurrent snapshot goes
    /// from the caller's slices to the file through an aligned window of
    /// [`PARTS_WINDOW`], never a buffer its own size.
    pub fn append_parts(&mut self, head: &[u8], payload: &[&[u8]], pad: usize) -> Result<u64> {
        assert!(!self.read_only, "append_parts on a read-only LogFile");
        let total = head.len() + payload.iter().map(|p| p.len()).sum::<usize>() + pad;
        assert!(
            total.is_multiple_of(ALIGN),
            "record bytes must be 4 KB-aligned"
        );
        assert!(pad < ALIGN, "padding only fills the record's last sector");
        self.flush()?;
        let offset = self.write_offset;
        self.grow_to(offset + total as u64)?;
        let window = total.min(PARTS_WINDOW);
        self.scratch.ensure(window)?;
        // Whole windows out as they fill; the last is the record's tail, a
        // whole number of sectors since the record is.
        let zeros = [0u8; ALIGN];
        let parts = std::iter::once(head)
            .chain(payload.iter().copied())
            .chain(std::iter::once(&zeros[..pad]));
        let (mut filled, mut at) = (0usize, offset);
        for mut part in parts {
            while !part.is_empty() {
                let n = part.len().min(window - filled);
                self.scratch.as_mut_slice(window)[filled..filled + n].copy_from_slice(&part[..n]);
                filled += n;
                part = &part[n..];
                if filled == window {
                    self.file.write_at(at, self.scratch.as_slice(window))?;
                    at += window as u64;
                    filled = 0;
                }
            }
        }
        if filled > 0 {
            self.file.write_at(at, self.scratch.as_slice(filled))?;
        }
        self.write_offset = offset + total as u64;
        self.unsynced = true;
        Ok(offset)
    }

    /// Bytes currently staged but not yet flushed.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Flush the group-commit buffer to the file as one sequential write.
    /// Does not `fsync` — see [`LogFile::commit`].
    ///
    /// Nothing staged is a no-op on any handle, read-only included: a
    /// read-only handle can never have staged anything ([`LogFile::stage`]
    /// asserts), so only a real write reaches the read-only assert.
    pub fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        assert!(!self.read_only, "flush on a read-only LogFile");
        let end = self.write_offset + self.pending.len() as u64;
        self.grow_to(end)?;
        // Straight from the staging buffer, which is sector-aligned, in
        // windows of `PARTS_WINDOW`: each starts a whole number of windows past
        // the aligned base, so it is aligned too.
        for (i, piece) in self.pending.as_slice().chunks(PARTS_WINDOW).enumerate() {
            self.file
                .write_at(self.write_offset + (i * PARTS_WINDOW) as u64, piece)?;
        }
        self.write_offset = end;
        self.pending.clear();
        self.unsynced = true;
        Ok(())
    }

    /// Whether a commit has anything to do: records staged, or flushed and not
    /// yet synced.
    pub fn needs_commit(&self) -> bool {
        !self.pending.is_empty() || self.unsynced
    }

    /// Flush and `fsync` — the group-commit durability boundary.
    ///
    /// A read-only handle has nothing to make durable and no write access to
    /// `fsync` with (Windows refuses `FlushFileBuffers` on a read-only
    /// handle), so its commit is the empty flush alone.
    pub fn commit(&mut self) -> Result<()> {
        self.flush()?;
        if self.read_only {
            return Ok(());
        }
        self.file.sync_data()?;
        self.unsynced = false;
        Ok(())
    }

    /// Record the newest committed `HeaderIndex` location in the
    /// superblock and persist it. Called after the index record's bytes
    /// are durably committed, so the hint never points past the flushed
    /// region on an ordered-write device; recovery tolerates a stale or
    /// dangling hint either way (full-walk fallback).
    pub fn set_last_index(&mut self, last_index: (u64, u64)) -> Result<()> {
        self.superblock.last_index = last_index;
        self.write_superblock()?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Physically truncate the file to `len` (used by recovery after a torn
    /// tail, and by compaction).
    pub fn truncate_to(&mut self, len: u64) -> Result<()> {
        assert!(!self.read_only, "truncate_to on a read-only LogFile");
        self.file.set_len(len)?;
        self.allocated = len;
        if self.write_offset > len {
            self.write_offset = len.max(SUPERBLOCK_SIZE);
        }
        Ok(())
    }

    fn write_superblock(&mut self) -> Result<()> {
        assert!(!self.read_only, "write_superblock on a read-only LogFile");
        let bytes = self.superblock.encode();
        self.write_aligned(0, &bytes)
    }

    /// Grow the physical file so it holds at least `end` bytes, rounding up
    /// to the next extent.
    ///
    /// The extent is [`INITIAL_EXTENT`] until the file has passed
    /// [`GROW_EXTENT`], and [`GROW_EXTENT`] thereafter — so a log that writes a
    /// few kilobytes and is then abandoned costs a megabyte rather than 64, and
    /// a segment being filled at NVMe bandwidth still grows ~64 times rather
    /// than ~4096. See [`INITIAL_EXTENT`] for what the flat 64 MiB cost.
    fn grow_to(&mut self, end: u64) -> Result<()> {
        assert!(!self.read_only, "grow_to on a read-only LogFile");
        if end <= self.allocated {
            return Ok(());
        }
        let extent = if end <= GROW_EXTENT {
            INITIAL_EXTENT
        } else {
            GROW_EXTENT
        };
        let target = end.div_ceil(extent) * extent;
        self.file.set_len(target)?;
        self.allocated = target;
        Ok(())
    }
}

/// Read-only random access over a log's bytes — implemented by [`LogFile`]
/// and by an in-memory `&[u8]` so the walker and recovery can be tested
/// without touching disk.
pub trait LogSource {
    /// Read `len` bytes at `offset`, or an error if unavailable.
    fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>>;
    /// Read `dest.len()` bytes at `offset` directly into `dest` — the
    /// batched cold-read path calls this once per stripe so a single
    /// reusable scratch buffer absorbs the whole turn's records.
    fn read_into(&mut self, offset: u64, dest: &mut [u8]) -> Result<()>;
    /// Total readable length.
    fn size(&mut self) -> Result<u64>;
}

impl LogSource for LogFile {
    fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        LogFile::read_at(self, offset, len)
    }

    fn read_into(&mut self, offset: u64, dest: &mut [u8]) -> Result<()> {
        LogFile::read_into(self, offset, dest)
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.file.len()?)
    }
}

/// An in-memory log image — a superblock-prefixed byte buffer — for tests.
pub struct MemLog {
    pub bytes: Vec<u8>,
}

impl MemLog {
    /// A `MemLog` whose superblock is valid and whose record region is `records`.
    pub fn with_records(records: &[u8]) -> MemLog {
        let sb = Superblock {
            format_version: FILE_FORMAT_VERSION,
            last_index: (0, 0),
        };
        let mut bytes = sb.encode().to_vec();
        bytes.extend_from_slice(records);
        MemLog { bytes }
    }
}

impl LogSource for MemLog {
    fn read_at(&mut self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let start = offset as usize;
        let end = start + len;
        if end > self.bytes.len() {
            return Err(PersistenceError::Truncated {
                need: len,
                have: self.bytes.len().saturating_sub(start),
            });
        }
        Ok(self.bytes[start..end].to_vec())
    }

    fn read_into(&mut self, offset: u64, dest: &mut [u8]) -> Result<()> {
        let start = offset as usize;
        let end = start + dest.len();
        if end > self.bytes.len() {
            return Err(PersistenceError::Truncated {
                need: dest.len(),
                have: self.bytes.len().saturating_sub(start),
            });
        }
        dest.copy_from_slice(&self.bytes[start..end]);
        Ok(())
    }

    fn size(&mut self) -> Result<u64> {
        Ok(self.bytes.len() as u64)
    }
}

/// Read, decode, and CRC-verify the whole record at `offset`.
/// `record_size` is the exact padded on-disk size from a `RecordLoc` /
/// `ChunkLoc` — captured at walk time or write time. Single read, no
/// probe. In a `crc-check` build, bit-rot in the payload surfaces here as
/// `BadChecksum` — the random-access reads this serves (singletons, tokens,
/// signatures, compaction's live-set copy) all consume the payload
/// immediately.
///
/// Returns an owned [`Record`] — the on-disk bytes go out of scope at
/// return time. Callers on the hot path that want to read the payload
/// in place should use the borrowed [`decode_record`] against their
/// own buffer instead of going through this convenience wrapper.
pub fn read_record_at(src: &mut dyn LogSource, offset: u64, record_size: u64) -> Result<Record> {
    let bytes = src.read_at(offset, record_size as usize)?;
    let (header, payload, _) = decode_record(&bytes)?;
    verify_record_crc(&header, payload)?;
    Ok(Record {
        header,
        payload: payload.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::record::{encode_record, record_head, RecordHeader, RecordType};
    use std::fs::OpenOptions;

    /// A log file path in the temp directory, removed when the guard drops —
    /// whether the test returns or panics.
    ///
    /// **A test's file is the test's to delete.** A bare path left the deletion
    /// to the test's last line, which a failing assert never reaches, and to a
    /// test that remembered: `a_large_log_still_grows_in_whole_extents` grows
    /// its log past 64 MiB and kept no path to delete it by, so every run left
    /// 128 MiB in `%TEMP%` — 24 GB of them before anyone looked.
    struct TmpLog(std::path::PathBuf);

    impl std::ops::Deref for TmpLog {
        type Target = std::path::Path;
        fn deref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl AsRef<std::path::Path> for TmpLog {
        fn as_ref(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TmpLog {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn tmp_path(tag: &str) -> TmpLog {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("kvtier_logfile_{tag}_{nanos}.log"));
        TmpLog(p)
    }

    /// The guard removes its file on drop, whatever the test did with it.
    #[test]
    fn a_test_log_is_removed_when_its_guard_drops() {
        let kept = {
            let path = tmp_path("guard");
            std::fs::write(&path, b"x").expect("write");
            assert!(path.exists());
            path.to_path_buf()
        };
        assert!(!kept.exists(), "{kept:?} outlived its guard");
    }

    /// **A log that writes a few bytes costs a few bytes, not 64 MiB.**
    ///
    /// The extent was a flat 64 MiB, and the note on `GROW_EXTENT` justified the
    /// slack by saying `seal_and_rotate` truncates it — which is true of a
    /// segment that seals and false of every throwaway. An ephemeral
    /// conversation, a test substrate, a summarisation scratch log writes one
    /// record and is abandoned, paying 64 MiB for it. 15,823 of them had
    /// accumulated in `%TEMP%` on this machine: 467 GB, half the disk.
    #[test]
    fn a_tiny_log_does_not_preallocate_a_whole_grow_extent() {
        let path = tmp_path("small_extent");
        {
            let mut log = LogFile::create(&path).expect("create");
            log.stage(&rec(1, 0, &[7u8; 128]));
            log.flush().expect("flush");
            log.commit().expect("commit");
        }
        let on_disk = std::fs::metadata(&path).expect("stat").len();
        assert!(
            on_disk <= INITIAL_EXTENT,
            "a {on_disk}-byte log preallocated past the initial extent — every abandoned \
             throwaway costs this much forever"
        );
        assert!(
            on_disk < GROW_EXTENT,
            "still rounding up to the full 64 MiB extent"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// And a file that has genuinely grown past the extent keeps the large one,
    /// so the syscall-rarity argument the constant rests on still holds.
    #[test]
    fn a_large_log_still_grows_in_whole_extents() {
        let path = tmp_path("large_extent");
        let mut log = LogFile::create(&path).expect("create");
        // Ask for a byte past the boundary: the target must land on a 64 MiB
        // multiple, not a 1 MiB one.
        log.grow_to(GROW_EXTENT + 1).expect("grow");
        assert_eq!(log.allocated, GROW_EXTENT * 2);
    }

    // A generic metadata record for exercising the read/CRC plumbing. Uses
    // `Tokens` (crc32 over the whole payload) so the raw test payloads need not
    // be valid `ChunkPayload` encodings — `Chunk` records verify a golden over
    // their decoded KV slice instead.
    fn rec(stream_id: u64, chunk_index: u64, payload: &[u8]) -> Vec<u8> {
        let header = RecordHeader {
            record_type: RecordType::Tokens,
            format: 0,
            payload_len: payload.len() as u64,
            crc: 0, // overwritten by encode_record
            stream_id,
            chunk_index,
            token_count: 0,
            ..RecordHeader::NONE
        };
        encode_record(&header, payload)
    }

    #[test]
    fn create_open_roundtrip() {
        let path = tmp_path("create_open");
        {
            let log = LogFile::create(&path).unwrap();
            assert_eq!(log.write_offset(), SUPERBLOCK_SIZE);
            assert_eq!(log.superblock().format_version, FILE_FORMAT_VERSION);
        }
        {
            let log = LogFile::open(&path).unwrap();
            assert_eq!(log.superblock().format_version, FILE_FORMAT_VERSION);
        }
        std::fs::remove_file(&path).ok();
    }

    /// **A flush is not a commit**: what it wrote is still owed an `fsync`, so
    /// the log still needs a commit with nothing staged — the next group
    /// commit must not skip it — and only the commit settles it.
    #[test]
    fn a_flush_leaves_a_commit_owed() {
        let path = tmp_path("flush_owed");
        let mut log = LogFile::create(&path).unwrap();
        assert!(!log.needs_commit(), "a fresh log owes nothing");
        log.stage(&rec(1, 0, b"x"));
        assert!(log.needs_commit());
        log.flush().unwrap();
        assert_eq!(log.pending_len(), 0);
        assert!(log.needs_commit(), "flushed, not synced");
        log.commit().unwrap();
        assert!(!log.needs_commit());
        std::fs::remove_file(&path).ok();
    }

    /// **A record written from its parts lands after what was staged, byte for
    /// byte the record `encode_record` would have built.** The staged record is
    /// flushed first so the file keeps append order, and the parts record is
    /// owed a commit like any write-through.
    #[test]
    fn a_record_appended_from_parts_follows_the_staged_ones_byte_for_byte() {
        let path = tmp_path("append_parts");
        let staged = rec(1, 0, b"first");
        let header = RecordHeader {
            record_type: RecordType::Tokens,
            format: 0,
            payload_len: 11,
            crc: 0,
            stream_id: 2,
            chunk_index: 0,
            token_count: 0,
            ..RecordHeader::NONE
        };
        let parts: [&[u8]; 3] = [b"abc", b"", b"defghijk"];
        let joined = encode_record(&header, b"abcdefghijk");
        {
            let mut log = LogFile::create(&path).unwrap();
            log.stage(&staged);
            let head = record_head(&header, &parts);
            let at = log.append_parts(&head.line, &parts, head.pad).unwrap();
            assert_eq!(at, SUPERBLOCK_SIZE + staged.len() as u64);
            assert_eq!(log.pending_len(), 0, "the staged record went first");
            assert_eq!(
                log.write_offset(),
                SUPERBLOCK_SIZE + (staged.len() + joined.len()) as u64
            );
            assert!(log.needs_commit());
            log.commit().unwrap();
        }
        let mut log = LogFile::open(&path).unwrap();
        assert_eq!(log.read_at(SUPERBLOCK_SIZE, staged.len()).unwrap(), staged);
        assert_eq!(
            log.read_at(SUPERBLOCK_SIZE + staged.len() as u64, joined.len())
                .unwrap(),
            joined
        );
        drop(log);
        std::fs::remove_file(&path).ok();
    }

    /// **A staged record reads back before any flush.** Its offset is handed
    /// out at `stage`, and the index takes it at once; read from the file
    /// alone, the pre-grown bytes there were zeros.
    #[test]
    fn a_staged_record_reads_back_before_any_flush() {
        let path = tmp_path("stage_read");
        let r0 = rec(1, 0, b"flushed");
        let r1 = rec(1, 1, b"staged-only");
        let mut log = LogFile::create(&path).unwrap();
        let off0 = log.stage(&r0);
        log.flush().unwrap();
        let off1 = log.stage(&r1);
        assert_eq!(log.pending_len(), r1.len(), "r1 is staged, not written");
        assert_eq!(log.read_at(off1, r1.len()).unwrap(), r1);
        assert_eq!(log.pending_len(), 0, "the read flushed what it reached");
        assert_eq!(log.read_at(off0, r0.len()).unwrap(), r0);
        // A read that stops short of the staged bytes leaves them staged.
        let off2 = log.stage(&rec(1, 2, b"later"));
        assert_eq!(log.read_at(off0, r0.len()).unwrap(), r0);
        assert!(log.pending_len() > 0);
        assert!(off2 > off1);
        drop(log);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn stage_flush_commit_and_read_back() {
        let path = tmp_path("stage_flush");
        let r0 = rec(1, 0, b"first");
        let r1 = rec(1, 1, b"second-record-payload");
        {
            let mut log = LogFile::create(&path).unwrap();
            let off0 = log.stage(&r0);
            let off1 = log.stage(&r1);
            assert_eq!(off0, SUPERBLOCK_SIZE);
            assert_eq!(off1, SUPERBLOCK_SIZE + r0.len() as u64);
            assert_eq!(log.pending_len(), r0.len() + r1.len());
            log.commit().unwrap();
            assert_eq!(log.pending_len(), 0);
            assert_eq!(
                log.write_offset(),
                SUPERBLOCK_SIZE + (r0.len() + r1.len()) as u64
            );
        }
        {
            let mut log = LogFile::open(&path).unwrap();
            let back0 = log.read_at(SUPERBLOCK_SIZE, r0.len()).unwrap();
            assert_eq!(back0, r0);
            let back1 = log
                .read_at(SUPERBLOCK_SIZE + r0.len() as u64, r1.len())
                .unwrap();
            assert_eq!(back1, r1);
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn pre_grow_keeps_logical_length_correct() {
        let path = tmp_path("pregrow");
        let r = rec(2, 0, b"x");
        {
            let mut log = LogFile::create(&path).unwrap();
            // Physical file is grown ahead by a whole extent up front — the
            // *initial* one, since the file has not yet passed `GROW_EXTENT`.
            // It used to be the full 64 MiB here, which is what made every
            // abandoned throwaway cost 64 MiB; see `INITIAL_EXTENT`.
            assert_eq!(log.allocated_len(), INITIAL_EXTENT);
            log.stage(&r);
            log.commit().unwrap();
            // Logical end is exact, regardless of the pre-grown physical size —
            // which is the property this test is named for, and is unchanged.
            assert_eq!(log.write_offset(), SUPERBLOCK_SIZE + r.len() as u64);
            assert!(log.allocated_len() >= log.write_offset());
        }
        std::fs::remove_file(&path).ok();
    }

    /// Superblocks written by earlier builds carry the retired
    /// checkpoint offset in bytes 8..16 (now the index hint's offset
    /// half) and zeros in 16..24 (its size half). Decode must accept
    /// them — the bogus hint has a zero size, which recovery rejects
    /// into the full-walk fallback.
    #[test]
    fn legacy_checkpoint_bytes_decode_as_a_rejectable_hint() {
        let path = tmp_path("reserved_bytes");
        {
            LogFile::create(&path).unwrap();
        }
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut b = vec![0u8; SUPERBLOCK_SIZE as usize];
            b[0..4].copy_from_slice(&FILE_MAGIC.to_le_bytes());
            b[4..8].copy_from_slice(&FILE_FORMAT_VERSION.to_le_bytes());
            b[8..16].copy_from_slice(&123_456u64.to_le_bytes());
            let crc = crc32(&b[0..SUPERBLOCK_SIZE as usize - 4]);
            b[SUPERBLOCK_SIZE as usize - 4..].copy_from_slice(&crc.to_le_bytes());
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&b).unwrap();
        }
        {
            let log = LogFile::open(&path).unwrap();
            assert_eq!(log.superblock().format_version, FILE_FORMAT_VERSION);
            assert_eq!(log.superblock().last_index, (123_456, 0));
        }
        std::fs::remove_file(&path).ok();
    }

    /// A torn superblock (valid magic, bad CRC — the crash window of the
    /// per-index-flush superblock rewrite) self-heals on open instead of
    /// bricking the log: the hint zeroes out and the records survive.
    #[test]
    fn torn_superblock_self_heals_on_open() {
        let path = tmp_path("torn_sb");
        let r = rec(3, 0, b"survives");
        {
            let mut log = LogFile::create(&path).unwrap();
            log.stage(&r);
            log.commit().unwrap();
            log.set_last_index((SUPERBLOCK_SIZE, r.len() as u64))
                .unwrap();
        }
        // Tear the superblock: flip a byte in the CRC-covered reserved
        // region, leaving the magic + version intact.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(100)).unwrap();
            f.write_all(&[0xFF]).unwrap();
        }
        {
            let mut log = LogFile::open(&path).unwrap();
            assert_eq!(
                log.superblock().last_index,
                (0, 0),
                "healed superblock starts with a zero hint"
            );
            // The record region is untouched.
            let back = log.read_at(SUPERBLOCK_SIZE, r.len()).unwrap();
            assert_eq!(back, r);
            // The healed superblock is durable and writable again.
            log.set_last_index((SUPERBLOCK_SIZE, r.len() as u64))
                .unwrap();
        }
        {
            let log = LogFile::open(&path).unwrap();
            assert_eq!(
                log.superblock().last_index,
                (SUPERBLOCK_SIZE, r.len() as u64)
            );
        }
        std::fs::remove_file(&path).ok();
    }

    /// `open_read_only` on a clean log reads back the superblock hint and every
    /// committed record verbatim, and leaves the file byte-for-byte unchanged.
    #[test]
    fn open_read_only_reads_records_and_hint() {
        let path = tmp_path("ro_clean");
        let r0 = rec(8, 0, b"alpha");
        let r1 = rec(8, 1, b"beta-payload");
        {
            let mut log = LogFile::create(&path).unwrap();
            log.stage(&r0);
            log.stage(&r1);
            log.commit().unwrap();
            log.set_last_index((SUPERBLOCK_SIZE, r0.len() as u64))
                .unwrap();
        }
        let before = std::fs::read(&path).unwrap();
        {
            let mut log = LogFile::open_read_only(&path).unwrap();
            assert_eq!(log.superblock().format_version, FILE_FORMAT_VERSION);
            assert_eq!(
                log.superblock().last_index,
                (SUPERBLOCK_SIZE, r0.len() as u64)
            );
            let back0 = log.read_at(SUPERBLOCK_SIZE, r0.len()).unwrap();
            assert_eq!(back0, r0);
            let back1 = log
                .read_at(SUPERBLOCK_SIZE + r0.len() as u64, r1.len())
                .unwrap();
            assert_eq!(back1, r1);
        }
        assert_eq!(
            std::fs::read(&path).unwrap(),
            before,
            "open_read_only + reads must not modify the file"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The safety property that makes it live-daemon-safe: opening a **torn**
    /// superblock read-only does not heal it — the file is byte-for-byte
    /// identical afterward (whereas [`LogFile::open`] rewrites it in place),
    /// and the records still read back.
    #[test]
    fn open_read_only_never_mutates_torn_superblock() {
        let path = tmp_path("ro_torn");
        let r = rec(7, 0, b"read-only-survives");
        {
            let mut log = LogFile::create(&path).unwrap();
            log.stage(&r);
            log.commit().unwrap();
            log.set_last_index((SUPERBLOCK_SIZE, r.len() as u64))
                .unwrap();
        }
        // Tear the superblock: flip a CRC-covered byte, magic + version intact.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(100)).unwrap();
            f.write_all(&[0xFF]).unwrap();
        }
        let before = std::fs::read(&path).unwrap();
        {
            let mut log = LogFile::open_read_only(&path).unwrap();
            // Torn hint treated as absent, not healed.
            assert_eq!(log.superblock().last_index, (0, 0));
            // Records read back verbatim regardless.
            let back = log.read_at(SUPERBLOCK_SIZE, r.len()).unwrap();
            assert_eq!(back, r);
        }
        assert_eq!(
            std::fs::read(&path).unwrap(),
            before,
            "open_read_only must not heal (write) a torn superblock"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A wrong magic is a hard error under read-only open too, same as `open`.
    #[test]
    fn open_read_only_rejects_wrong_magic() {
        let path = tmp_path("ro_bad_magic");
        {
            LogFile::create(&path).unwrap();
        }
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&[0xFF, 0xFF, 0xFF, 0xFF]).unwrap();
        }
        assert!(LogFile::open_read_only(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    /// An empty flush or commit on a read-only handle is the no-op it is on a
    /// writable one — it used to assert before looking at the staging buffer,
    /// so a commit with nothing to commit panicked — and it leaves the file
    /// byte-for-byte unchanged.
    #[test]
    fn empty_flush_and_commit_on_a_read_only_log_are_no_ops() {
        let path = tmp_path("ro_empty_commit");
        let r = rec(4, 0, b"unchanged");
        {
            let mut log = LogFile::create(&path).unwrap();
            log.stage(&r);
            log.commit().unwrap();
        }
        let before = std::fs::read(&path).unwrap();
        {
            let mut log = LogFile::open_read_only(&path).unwrap();
            log.flush().unwrap();
            log.commit().unwrap();
            assert_eq!(log.pending_len(), 0);
        }
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::remove_file(&path).ok();
    }

    /// Any write path on a read-only handle asserts rather than touching a file
    /// another process may hold open for append.
    #[test]
    #[should_panic(expected = "read-only")]
    fn open_read_only_write_asserts() {
        let path = tmp_path("ro_write_assert");
        {
            LogFile::create(&path).unwrap();
        }
        let mut log = LogFile::open_read_only(&path).unwrap();
        let _ = log.set_last_index((SUPERBLOCK_SIZE, 4096));
    }

    #[test]
    fn last_index_hint_persists_across_reopen() {
        let path = tmp_path("last_index");
        {
            let mut log = LogFile::create(&path).unwrap();
            assert_eq!(log.superblock().last_index, (0, 0));
            log.set_last_index((45_056, 8192)).unwrap();
        }
        {
            let log = LogFile::open(&path).unwrap();
            assert_eq!(log.superblock().last_index, (45_056, 8192));
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn corrupt_superblock_rejected() {
        let path = tmp_path("bad_sb");
        {
            LogFile::create(&path).unwrap();
        }
        // Smash the file magic.
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = OpenOptions::new().write(true).open(&path).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&[0xFF, 0xFF, 0xFF, 0xFF]).unwrap();
        }
        assert!(LogFile::open(&path).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn memlog_source_reads_records() {
        let r0 = rec(5, 0, b"alpha");
        let mut blob = Vec::new();
        blob.extend_from_slice(&r0);
        let mut mem = MemLog::with_records(&blob);
        let record = read_record_at(&mut mem, SUPERBLOCK_SIZE, r0.len() as u64).unwrap();
        assert_eq!(record.header.stream_id, 5);
        assert_eq!(record.header.record_type, RecordType::Tokens);
        assert_eq!(record.payload, b"alpha");
    }

    /// In a `crc-check` build a flipped payload byte surfaces as
    /// `BadChecksum` at the consumption point — `read_record_at`
    /// CRC-verifies every payload it returns. Without the feature the read
    /// returns the bytes as they are.
    #[test]
    fn read_record_at_rejects_payload_bit_rot() {
        let mut r0 = rec(5, 0, b"alpha-payload");
        let newline = r0.iter().position(|&b| b == b'\n').unwrap();
        r0[newline + 1] ^= 0x5A;
        let mut mem = MemLog::with_records(&r0);
        let read = read_record_at(&mut mem, SUPERBLOCK_SIZE, r0.len() as u64);
        if cfg!(feature = "crc-check") {
            let err = read.unwrap_err();
            assert!(
                matches!(err, PersistenceError::BadChecksum { .. }),
                "expected BadChecksum, got {err:?}"
            );
        } else {
            assert_eq!(read.unwrap().payload[0], b'a' ^ 0x5A);
        }
    }
}
