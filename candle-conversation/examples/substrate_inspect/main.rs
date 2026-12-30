//! `substrate_inspect` — an inspector for a substrate redo log, read-only but
//! for its maintenance jobs (`retire-faces`), which write and need the daemon
//! stopped.
//!
//! The substrate persistence layer stores a
//! conversation workspace as an append-only log of content-addressed
//! records under `<workspace>/substrate/substrate.log`. This tool opens
//! such a log read-only and renders it from several angles.
//!
//! ```text
//! cargo run -p candle-conversation --example substrate_inspect -- \
//!     substrate/substrate.log summary
//!
//! Commands:
//!   summary               file + superblock overview, record histogram, live/dead
//!   headers               every record in append order (offset/type/ids/sizes)
//!   streams               per-stream manifest (turns + prompt sections)
//!   sections              prompt sections grouped by name, with per-branch
//!                         content address + KV fingerprint (verifies a
//!                         section-tree's branch variants were sealed distinctly)
//!   chunks  <stream-id>   KV chunk records for a stream (format, sizes, bytes)
//!   tokens  <stream-id>   decode a stream's Tokens record to token ids
//!   meta                  the live ModelKey / Template payloads
//!   recover               what a recovery walk reconstructs (streams + tail)
//!   projections [stream]  per-decode projection composition (the GUI panel data)
//!   tree                  per-timeline summary forest from TreeMetadata records
//!   liveness              maintenance's live/dead count against what it carries,
//!                         by record type and segment (directory target)
//!   reload-check --every N
//!                         every turn recovered as a restart does, timed, and
//!                         one in N compared with itself recovered alone
//!                         (directory target)
//!   completeness --kv-layers N
//!                         turns holding every record they declare, by writer
//!                         (directory target)
//!   retire-faces          WRITES: tombstone every face and run maintenance to
//!                         reclaim them (directory target, daemon stopped)
//!   maintain-check        WRITES: run maintenance over a COPY until it has
//!                         nothing to do and report whatever it did not keep
//!                         (directory target)
//!   export-kept --daemon <zend|npcd> --out <file>
//!                         the kept custom objects as the daemon's export,
//!                         read-only under no model (directory target)
//!   export-cast --out <file>
//!                         npcd's cast and its portraits, read-only under no
//!                         model (directory target)
//!   import --daemon <zend|npcd> [--kept <file>] [--cast <file>]
//!                         WRITES: build a fresh store at the target from the
//!                         two exports (target must not exist, daemon stopped)
//! ```
//!
//! `<stream-id>` accepts decimal or `0x`-prefixed hex (as printed by
//! `streams`).

// Read-only inspector. Its renderers walk per-group / per-token index grids so
// the printed tables line up with the on-disk record layout.
#![allow(
    clippy::needless_range_loop,
    clippy::manual_clamp,
    clippy::manual_checked_ops,
    clippy::manual_is_multiple_of,
    clippy::unnecessary_sort_by,
    clippy::unnecessary_map_or
)]

#[path = "../substrate_inspect/cast.rs"]
mod cast;
#[path = "../substrate_inspect/compact_check.rs"]
mod compact_check;
#[path = "../substrate_inspect/completeness.rs"]
mod completeness;
#[path = "../substrate_inspect/cut_after.rs"]
mod cut_after;
#[path = "../substrate_inspect/faces.rs"]
mod faces;
#[path = "../substrate_inspect/index_q8.rs"]
mod index_q8;
#[path = "../substrate_inspect/kept.rs"]
mod kept;
#[path = "../substrate_inspect/liveness.rs"]
mod liveness;
#[path = "../substrate_inspect/maintain_check.rs"]
mod maintain_check;
#[path = "../substrate_inspect/members.rs"]
mod members;
#[path = "../substrate_inspect/reload_check.rs"]
mod reload_check;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use candle_conversation::persistence::accounting::RecordAccounting;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::persistence::identity::{RecordIdentity, GEN_DETACHED};
use candle_conversation::persistence::log_file::{read_record_at, LogFile, SUPERBLOCK_SIZE};
use candle_conversation::persistence::manifest::{
    decode_conv_state_payload, decode_label_payload, Manifest,
};
use candle_conversation::persistence::record::{
    ChunkPayload, DistillMode, DistillPayload, Record, RecordHeader, RecordType, TombstonePayload,
    TurnCouplingPayload,
};
use candle_conversation::persistence::record_reader::LogFileReader;
use candle_conversation::persistence::recovery;
use candle_conversation::persistence::resume::decode_token_ids;
use candle_conversation::persistence::segment::{SegmentId, FIRST_SEGMENT};
use candle_conversation::persistence::streams::{ContentAddress, StreamDecl, StreamId, TurnDecl};
use candle_conversation::persistence::walker;
use candle_conversation::projection::{
    decode_events, ProjectionEvent, SelectedSection, SystemItem, TimelineId, TurnIndex,
};
use candle_conversation::substrate::{StreamRuntime, Substrate};
use candle_conversation::summary_tree::TurnKind;
use candle_nn::kv_cache::KvFormat;
use serde_json::json;
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(
    name = "substrate_inspect",
    about = "Read-only inspector for a substrate redo log"
)]
struct Cli {
    /// Path to inspect: the `substrate` **directory** (the segmented redo
    /// log) or a single `seg-*.log` / `seg-*.active` segment file. Defaults to
    /// `substrate` under the current directory. For a directory, `summary`
    /// aggregates every segment; the other views open the active segment (pass
    /// a segment file to inspect a specific sealed segment).
    #[arg(short, long, global = true)]
    log: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

/// The default inspect target — `<cwd>/substrate`, the segmented redo-log
/// directory the daemon writes.
fn default_log_path() -> PathBuf {
    use candle_conversation::persistence::SUBSTRATE_DIR;
    PathBuf::from(SUBSTRATE_DIR)
}

#[derive(Subcommand)]
enum Cmd {
    /// File + superblock overview, record histogram, live/dead ratio.
    Summary,
    /// Audit maintenance's liveness count against what it carries: every
    /// record of every segment, by record type and by segment. "Carried,
    /// counted dead" is rewritten by every op and is what makes the store
    /// churn; "counted, not carried" is lost when its segment is dropped.
    /// Directory target only.
    Liveness,
    /// Recover every turn as a restart does, timed, and compare one in `every`
    /// with the same turn recovered by itself. Directory target only.
    ReloadCheck {
        /// One turn in so many is compared.
        #[arg(long, default_value_t = 50)]
        every: usize,
    },
    /// Compact the store and report every stream the substrate stopped holding
    /// or locating chunks of, with its identities. **Rewrites the store**: run
    /// it on a copy. Directory target only.
    CompactCheck,
    /// Run background maintenance until it has nothing to do and report every
    /// value or record it did not keep as it was, prompt branch checkpoints
    /// apart. **Rewrites the store**: run it on a copy. Directory target only.
    MaintainCheck,
    /// Which turns hold every record they declare — tokens and every chunk on
    /// every K/V layer — grouped by the member that wrote them. A writer's own
    /// turns short of chunks were never written to its log, and are a gap no
    /// other member can fetch. Directory target only.
    Completeness {
        /// K/V layer count of the model the store was written by.
        #[arg(long)]
        kv_layers: usize,
    },
    /// Which knowledge-base members a restore would take whole, and which it
    /// would read again — partial, holding no chunk, or holding no tokens.
    /// Directory target only.
    Members {
        /// K/V layer count of the model the store was written by.
        #[arg(long)]
        kv_layers: usize,
    },
    /// Cut the log back to before `origin`'s first record at or after
    /// `from-ms` (wall-clock milliseconds): later segments set aside as
    /// `<name>.cut`, the one it falls in truncated. Prints the plan; **writes
    /// only with `--apply`**, the daemon stopped. Directory target only.
    CutAfter {
        /// The origin whose run is cut: the store's node, in hex.
        #[arg(long)]
        origin: String,
        /// The first wall-clock millisecond of the run.
        #[arg(long)]
        from_ms: u64,
        /// Apply the cut rather than only printing it.
        #[arg(long)]
        apply: bool,
    },
    /// **Writes.** Tombstone every ingest unit's face, then run maintenance
    /// until it has nothing to do: undoes the face backfill that kept a
    /// recurrent snapshot per face. The daemon must be stopped. Directory
    /// target only.
    RetireFaces,
    /// **Writes** (unless `--dry-run`). Rewrite every QSA index this store
    /// holds as `F32` keys as Q8_0 ones — turn and section index pages, and the
    /// index a snapshot or branch checkpoint carries (`docs/qsa_index_q8.md`
    /// §8). A build reads the Q8_0 form only. The daemon must be stopped.
    /// Directory target only.
    MigrateIndexQ8 {
        /// Count what would be rewritten and write nothing.
        #[arg(long)]
        dry_run: bool,
    },
    /// The store's kept custom objects as `daemon`'s export, the lines `GET
    /// /v1/substrate/<daemon>/objects/export` answers — read-only, under no
    /// model, so a store its new model key refuses still exports
    /// (`docs/hit_driven_projection.md` §13.4). Directory target only.
    ExportKept {
        /// The daemon the export names: `zend` or `npcd`.
        #[arg(long)]
        daemon: String,
        /// The file the export is written to.
        #[arg(long)]
        out: PathBuf,
    },
    /// npcd's cast — every character's record and the portraits they name —
    /// read-only, under no model, for a wipe-and-rebuild
    /// (`docs/hit_driven_projection.md` §13.4). Directory target only.
    ExportCast {
        /// The file the export is written to.
        #[arg(long)]
        out: PathBuf,
    },
    /// **Writes.** Build a fresh store at the target from an `export-kept`
    /// and an `export-cast`: the kept objects, then the portraits and every
    /// character verbatim. The target must not exist yet, and the daemon must
    /// be stopped; it binds the store's model at its first open.
    Import {
        /// The daemon the kept export names: `zend` or `npcd`.
        #[arg(long)]
        daemon: String,
        /// An `export-kept` to write.
        #[arg(long)]
        kept: Option<PathBuf>,
        /// An `export-cast` to write.
        #[arg(long)]
        cast: Option<PathBuf>,
    },
    /// Every record in append order: offset, type, ids, sizes.
    Headers,
    /// Report **orphan chunk streams** — streams with KV chunks but no
    /// `StreamDecl` (the daemon's `orphan_chunk_streams`). Shows each orphan's
    /// nature (tokens / sig / projection present ⇒ a real turn that lost its decl;
    /// none ⇒ bare scratch, a tombstoned code_read fork) and the safety check:
    /// whether any orphan chunk record shares a disk location with a LIVE turn
    /// (zero ⇒ reclaiming orphans frees only dead KV). Directory target only.
    Orphans,
    /// **Turn couplings** — the `TurnCoupling` records that join a turn to the
    /// tool response after it, decoded and grouped by timeline.
    ///
    /// `TurnCoupling` carries its timeline in the JSON payload and leaves
    /// `stream_id` zero, so no other view can show it: `headers` prints a row of
    /// zeroes and `summary` only counts them. This decodes the payload, so a
    /// chain's links can actually be read — `from_turn = n` means "turn `n + 1`
    /// is the tool response to turn `n`".
    ///
    /// Cross-references each timeline's tags, so an ingest chain's links are
    /// distinguishable from a dialogue's. Directory target only: couplings are
    /// written before the turn they point at, so a chain's links and its turns
    /// routinely land in different segments.
    Couplings {
        /// Only timelines whose tags contain this substring (e.g. `repo_map`).
        #[arg(long)]
        tag: Option<String>,
        /// Print every timeline rather than a capped sample.
        #[arg(long)]
        all: bool,
    },
    /// Validate the substrate end-to-end (read-only). Two passes: (1) re-verify
    /// EVERY record's CRC — catches disk / torn-write corruption; (2) check every
    /// turn's chunk-count consistency (`layers × chunks_per_layer`) — catches
    /// partial / interrupted writes. Prints a CLEAN / CORRUPTION verdict and
    /// exits non-zero if anything failed.
    Validate {
        /// Override the layer count for the chunk-count check. **Normally
        /// omit it** — the count is derived from the substrate's own turns.
        ///
        /// A turn stream stores `layers × chunks_per_layer` chunks, one
        /// sequence per *KV-bearing* layer — which is not the model's layer
        /// count on a hybrid stack, where only the attention layers hold KV.
        /// This used to default to 48 and reported 350 of 5,046 turns corrupt
        /// on a healthy 109 GB substrate whose real count was 11.
        #[arg(long)]
        layers: Option<usize>,
    },
    /// Per-stream manifest view (turns and prompt sections).
    Streams,
    /// Per-conversation lifecycle, reconstructed the way the substrate does it:
    /// for every timeline carrying a `Label` / `ConvState` / `Distilled` record,
    /// show conv_id, label, the winning `archived` flag with the exact
    /// `(segment,offset)` of the ConvState that set it (and how many ConvState
    /// records exist), the branch it works on in each repository with the
    /// record's header key, and the distill mode if any. Last-writer-wins across
    /// segments in ascending id order — so this answers "why does the reload
    /// think this conversation is archived, and where does that record live".
    Conversations {
        /// Narrow the listing. `key=value` matches the Label's `custom`
        /// metadata — `--filter dir=.` resolves the `repo_map` root, `--filter
        /// path=zend/src/session.rs` a `code_reading` unit — which is how an
        /// ingest conversation is addressed, since it carries no conv_id.
        /// Anything else is a substring test over conv_id, label, the timeline
        /// id (decimal and `0x`-hex), and every metadata key and value.
        ///
        /// Repeatable, and every one must match (AND): `--filter kind=code_read
        /// --filter lang=Markdown` is the Markdown files read.
        #[arg(long)]
        filter: Vec<String>,
        /// Stop after this many matching conversations.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Prompt sections grouped by name, each variant with its content address
    /// (prefix + section hash) and a KV fingerprint. A section-tree's branch
    /// variants share a name and `section_hash` but differ in `prefix_hash` and
    /// KV — this view proves that directly from the persisted bytes.
    Sections,
    /// KV chunk records for one stream.
    Chunks {
        /// Stream id, decimal or `0x`-hex.
        stream_id: String,
        /// Bytes of each chunk's KV blob to hex-preview (0 = none).
        #[arg(long, default_value_t = 16)]
        preview: usize,
    },
    /// Show one stream's `Tokens` record — decoded text by default, using the
    /// tokenizer embedded in the log's `Tokenizer` record.
    Tokens {
        /// Stream id, decimal or `0x`-hex.
        stream_id: String,
        /// Print raw numeric token ids instead of decoded text.
        #[arg(long)]
        ids: bool,
    },
    /// The live `ModelKey` / `Template` payloads.
    Meta,
    /// What a recovery walk reconstructs — stream counts + tail state.
    Recover,
    /// Per-decode projection composition — the same data the GUI's projection
    /// panel draws: for each decoded turn, the throughput plus what provenance
    /// materialized (token buckets) and which system-prompt sections it selected
    /// vs skipped and which conversation turns it pulled in.
    Projections {
        /// One turn stream (decimal or `0x`-hex). Omit to dump every decoded turn.
        stream_id: Option<String>,
        /// Emit ONE JSON object PER EVENT (JSONL) instead of the indented
        /// human view.
        ///
        /// The human view spans many lines per event with no delimiter a text
        /// tool can key on, so `awk`/`grep` pipelines over it infer record
        /// boundaries and get them wrong — two independent passes over the same
        /// dump disagreed by 5.8x on one field, and a section signature was
        /// counted under two mutually exclusive buckets at once. One record per
        /// line removes the guess: every event carries its own timeline, turn,
        /// event index, buckets and per-collection selection.
        #[arg(long)]
        jsonl: bool,
    },
    /// Calibration-quality audit: decode every tagged turn and flag any whose
    /// assistant response never emitted a completed `</tool_call>` — a prompt
    /// that made the model deliberate/refuse instead of calling its tool poisons
    /// that tool's reference signature.
    CalibCheck {
        /// Gallery tag scope (the calibration tag).
        #[arg(long, default_value = "tool")]
        tag: String,
    },
    /// Dump a diffable per-turn calibration baseline, keyed by `tool|prompt`
    /// (stable across rebuilds — stream ids are not), so a decode-built substrate
    /// can be compared token-for-token and sig-for-sig against a prefill-built one
    /// after a rebuild. Each row: key, token count + hash, wide-Q token count +
    /// blob hash + mean popcount. Identical hashes ⇒ identical reproduction.
    CalibBaseline {
        /// Gallery tag scope (the calibration tag).
        #[arg(long, default_value = "tool")]
        tag: String,
        /// Write the TSV baseline to this path (default: stdout).
        #[arg(long)]
        out: Option<String>,
    },
    /// Per-timeline summary forest reconstructed from `TreeMetadata` records:
    /// kind / level / children for every summary node, with peaks flagged.
    Tree {
        /// Restrict to one timeline (raw u64 id, as printed in the header).
        #[arg(long)]
        timeline: Option<u64>,
        /// Decode each summary node's text (and, for a SoT leaf, the source
        /// turn it compresses) so faithfulness can be eyeballed.
        #[arg(long)]
        text: bool,
    },
    /// Per-turn structural audit — the "is the user half actually in the K/V?"
    /// view.  For every turn it cross-references the persisted token_ids length
    /// against the summed chunk `token_count` (the real sealed-KV token count),
    /// the block span, and the content bounds (`user_content_start/end`,
    /// `assistant_content_start`).  Flags any turn whose sealed K/V is shorter
    /// than its token_ids — i.e. the user-message tokens never made it into the
    /// arena, so reprojection re-injects an assistant-only turn.
    TurnAudit {
        /// Restrict to one timeline (raw u64 id, as printed by `streams`).
        #[arg(long)]
        timeline: Option<u64>,
        /// Also decode the user/assistant body slices via the content bounds.
        #[arg(long)]
        text: bool,
    },
    /// Combined linear dump of a whole conversation in one pass: every turn in
    /// append (chronological) order with its forest kind (normal / SoT / SoS),
    /// `no_think`, token + per-layer KV counts, decoded user/assistant text, and
    /// the projection events that ran on it. The union of `streams` + `tree` +
    /// `turn-audit` + `tokens` + `projections`, so a conversation reads
    /// top-to-bottom without stitching several slow commands together.
    Dump {
        /// Restrict to one timeline (raw u64 id, as printed by `streams`). Omit
        /// to dump every conversation.
        #[arg(long)]
        timeline: Option<u64>,
        /// Untruncated text + every projection's full section/turn selection.
        #[arg(long)]
        full: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let target = cli.log.clone().unwrap_or_else(default_log_path);

    // An import builds the store it targets, so there is nothing yet to open.
    if let Cmd::Import { daemon, kept, cast } = &cli.cmd {
        return cast::import(&target, daemon, kept.as_deref(), cast.as_deref());
    }

    // A directory is the segmented store: `summary` aggregates every segment;
    // the single-segment views open the active segment.
    let log_path = if target.is_dir() {
        let segs = enumerate_segments(&target)
            .with_context(|| format!("enumerating segments in {}", target.display()))?;
        if segs.is_empty() {
            anyhow::bail!("no seg-*.log/.active files in {}", target.display());
        }
        // Let a single-segment view's `load_log_tokenizer` fall back to sibling
        // segments for the init-time `Tokenizer` singleton (in an early segment).
        let _ = TOKENIZER_DIR.set(target.clone());
        if matches!(cli.cmd, Cmd::Summary) {
            return segment_summary(&segs);
        }
        if matches!(cli.cmd, Cmd::Liveness) {
            return liveness::liveness(&target);
        }
        if let Cmd::ReloadCheck { every } = &cli.cmd {
            return reload_check::reload_check(&target, *every);
        }
        if matches!(cli.cmd, Cmd::CompactCheck) {
            return compact_check::compact_check(&target);
        }
        if matches!(cli.cmd, Cmd::MaintainCheck) {
            return maintain_check::maintain_check(&target);
        }
        if let Cmd::Completeness { kv_layers } = &cli.cmd {
            return completeness::completeness(&target, *kv_layers);
        }
        if let Cmd::Members { kv_layers } = &cli.cmd {
            return members::members(&target, *kv_layers);
        }
        if let Cmd::CutAfter {
            origin,
            from_ms,
            apply,
        } = &cli.cmd
        {
            return cut_after::cut_after(&target, origin, *from_ms, *apply);
        }
        if matches!(cli.cmd, Cmd::RetireFaces) {
            let workspace = target
                .parent()
                .context("the substrate directory has no parent workspace")?;
            return faces::retire_faces(workspace);
        }
        if let Cmd::MigrateIndexQ8 { dry_run } = &cli.cmd {
            let workspace = target
                .parent()
                .context("the substrate directory has no parent workspace")?;
            return index_q8::migrate_index_q8(workspace, *dry_run);
        }
        if let Cmd::ExportKept { daemon, out } = &cli.cmd {
            return kept::export_kept(&target, daemon, out);
        }
        if let Cmd::ExportCast { out } = &cli.cmd {
            return cast::export_cast(&target, out);
        }
        if let Cmd::Conversations { filter, limit } = &cli.cmd {
            return segment_conversations(&segs, filter, *limit);
        }
        // `dump` across ALL segments (holds every segment handle open) so a
        // conversation whose records the daemon rotated between segments is read
        // completely — the single-segment `dump` below only sees the active
        // segment. Also validates each turn. See `dump_merged`.
        if let Cmd::Dump { timeline, full } = &cli.cmd {
            return dump_merged(&segs, *timeline, *full);
        }
        if matches!(cli.cmd, Cmd::Orphans) {
            return orphans(&segs);
        }
        if let Cmd::Couplings { tag, all } = &cli.cmd {
            return couplings(&segs, tag.as_deref(), *all);
        }
        // Validate across EVERY segment, for the same reason `dump` does: a
        // turn's chunks are rotated between segments, so a per-segment check
        // reports a straddling turn as a torn write.
        if let Cmd::Validate { layers } = &cli.cmd {
            return validate_merged(&segs, *layers);
        }
        // Single-segment views: use the active segment (highest-id `.active`,
        // else the highest-id segment present).
        let (_, path, _) = segs
            .iter()
            .rev()
            .find(|(_, _, active)| *active)
            .or_else(|| segs.last())
            .expect("segs is non-empty");
        eprintln!(
            "note: inspecting the active segment {} (read-only; safe against a live daemon); \
             pass --log <seg-file> for a specific sealed segment",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("")
        );
        path.clone()
    } else {
        target
    };

    // Where stored signature windows and projection events are read back from
    // (`build_substrate`).
    let _ = INSPECT_LOG.set(log_path.clone());
    // Always open read-only: the inspector never writes, and this makes it safe
    // to point at the running daemon's active segment without racing its writes
    // or healing/truncating the file underneath it.
    let mut log = LogFile::open_read_only(&log_path).with_context(|| {
        format!(
            "opening log {} read-only (pass --log to point elsewhere)",
            log_path.display()
        )
    })?;

    match cli.cmd {
        Cmd::Summary => summary(&log_path, &mut log)?,
        Cmd::Orphans => {
            anyhow::bail!("orphans requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::Liveness => {
            anyhow::bail!("liveness requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::ReloadCheck { .. } => {
            anyhow::bail!("reload-check requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::CompactCheck => {
            anyhow::bail!("compact-check requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::MaintainCheck => {
            anyhow::bail!("maintain-check requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::Completeness { .. } => {
            anyhow::bail!("completeness requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::Members { .. } => {
            anyhow::bail!("members requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::CutAfter { .. } => {
            anyhow::bail!("cut-after requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::RetireFaces => {
            anyhow::bail!("retire-faces requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::MigrateIndexQ8 { .. } => {
            anyhow::bail!("migrate-index-q8 requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::ExportKept { .. } => {
            anyhow::bail!("export-kept requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::ExportCast { .. } => {
            anyhow::bail!("export-cast requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::Import { .. } => unreachable!("an import is dispatched before the target opens"),
        Cmd::Couplings { .. } => {
            anyhow::bail!("couplings requires the segmented `substrate` DIRECTORY target")
        }
        Cmd::Headers => headers(&mut log)?,
        Cmd::Validate { layers } => validate(&mut log, layers)?,
        Cmd::Streams => streams(&mut log)?,
        Cmd::Conversations { filter, limit } => {
            let seg_id = segment_id_of(&log_path);
            let mut rows = BTreeMap::new();
            if !fold_conversations_indexed(seg_id, &mut log, &mut rows)? {
                fold_conversations(seg_id, &mut log, &mut rows)?;
            }
            print_conversations(&rows, &filter, limit);
        }
        Cmd::Sections => sections(&mut log)?,
        Cmd::Chunks { stream_id, preview } => {
            chunks(&mut log, parse_stream_id(&stream_id)?, preview)?
        }
        Cmd::Tokens { stream_id, ids } => tokens(&mut log, parse_stream_id(&stream_id)?, ids)?,
        Cmd::Projections { stream_id, jsonl } => {
            let only = stream_id.as_deref().map(parse_stream_id).transpose()?;
            projections(&mut log, only, jsonl)?
        }
        Cmd::Meta => meta(&mut log)?,
        Cmd::Recover => recover_view(&mut log)?,
        Cmd::CalibCheck { tag } => calib_check(&mut log, &tag)?,
        Cmd::CalibBaseline { tag, out } => calib_baseline(&mut log, &tag, out)?,
        Cmd::Tree { timeline, text } => tree(&mut log, timeline, text)?,
        Cmd::TurnAudit { timeline, text } => turn_audit(&mut log, timeline, text)?,
        Cmd::Dump { timeline, full } => dump(&mut log, timeline, full)?,
    }
    Ok(())
}

mod calibration_view;
mod conversation_rows;
mod dumps;
mod merged_views;
mod projection_view;
mod segment_files;
mod store;
#[cfg(test)]
mod tests_transient;
mod tree_view;
mod validation;
mod views;

use calibration_view::*;
use conversation_rows::*;
use dumps::*;
use merged_views::*;
use projection_view::*;
use segment_files::*;
use store::*;
use tree_view::*;
use validation::*;
use views::*;

#[cfg(test)]
mod tests {
    pub(super) use super::tests_transient::tests::*;
}
