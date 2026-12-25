//! One file into the knowledge base (`docs/provenance_system_collection.md`
//! §7): cut, sealed as members, recorded — and the record of what it replaces
//! retired only once its own has committed.
//!
//! The file's earlier version stays placeable until the new one commits: a
//! failed, cancelled or interrupted attempt leaves the earlier record in place.
//! A file the card had no room for goes back through admission whole. The
//! members the replaced records named and no live record does are released
//! as the new record commits (`files::replaced_members`).

use super::*;
use candle_conversation::files::FileRecord;
use candle_conversation::projection::PrefixItem;

use super::boot_restore::chain_of_record;
use super::file_claim::claim;
use crate::files::lead::lead_of;
use crate::files::sealing_build::{sealed_by_newer, this_build};
use crate::files::{replaced_members, FILES_COLLECTION};
use crate::ingest_holdoff;

/// Ingest one file: skip it when its key is already recorded with its members
/// sealed here, or it is binary; otherwise cut it, seal its members behind
/// the knowledge base's prefix ([`crate::files::ingest::ingest_text`]), write
/// its record, and retire the records of its path no branch holds any more.
/// A record already written whose members this process has not sealed is
/// sealed again — its members restored from their persisted streams — and
/// written back unchanged (§12 D15).
pub(super) fn process_one_file(
    ctx: &RefreshContext<'_>,
    base: &Sequence,
    job: &Job<'_>,
    present_keys: &HashSet<String>,
    failures: &Failures,
) -> anyhow::Result<()> {
    let file = job.file;
    if present_keys.contains(job.key) {
        tracing::debug!(
            target: "zend::code_read::ingest",
            file = %file.path,
            "skip: file already recorded and sealed",
        );
        return Ok(());
    }
    if job.binary.lock().unwrap().contains(job.key) {
        return Ok(());
    }
    // A failure's cooldown is waited out, so the file stays owed rather than
    // counted another member's (`crate::ingest_holdoff`).
    if !ingest_holdoff::wait_out_cooldown() {
        return Ok(());
    }
    // Another member that planned this same unread file holds its lease and is
    // the one that seals it; or this machine is reserved, or its ingest held
    // off. The record replicates, so this pass leaves the file, and says why.
    // A lease just handed back is sealed here only when that member's record
    // has arrived and the key is still absent.
    let hold = match ingest_lease::share(job.key) {
        Share::Left(left) => {
            tracing::info!(
                target: "zend::code_read::ingest",
                file = %file.path,
                why = left.why(),
                "file left for a later pass",
            );
            job.left.store(true, Ordering::Relaxed);
            return Ok(());
        }
        Share::Mine(hold) => hold,
    };
    if hold.recheck() && sealed_keys(ctx.engine).contains(job.key) {
        return Ok(());
    }
    let Some(tools) = file_tools(&ctx.tool_ctx, file) else {
        failures.record(
            &file.path,
            "its repository is not read through git".to_string(),
        );
        return Ok(());
    };
    // Content guard: an allowlisted extension does NOT guarantee text. A
    // compiled fatbin / object dump committed as `*.txt` clears both the
    // extension gate and the size gate. Sniffed from the blob before anything
    // is sealed, and remembered, so it is sniffed once.
    let (repo, inner) = split(&file.path);
    let bytes = tools
        .files
        .repo(repo)
        .ok()
        .and_then(|store| store.read_bytes(inner).ok().flatten());
    let text = match bytes {
        Some(bytes) if is_binary_sample(&bytes) => {
            tracing::debug!(
                target: "zend::code_read::ingest",
                file = %file.path,
                "skip: binary content behind a text extension",
            );
            job.binary.lock().unwrap().insert(job.key.to_string());
            // Recorded, so no later pass, restart or member plans it again.
            let conversation = ctx.engine.conversation();
            if let Err(e) = binary_mark::record(&conversation, job.key) {
                tracing::warn!(
                    target: "zend::code_read::ingest",
                    file = %file.path,
                    "could not record the file as binary; the next pass sniffs it again: {e:#}",
                );
            }
            return Ok(());
        }
        Some(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        None => {
            failures.record(
                &file.path,
                "the file could not be read at its commit".to_string(),
            );
            return Ok(());
        }
    };

    // From the records read here to the last written below, no reseal retires
    // this path (`code_read::file_claim`).
    let _claim = claim(&file.path);
    // The records of this path this one replaces once it commits: every other
    // version no branch the caller holds current carries. A version another
    // branch still holds is left alone.
    let conversation = ctx.engine.conversation();
    // What those records' members stand as, read before the seal: what the
    // release below ends, and nothing sealed since.
    let standing =
        replaced_members::standing(&conversation, &records::of_path(&conversation, &file.path));
    let superseded: Vec<FileRecord> = records::of_path(&conversation, &file.path)
        .into_iter()
        .filter(|r| r.content_key != job.key && !job.live.contains(&r.content_key))
        .collect();

    let blob = file.blob.to_string();
    let source = FileSource {
        content_key: job.key,
        path: &file.path,
        blob: &blob,
        unit: FileUnit::File,
        lang: extension_of(&file.path),
        branches: &file.branches,
    };
    // **A newer build's seal is restored as it stands** (`files::sealing_build`):
    // sealed again here behind this build's prompt, its record would replace
    // the newer one, whose members the newer build would then seal again.
    if let Some(prior) = records::of_path(&conversation, &file.path)
        .into_iter()
        .find(|r| r.content_key == job.key && sealed_by_newer(r, this_build()))
    {
        match base.restore_member_chains(FILES_COLLECTION, &[chain_of_record(&prior)]) {
            Ok(whole) if whole.first() == Some(&true) => {
                tracing::debug!(
                    target: "zend::code_read::ingest",
                    file = %file.path,
                    sealed_by = prior.sealed_by,
                    "restored a newer build's seal of the file as it stands",
                );
                ctx.retrieval.mark_stale();
                return Ok(());
            }
            Ok(_) => {}
            Err(e) => tracing::warn!(
                target: "zend::code_read::ingest",
                file = %file.path,
                "restoring a newer build's seal failed; sealed here instead: {e}",
            ),
        }
    }
    // Sealed behind its repository's listing, so each section is computed
    // as a part of that repository (`files::lead`).
    let lead = lead_of(&conversation, &file.path, &file.branches);
    // The summaries a record of this version keeps stand: sealed again, the
    // file is sealed under the same headers.
    let same = records::of_path(&conversation, &file.path)
        .into_iter()
        .find(|r| r.content_key == job.key);
    let record = match ingest_text(
        base,
        &source,
        &text,
        &lead,
        same.as_ref(),
        &ctx.summariser(),
    ) {
        Ok(record) => record,
        Err(e) => {
            sealing_failed(job, failures, &file.path, superseded.len(), e);
            return Ok(());
        }
    };
    // The same version sealed again belongs at the addresses its record names,
    // where a restart restores it: one sealed elsewhere was prefilled afresh,
    // and the members of the record it replaces are released below.
    let prior = same;
    if let Some(prior) = &prior {
        let was: Vec<_> = prior.chunks.iter().map(|c| c.member.address).collect();
        let now: Vec<_> = record.chunks.iter().map(|c| c.member.address).collect();
        if was != now {
            // What the collection's members are sealed behind: its items, the
            // tokens of its sections, its holes, and the collection's lead.
            let behind = base.members_prefix(FILES_COLLECTION).ok().map(|m| {
                let sections: usize = m
                    .prefix
                    .iter()
                    .filter_map(|i| i.section())
                    .map(|s| base.section_tokens(s))
                    .sum();
                let holes: usize = m
                    .prefix
                    .iter()
                    .filter_map(|i| match i {
                        PrefixItem::Hole(n) => Some(*n),
                        PrefixItem::Section(_) => None,
                    })
                    .sum();
                (m.prefix.len(), sections, holes, m.range, m.lead_tokens)
            });
            tracing::warn!(
                target: "zend::code_read::ingest",
                file = %file.path,
                was = ?was.first(),
                now = ?now.first(),
                behind = ?behind,
                lead = ?lead
                    .iter()
                    .map(|&s| (s.raw(), base.section_tokens(s)))
                    .collect::<Vec<_>>(),
                "a recorded file sealed at other addresses than its record names — prefilled \
                 afresh instead of restored",
            );
        }
    }
    if let Err(err) = records::put(&conversation, &record) {
        // Not recorded: no pass or projection finds it, and the earlier
        // version stays placeable, exactly as on the failure path.
        tracing::warn!(
            target: "zend::code_read::ingest",
            file = %file.path,
            "failed to write the file's record: {err:#}",
        );
        failures.record(&file.path, format!("the record was not written: {err:#}"));
        return Ok(());
    }
    tracing::debug!(
        target: "zend::code_read::ingest",
        file = %file.path,
        chunks = record.chunks.len(),
        tokens = record.tokens(),
        "file sealed into the knowledge base",
    );
    ctx.retrieval.mark_stale();
    ingest_rate::note_committed();

    // The replaced versions go now that this one is recorded.
    for old in &superseded {
        if let Err(err) = records::retire(&conversation, old) {
            tracing::warn!(
                target: "zend::code_read::ingest",
                file = %file.path,
                "retiring the superseded record failed: {err:#}",
            );
        }
    }
    // And the members the replaced records named that no live record does —
    // the same version's old seal among them — so segment maintenance can
    // reclaim their bytes (`replaced_members`).
    let replaced: Vec<FileRecord> = prior.into_iter().chain(superseded).collect();
    let released = replaced_members::retire(&conversation, &file.path, &replaced, &standing);
    if released > 0 {
        tracing::debug!(
            target: "zend::code_read::ingest",
            file = %file.path,
            released,
            "released the members the file's new seal replaced",
        );
    }
    Ok(())
}

/// A failed seal, classified as the pool's cap counts it: a shutdown cancel
/// and a refusal for want of ground are no failure of the file, a stall is
/// the card's; anything else counts against the pass's cap.
fn sealing_failed(
    job: &Job<'_>,
    failures: &Failures,
    path: &str,
    superseded_kept: usize,
    e: anyhow::Error,
) {
    let msg = format!("{e:#}");
    // A graceful shutdown latched the cancel flag: this is the prefill wait
    // unwinding, not a failure. The file is sealed next run.
    if crate::ingest_cancel::cancelled() {
        tracing::debug!(
            target: "zend::code_read::ingest",
            file = %path,
            "shutdown cancelled the seal mid-file; sealed again next run",
        );
        return;
    }
    // **No ground is not a bad file.** The device refused the file's prefill
    // for want of room the rest of the round is holding, and gives back as it
    // finishes: the file goes back through admission after the round.
    if let Some(resubmit) = job.resubmit {
        if is_ground_refusal_message(&msg) {
            tracing::info!(
                target: "zend::code_read::ingest",
                file = %path,
                "file seal found no ground; resubmitted after this round: {msg}",
            );
            resubmit.store(true, Ordering::Relaxed);
            return;
        }
    }
    if is_stall_message(&msg) {
        tracing::warn!(
            target: "zend::code_read::ingest",
            file = %path,
            superseded_kept,
            "file seal stalled (sealed again next pass; the earlier version kept; \
             not counted against the pass's cap): {msg}",
        );
        ingest_holdoff::cool_down(path, &msg);
        return;
    }
    let n = failures.record(path, msg.clone());
    tracing::warn!(
        target: "zend::code_read::ingest",
        file = %path,
        superseded_kept,
        "file seal failed (sealed again next run; the earlier version kept): {msg}",
    );
    ingest_holdoff::cool_down(path, &msg);
    if n > MAX_DECODE_FAILURES {
        tracing::error!(
            target: "zend::code_read::ingest",
            n, cap = MAX_DECODE_FAILURES,
            "code_read ingest stopping early: failure cap reached (last: {msg})",
        );
        failures.set_abort();
    }
}

/// The extension `path` ends in, the record's `lang`; empty for none.
fn extension_of(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext,
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_files_lang_is_its_extension() {
        assert_eq!(extension_of("candle/zend/src/main.rs"), "rs");
        assert_eq!(extension_of("candle/docs/a.b/README.md"), "md");
        assert_eq!(extension_of("candle/Makefile"), "");
        assert_eq!(extension_of("candle/.gitignore"), "");
    }
}
