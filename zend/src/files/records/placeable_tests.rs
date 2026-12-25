//! Every way a sealed file's members can stand, and what [`placeable`] says of
//! each. A file it wrongly calls unsealed is sealed again by the next pass, and
//! one wrong answer for a whole class of files seals the whole knowledge base
//! again, so each class a healthy file is found in is checked against the
//! question a restart's restore asks of the same members
//! ([`Conversation::section_stream_is_persisted`]).

use std::path::Path;
use std::sync::Arc;

use candle::fletcher::fletcher32;
use candle_conversation::files::{
    member_stream_name, ChunkRecord, FileUnit, LineSpan, MemberRef, SectionHeader,
};
use candle_conversation::persistence::content_hash::{section_stream_id, ContentHash};
use candle_conversation::persistence::identity::RecordIdentity;
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::resume::{ChunkImage, TurnChunkGrid};
use candle_conversation::persistence::streams::{
    ContentAddress, SectionDecl, StreamDecl, StreamId,
};
use candle_conversation::persistence::{Admit, SharedSubstrate};
use candle_conversation::projection::SectionId;
use candle_nn::kv_cache::{ArenaLocation, SealedSequence};

use super::*;

/// The layers a member's K/V has here, and the tokens it holds.
const LAYERS: usize = 2;
const TOKENS: u32 = 3;

/// The one-member-a-chunk record of `path` at `blob`, its members at the
/// section hashes `sections`.
fn file(path: &str, blob: &str, sections: &[u64]) -> FileRecord {
    FileRecord {
        content_key: format!("v1:{path}@{blob}"),
        path: path.to_string(),
        blob: blob.to_string(),
        unit: FileUnit::File,
        lines: sections.len() as u32 * 10,
        lang: "rs".into(),
        branches: vec!["main".into()],
        chunks: (0u32..)
            .zip(sections)
            .map(|(i, &s)| ChunkRecord {
                lines: LineSpan {
                    first: i * 10 + 1,
                    last: i * 10 + 10,
                },
                member: MemberRef {
                    address: ContentAddress {
                        prefix_hash: ContentHash { lo: 1, hi: 0 },
                        section_hash: ContentHash { lo: s, hi: 0 },
                    },
                    tokens: TOKENS,
                },
            })
            .collect(),
        sealed_by: 0,
        groups: None,
        headers: None,
    }
}

fn open(dir: &Path) -> Conversation {
    Conversation::from_shared(SharedSubstrate::open_in(dir, Admit::Unbound).unwrap())
}

fn streams(r: &FileRecord) -> Vec<StreamId> {
    r.chunks
        .iter()
        .map(|c| section_stream_id(c.member.address))
        .collect()
}

fn names(r: &FileRecord) -> Vec<String> {
    r.chunks
        .iter()
        .map(|c| chunk_name(&r.path, &r.blob, c.lines))
        .collect()
}

fn hot() -> Vec<SealedSequence> {
    let layer = || SealedSequence {
        chunks: Vec::new(),
        token_count: 0,
        chunk_size: 32,
        location: ArenaLocation::Cpu,
    };
    (0..LAYERS).map(|_| layer()).collect()
}

fn grid() -> TurnChunkGrid {
    let chunk = |seed: u8| {
        let kv_bytes = vec![seed; 64];
        ChunkImage {
            token_count: TOKENS as u16,
            golden: fletcher32(&kv_bytes),
            payload: ChunkPayload {
                offset: 0,
                k_formats: vec![4; 4],
                v_formats: vec![5; 4],
                k_pal: vec![seed; 3],
                v_pal: vec![seed; 3],
                k_scale: vec![1.0],
                v_scale: vec![1.0],
                kv_bytes,
            },
        }
    };
    TurnChunkGrid::new((0..LAYERS as u8).map(|l| vec![chunk(l)]).collect())
}

/// Seal `r`'s members as its pass does — declared, tokens queued, installed
/// hot, their quantize owed, named — and write its record.
fn seal(conversation: &Conversation, r: &FileRecord) -> Vec<SectionId> {
    let sealed = r
        .chunks
        .iter()
        .zip(names(r))
        .map(|(c, name)| {
            let stream = conversation
                .declare_section_stream(c.member.address, &member_stream_name(&name))
                .unwrap();
            conversation.enqueue_tokens(stream, vec![7; TOKENS as usize]);
            let section = conversation.allocate_owned_section().unwrap();
            conversation.update(|s| {
                let at = s.set_section_full(
                    section,
                    stream,
                    TOKENS as usize,
                    hot(),
                    Arc::new(vec![7; TOKENS as usize]),
                );
                s.mark_section_pending_quantize(at);
            });
            conversation.register_member(&name, section);
            section
        })
        .collect();
    put(conversation, r).unwrap();
    sealed
}

/// Write `r`'s members to the log and install their cold copies, as the
/// persistence pass does once their quantize has run.
fn persist(conversation: &Conversation, r: &FileRecord, sealed: &[SectionId]) {
    for (stream, &section) in streams(r).into_iter().zip(sealed) {
        let stored = conversation
            .persist_section_chunks(stream, &grid())
            .unwrap();
        assert_eq!(stored.len(), LAYERS);
        let view = conversation.read();
        let at = view.section_residence(section).unwrap();
        view.clear_section_pending_quantize(at);
        view.install_cold(at, stored);
    }
}

/// Restore `r`'s members as a boot does — cold markers over their streams, no
/// K/V resident — and name them.
fn restore(conversation: &Conversation, r: &FileRecord) -> Vec<SectionId> {
    streams(r)
        .into_iter()
        .zip(names(r))
        .map(|(stream, name)| {
            assert!(conversation.section_stream_is_persisted(stream));
            let cold = conversation
                .recover_section_cold_refs(stream, LAYERS)
                .unwrap()
                .expect("a whole grid");
            let section = conversation.allocate_owned_section().unwrap();
            conversation.update(|s| {
                s.restore_section(
                    section,
                    stream,
                    TOKENS as usize,
                    Vec::new(),
                    cold.clone(),
                    Arc::new(vec![7; TOKENS as usize]),
                )
            });
            conversation.register_member(&name, section);
            section
        })
        .collect()
}

fn shed(conversation: &Conversation, sections: &[SectionId]) {
    for &section in sections {
        let at = conversation.read().section_residence(section).unwrap();
        conversation.residences().take_hot(at);
        conversation.residences().take_warm(at);
    }
}

fn lift(conversation: &Conversation, sections: &[SectionId]) {
    for &section in sections {
        let at = conversation.read().section_residence(section).unwrap();
        assert!(conversation.residences().install_hot(at, hot()));
    }
}

/// Every member of `r` is one a restart restores.
fn restorable(conversation: &Conversation, r: &FileRecord) -> bool {
    streams(r)
        .into_iter()
        .all(|s| conversation.section_stream_is_persisted(s))
}

/// **A file sealed here is placeable from its seal on**: unwritten with its
/// quantize owed, written and still hot, and cold alone once its hot copy is
/// shed — before a restore of it would be accepted and after.
#[test]
fn a_file_sealed_here_is_placeable_at_every_tier() {
    let dir = tempfile::tempdir().unwrap();
    let conversation = open(dir.path());
    let r = file("candle/a.rs", "aa", &[2, 3]);
    let sealed = seal(&conversation, &r);
    assert!(!restorable(&conversation, &r));
    assert!(placeable(&conversation, &r), "sealed, not yet written");

    persist(&conversation, &r, &sealed);
    assert!(restorable(&conversation, &r));
    assert!(placeable(&conversation, &r), "written, hot");

    shed(&conversation, &sealed);
    assert!(placeable(&conversation, &r), "cold alone");

    lift(&conversation, &sealed);
    assert!(placeable(&conversation, &r), "lifted again");
}

/// **A file restored after a restart is placeable as it stands**: not before
/// the restore, and from it on — nothing resident, lifted hot, held warm, and
/// shed again — under a header as without one.
#[test]
fn a_file_restored_after_a_restart_is_placeable_at_every_tier() {
    let dir = tempfile::tempdir().unwrap();
    let plain = file("candle/a.rs", "aa", &[2, 3]);
    let headed = FileRecord {
        headers: Some(vec![SectionHeader {
            tokens: 1,
            summary: String::new(),
        }]),
        ..file("candle/small.rs", "bb", &[4])
    };
    {
        let conversation = open(dir.path());
        for r in [&plain, &headed] {
            let sealed = seal(&conversation, r);
            persist(&conversation, r, &sealed);
        }
        conversation.flush_writer();
    }
    let conversation = open(dir.path());
    assert_eq!(all(&conversation), vec![plain.clone(), headed.clone()]);
    for r in [&plain, &headed] {
        assert!(!placeable(&conversation, r), "no member is named yet");
        assert!(restorable(&conversation, r));
        let restored = restore(&conversation, r);
        assert!(placeable(&conversation, r), "restored, nothing resident");
        lift(&conversation, &restored);
        assert!(placeable(&conversation, r), "lifted hot");
        for &section in &restored {
            let at = conversation.read().section_residence(section).unwrap();
            assert!(conversation.residences().install_warm(at, hot()));
        }
        conversation
            .residences()
            .hot_members()
            .into_iter()
            .for_each(|at| drop(conversation.residences().take_hot(at)));
        assert!(placeable(&conversation, r), "held warm");
        shed(&conversation, &restored);
        assert!(placeable(&conversation, r), "cold again");
    }
}

/// **Two files on one member's stream are each placeable**, two versions that
/// share their head among them, whichever was named last.
#[test]
fn files_sharing_a_members_stream_are_each_placeable() {
    let dir = tempfile::tempdir().unwrap();
    let conversation = open(dir.path());
    let old = file("candle/a.rs", "aa", &[2, 3]);
    let new = file("candle/a.rs", "bb", &[2, 4]);
    let twin = file("candle/twin.rs", "cc", &[2]);
    let sealed = seal(&conversation, &old);
    persist(&conversation, &old, &sealed);
    let sealed = seal(&conversation, &new);
    persist(&conversation, &new, &sealed);
    restore(&conversation, &twin);
    put(&conversation, &twin).unwrap();
    for r in [&old, &new, &twin] {
        assert!(placeable(&conversation, r), "{}@{}", r.path, r.blob);
    }
}

/// Another member of the cluster declares each of `r`'s members, as its
/// replicated record `oseq`, later than everything here.
fn declared_elsewhere(conversation: &Conversation, r: &FileRecord, oseq: u64) {
    for (c, name) in r.chunks.iter().zip(names(r)) {
        let decl = StreamDecl::PromptSection(SectionDecl {
            address: c.member.address,
            debug_name: member_stream_name(&name),
        });
        let id = RecordIdentity {
            origin: 99,
            oseq,
            gen: 0,
            epoch: 0,
            hlc: u64::MAX / 2 + oseq,
        };
        let stream = section_stream_id(c.member.address);
        conversation.update(|s| s.apply_stream_decl(stream, decl.clone(), id));
    }
}

/// **Another member sealing the same file leaves it placeable here**, at the
/// moment its declaration has arrived and its chunks have not: the restore's
/// question reads no there, and asked here it would seal the file again, and
/// the other member after it, without end. So does the other member's record
/// naming addresses this process holds no copy at.
#[test]
fn a_file_another_member_seals_stays_placeable_here() {
    let dir = tempfile::tempdir().unwrap();
    let conversation = open(dir.path());
    let r = file("candle/a.rs", "aa", &[2, 3]);
    let sealed = seal(&conversation, &r);
    persist(&conversation, &r, &sealed);
    shed(&conversation, &sealed);

    declared_elsewhere(&conversation, &r, 1);
    assert!(
        !restorable(&conversation, &r),
        "its chunks are on their way"
    );
    assert!(placeable(&conversation, &r));

    let moved = file("candle/a.rs", "aa", &[12, 13]);
    put(&conversation, &moved).unwrap();
    assert!(placeable(&conversation, &moved), "its streams are to come");
    declared_elsewhere(&conversation, &moved, 2);
    assert!(placeable(&conversation, &moved));
}

/// **A file any member of which has no standing generation is not placeable**,
/// its last one or another, though every name still resolves to a resident
/// copy; sealed again, it is.
#[test]
fn a_file_with_a_retired_member_is_sealed_again() {
    for lost in [0, 1] {
        let dir = tempfile::tempdir().unwrap();
        let conversation = open(dir.path());
        let r = file("candle/a.rs", "aa", &[2, 3]);
        let sealed = seal(&conversation, &r);
        persist(&conversation, &r, &sealed);
        conversation
            .retire_section_generation(streams(&r)[lost], "test")
            .unwrap();
        for name in names(&r) {
            assert!(conversation
                .owned_section_named(files_owner(), &name)
                .is_some());
        }
        assert!(!placeable(&conversation, &r), "member {lost} ended");

        let again = seal(&conversation, &r);
        assert!(placeable(&conversation, &r), "sealed again, unwritten");
        persist(&conversation, &r, &again);
        shed(&conversation, &again);
        assert!(placeable(&conversation, &r), "sealed again, cold");
    }
}

/// `cargo test --release -p zend --lib placeable_bench -- --ignored
/// --nocapture`: every record of a 14,000-file knowledge base asked once, as a
/// pass asks them, with a member of one in ten ended before and sealed again.
#[test]
#[ignore = "a timing, not a check"]
fn placeable_bench() {
    use std::time::Instant;
    let conversation = Conversation::new();
    let files: Vec<FileRecord> = (0..14_000u64)
        .map(|i| {
            file(
                &format!("candle/crate{}/src/file{i}.rs", i % 40),
                "aa",
                &[i * 3 + 10, i * 3 + 11, i * 3 + 12],
            )
        })
        .collect();
    for (i, r) in files.iter().enumerate() {
        for (c, name) in r.chunks.iter().zip(names(r)) {
            let declare = || {
                conversation
                    .declare_section_stream(c.member.address, &member_stream_name(&name))
                    .unwrap()
            };
            let stream = declare();
            if i % 10 == 0 {
                conversation
                    .retire_section_generation(stream, "test")
                    .unwrap();
                declare();
            }
            let section = conversation.allocate_owned_section().unwrap();
            conversation.register_member(&name, section);
        }
    }
    let t = Instant::now();
    assert_eq!(
        files.iter().filter(|r| placeable(&conversation, r)).count(),
        14_000
    );
    println!(
        "14000 records of three members asked: {:.1} ms",
        t.elapsed().as_secs_f64() * 1000.0
    );
}
