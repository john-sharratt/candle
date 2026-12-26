//! One question over the same placed files, once for each way of storing and
//! reading them (`docs/section_scaffold.md` §4).
//!
//! Production's own path: a fork of the dialogue's base with the files pinned
//! in the order given, the seed's ahead of them, decoded argmax. What an arm
//! changes is each file's stored members — sealed again for the trial under a
//! header of the arm's own or behind other files' headers, or the ingest's own
//! records — and how many of each section's first tokens are read live.
//!
//! The ingest seals every section under its header (`files::headed`), so the
//! arm that seals nothing ([`Arm::ingested`]) places sections under the
//! ingest's headers, and with `live` absent reads those headers live: the full
//! scaffold. No arm stores a section with no header and nothing ahead of it:
//! §4's rows named "as it stands" are of sections stored so, which this trial
//! does not make.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::Hasher;
use std::slice;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use candle_conversation::files::names::chunk_name;
use candle_conversation::files::{
    ChunkRecord, FileRecord, FileUnit, FilesPin, MemberRef, SectionHeader, SectionKey,
};
use candle_conversation::projection::{Conversation, DecodePriority, PrefixItem, SectionId};
use candle_conversation::stencil::TriggerRegistry;
use candle_conversation::{
    AnchorRead, HeadFrom, HeadRead, Knots, MemberSpec, MembersPrefix, SamplingConfig, SealAs,
    SealedMember, Sequence, TurnOptions,
};
use serde::{Deserialize, Serialize};

use super::builders::turn_projection;
use super::sealed_fresh::{opening_selection, placeable_records, seed_paths, MAX_TOKENS};
use super::sealed_fresh_reseal::member_texts;
use super::{InferenceState, ZendSession};
use crate::files::lead::lead_of;
use crate::files::section_header::{about, header, named_header};
use crate::files::section_summary::{Length, Summariser};
use crate::files::{records, FILES_COLLECTION};
use crate::types::ToolMode;

/// The most headers a crowd holds.
const MAX_CROWD: usize = 32;

/// How the headers a file is sealed behind stand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stand {
    /// The nearest files', one after another as one text.
    #[default]
    Packed,
    /// The nearest files', each ahead of a gap as wide as the section it heads.
    Near,
    /// Files' drawn at random, each ahead of such a gap: the scaffold a range is
    /// read on, with nothing in it but the file.
    Drawn,
}

/// What a header says of its section past where it stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Says {
    /// The file's opening comment, and what the section defines as its parts
    /// name it.
    #[default]
    About,
    /// The file's opening comment, and the bare names, public ones first.
    Names,
    /// The line Zen writes of the section, and the bare names.
    Summary,
    /// The paragraph Zen writes of it, and the bare names.
    Paragraph,
    /// Zen's paragraph for a section whose stored member is long enough
    /// ([`Length::of`] of the member's tokens, its ingest header's among them),
    /// none for a shorter one, and the bare names.
    Sized,
}

/// How an arm stores and reads the placed files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub struct Arm {
    /// Each section is sealed again under the header `says` gives it, in place
    /// of the ingest's. Unset with a crowd, a section is sealed again as its
    /// text alone; unset with none, the ingest's records are placed, each
    /// section under the ingest's header.
    pub header: bool,
    /// Each file is sealed again behind this many other files' headers.
    pub crowd: usize,
    /// How those headers stand ahead of it.
    #[serde(default)]
    pub stand: Stand,
    /// What the headers the trial writes say: a probe's own and its crowd's.
    /// The ingest's headers say what the ingest wrote.
    #[serde(default)]
    pub says: Says,
    /// Each placed section's first tokens read live, this many; absent, its
    /// header as its record gives it — the ingest's for the ingest's records,
    /// the trial's for a probe sealed under one; a probe sealed without one
    /// gives none.
    #[serde(default)]
    pub live: Option<usize>,
    /// What is read live of each section starts from the recurrent state the
    /// prompt leaves; unset, from the one the section before it left. It
    /// attends to what was read live of the sections ahead of it either way.
    #[serde(default)]
    pub from_prompt: bool,
    /// Its header and its parts' fences read live in their places
    /// (`docs/knots_and_twigs.md` §8.5), in place of what `live` says.
    #[serde(default)]
    pub anchors: Option<Anchors>,
}

/// The anchors an arm reads live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub struct Anchors {
    /// Every section's header; unset, the one that leads each file.
    #[serde(default)]
    pub every_header: bool,
    /// The fences of the parts of at least this many tokens; absent, none.
    #[serde(default)]
    pub twigs: Option<u16>,
    /// The stored rows between the anchors stand ahead of the next one.
    #[serde(default)]
    pub bodies: bool,
}

impl Anchors {
    fn read(self) -> HeadRead {
        HeadRead::Anchors(AnchorRead {
            knots: match self.every_header {
                true => Knots::Section,
                false => Knots::File,
            },
            twigs: self.twigs,
            bodies: self.bodies,
        })
    }
}

/// How an arm stores a file.
type Stored = (bool, usize, Stand, Says);

impl Arm {
    /// How it stores a file: what its probe records are held by.
    fn stored(&self) -> Stored {
        (self.header, self.crowd, self.stand, self.says)
    }

    /// Whether the arm seals nothing and places the ingest's own records:
    /// every section under the header the ingest sealed it with.
    fn ingested(&self) -> bool {
        !self.header && self.crowd == 0
    }

    /// What its members' probe records are told apart by.
    fn tag(&self) -> String {
        let stand = match self.stand {
            Stand::Packed => "p",
            Stand::Near => "n",
            Stand::Drawn => "d",
        };
        let says = match self.says {
            Says::About => "",
            Says::Names => "m",
            Says::Summary => "z",
            Says::Paragraph => "y",
            Says::Sized => "x",
        };
        format!("~s{}{}{stand}{says}", u8::from(self.header), self.crowd)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrialReq {
    pub question: String,
    /// The placed files by workspace path, from the front of the range to the
    /// question; one this process cannot place is left out.
    pub files: Vec<String>,
    /// Tokens to decode, at most [`MAX_TOKENS`].
    pub n: usize,
    pub arms: Vec<Arm>,
}

/// One arm's decode.
#[derive(Debug, Clone, Serialize)]
pub struct ArmAnswer {
    pub arm: Arm,
    pub text: String,
    pub prompt_tokens: usize,
    /// The answer from its ask to its end, and the decode's part of it.
    pub ms: u64,
    pub decode_ms: u64,
    pub finish: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Trial {
    /// The files placed, in order.
    pub placed: Vec<String>,
    /// The headers the trial writes for the placed sections under each `says`
    /// an arm asks Zen's words for. Their summaries are this process's own
    /// writing (`Summariser::summary`), not the ones the ingest's records keep.
    pub summaries: Vec<String>,
    pub answers: Vec<ArmAnswer>,
}

/// The probe records written for a trial, retired when it ends.
struct Probes {
    conversation: Conversation,
    held: HashMap<Stored, Vec<FileRecord>>,
}

impl Drop for Probes {
    fn drop(&mut self) {
        for record in self.held.values().flatten() {
            let _ = records::retire(&self.conversation, record);
        }
    }
}

/// Of `records`, the files nearest `path` in the tree, `most` of them: the most
/// leading path segments in common first, then by path.
pub fn neighbours<'a>(records: &'a [FileRecord], path: &str, most: usize) -> Vec<&'a FileRecord> {
    let shared = |other: &str| {
        path.split('/')
            .zip(other.split('/'))
            .take_while(|(a, b)| a == b)
            .count()
    };
    let mut near: Vec<&FileRecord> = records
        .iter()
        .filter(|r| r.unit == FileUnit::File && r.path != path)
        .collect();
    near.sort_by(|a, b| {
        shared(&b.path)
            .cmp(&shared(&a.path))
            .then_with(|| a.path.cmp(&b.path))
    });
    near.dedup_by(|a, b| a.path == b.path);
    near.truncate(most);
    near
}

/// `most` of `records`' files other than `path`, drawn at random and the same
/// each time for one `path`.
pub fn drawn<'a>(records: &'a [FileRecord], path: &str, most: usize) -> Vec<&'a FileRecord> {
    let rank = |other: &str| {
        let mut h = DefaultHasher::new();
        h.write(path.as_bytes());
        h.write(other.as_bytes());
        h.finish()
    };
    let mut out: Vec<&FileRecord> = records
        .iter()
        .filter(|r| r.unit == FileUnit::File && r.path != path)
        .collect();
    out.sort_by_key(|r| (rank(&r.path), r.path.clone()));
    out.dedup_by(|a, b| a.path == b.path);
    out.truncate(most);
    out
}

impl ZendSession {
    /// Answer `req`'s question once an arm.
    pub fn scaffold_trial(&self, req: &TrialReq) -> anyhow::Result<Trial> {
        anyhow::ensure!(
            (1..=MAX_TOKENS).contains(&req.n),
            "n must be 1..={MAX_TOKENS}"
        );
        anyhow::ensure!(
            req.arms.iter().all(|a| a.crowd <= MAX_CROWD),
            "a crowd holds at most {MAX_CROWD} headers"
        );
        let state = self
            .inference
            .load_full()
            .context("the model is not loaded")?;
        let conversation = state.engine.conversation();
        let seed_paths = seed_paths(&state.branch_ingest.seed_read(false));
        let named: Vec<String> = req
            .files
            .iter()
            .filter(|p| !seed_paths.contains(p))
            .cloned()
            .collect();
        let seed = placeable_records(&conversation, &seed_paths);
        let files = placeable_records(&conversation, &named);
        let all: Vec<FileRecord> = records::all(&conversation)
            .into_iter()
            .filter(|r| records::placeable(&conversation, r))
            .collect();
        let placed: Vec<FileRecord> = seed.into_iter().chain(files).collect();
        let mut probes = Probes {
            conversation: conversation.clone(),
            held: HashMap::new(),
        };
        let answers = req
            .arms
            .iter()
            .map(|&arm| {
                if !arm.ingested() && !probes.held.contains_key(&arm.stored()) {
                    // Held as they are made, so a failure retires those before it.
                    probes.held.insert(arm.stored(), Vec::new());
                    for record in &placed {
                        let probe = reseal(&state, record, &all, arm)?;
                        probes.held.entry(arm.stored()).or_default().push(probe);
                    }
                }
                let records = probes.held.get(&arm.stored()).unwrap_or(&placed);
                read_live(
                    &state.base_conv,
                    match (arm.anchors, arm.live) {
                        (Some(anchors), _) => anchors.read(),
                        (None, Some(n)) => HeadRead::First(n),
                        (None, None) => HeadRead::Header,
                    },
                    match arm.from_prompt {
                        true => HeadFrom::Prompt,
                        false => HeadFrom::Carried,
                    },
                )?;
                answer(&state, req, arm, records)
            })
            .collect::<anyhow::Result<Vec<ArmAnswer>>>();
        read_live(&state.base_conv, HeadRead::Header, HeadFrom::Carried)?;
        let mut summaries = Vec::new();
        for says in [Says::Summary, Says::Paragraph, Says::Sized] {
            if req.arms.iter().any(|a| a.says == says) {
                summaries.extend(stored_headers(&state, &placed, says)?);
            }
        }
        Ok(Trial {
            summaries,
            placed: placed.iter().map(|r| r.path.clone()).collect(),
            answers: answers?,
        })
    }
}

fn read_live(base: &Sequence, read: HeadRead, from: HeadFrom) -> anyhow::Result<()> {
    base.read_collection_behind_prompt(FILES_COLLECTION, read, from)
        .map_err(|e| anyhow::anyhow!("setting what is read live: {e}"))
}

/// `req`'s question answered over `records`, pinned in their order.
fn answer(
    state: &Arc<InferenceState>,
    req: &TrialReq,
    arm: Arm,
    records: &[FileRecord],
) -> anyhow::Result<ArmAnswer> {
    let engine = &state.engine;
    let mut conv = state
        .base_conv
        .fork_at(DecodePriority::Low)
        .map_err(|e| anyhow::anyhow!("forking the dialogue's base: {e}"))?;
    let timeline = conv.timeline_id();
    engine.conversation().mark_timeline_transient(timeline);
    engine.set_timeline_summarize(timeline, false);
    let keys: Vec<SectionKey> = records.iter().flat_map(|r| r.section_keys()).collect();
    engine.files_pin(timeline, FilesPin::Only(keys));
    conv.set_projection(turn_projection(
        state,
        "scaffold-trial",
        None,
        ToolMode::None,
    ));
    let options = TurnOptions {
        max_tokens: Some(req.n),
        sampling: Some(SamplingConfig::argmax()),
        selection: opening_selection(),
        triggers: Arc::new(TriggerRegistry::new()),
        ..Default::default()
    };
    let began = Instant::now();
    let out = conv
        .submit_turn_with_options(req.question.clone(), options)
        .and_then(|handle| {
            let resp = handle.wait()?;
            conv.finish_turn(handle, &resp)?;
            Ok(resp)
        })
        .map_err(|e| anyhow::anyhow!("the decode: {e}"));
    let _ = engine.tombstone_timeline(timeline);
    let resp = out?;
    Ok(ArmAnswer {
        arm,
        text: decoded(state, &resp.token_ids)?,
        prompt_tokens: resp.stats.prefill_token_count,
        ms: began.elapsed().as_millis() as u64,
        decode_ms: resp.stats.decode_ms as u64,
        finish: format!("{:?}", resp.stats.finish),
    })
}

fn decoded(state: &InferenceState, ids: &[u32]) -> anyhow::Result<String> {
    state
        .engine
        .tokenizer()
        .decode(ids, false)
        .map_err(|e| anyhow::anyhow!("decoding: {e}"))
}

/// Every section of `records`' headers under `says`, for the reader of a trial to
/// see what was stored.
fn stored_headers(
    state: &Arc<InferenceState>,
    records: &[FileRecord],
    says: Says,
) -> anyhow::Result<Vec<String>> {
    let conversation = state.engine.conversation();
    let mut out = Vec::new();
    for r in records.iter().filter(|r| r.unit == FileUnit::File) {
        out.extend(headed_texts(state, &conversation, r, says)?.0);
    }
    Ok(out)
}

/// `record`'s sections' headers under `says`, and their text.
fn headed_texts(
    state: &Arc<InferenceState>,
    conversation: &Conversation,
    record: &FileRecord,
    says: Says,
) -> anyhow::Result<(Vec<String>, Vec<String>)> {
    let texts = member_texts(
        conversation,
        &state.base_conv,
        |ids| decoded(state, ids),
        record,
    )?;
    // A section sealed under a header is its text past it.
    let texts: Vec<String> = texts
        .into_iter()
        .enumerate()
        .map(|(i, text)| match record.header_tokens(i) {
            0 => text,
            _ => text
                .split_once("\n\n")
                .map_or(text.clone(), |(_, body)| body.to_string()),
        })
        .collect();
    let zen = Summariser {
        engine: &state.engine,
        prompt: &state.summary_prompt,
        config: &state.refresh_config,
    };
    let purpose = texts.first().and_then(|t| about(t));
    let headers = texts
        .iter()
        .zip(&record.chunks)
        .map(|(text, c)| {
            let (path, total) = (&record.path, record.lines);
            Ok(match says {
                Says::About => header(path, c.lines, total, text, purpose.as_deref()),
                Says::Names => named_header(path, c.lines, total, text, purpose.as_deref()),
                Says::Summary | Says::Paragraph | Says::Sized => {
                    let length = match says {
                        Says::Paragraph => Some(Length::Paragraph),
                        Says::Summary => Some(Length::Line),
                        _ => Length::of(c.member.tokens as usize),
                    };
                    let name = chunk_name(path, &record.blob, c.lines);
                    let line = length
                        .map(|l| zen.summary(&name, path, c.lines, text, l))
                        .transpose()?;
                    let line = line.as_deref().filter(|l| !l.is_empty());
                    named_header(path, c.lines, total, text, line)
                }
            })
        })
        .collect::<anyhow::Result<Vec<String>>>()?;
    Ok((headers, texts))
}

/// `record` sealed again as `arm` stores it, under a probe record of its own;
/// a folder's listing keeps its text.
fn reseal(
    state: &Arc<InferenceState>,
    record: &FileRecord,
    all: &[FileRecord],
    arm: Arm,
) -> anyhow::Result<FileRecord> {
    let conversation = state.engine.conversation();
    let base = &state.base_conv;
    let (headers, texts) = headed_texts(state, &conversation, record, arm.says)?;
    let blob = format!("{}{}", record.blob, arm.tag());
    let listings = lead_of(&conversation, &record.path, &record.branches);
    let listing_tokens: usize = listings.iter().map(|&s| base.section_tokens(s)).sum();
    let mut behind = base
        .members_prefix(FILES_COLLECTION)
        .map_err(|e| anyhow::anyhow!("the files collection's prefix: {e}"))?
        .led_by(listings, listing_tokens);
    let contents: Vec<String> = headers
        .iter()
        .zip(&texts)
        .map(
            |(head, text)| match arm.header && record.unit == FileUnit::File {
                true => format!("{head}{text}"),
                false => text.clone(),
            },
        )
        .collect();
    if arm.crowd > 0 {
        let others = match arm.stand {
            Stand::Packed | Stand::Near => neighbours(all, &record.path, arm.crowd),
            Stand::Drawn => drawn(all, &record.path, arm.crowd),
        };
        // Each other file's first section: its header and its width.
        let mut stands: Vec<(String, usize)> = Vec::with_capacity(others.len());
        for other in others {
            let (headers, _) = headed_texts(state, &conversation, other, arm.says)?;
            if let (Some(head), Some(first)) = (headers.into_iter().next(), other.chunks.first()) {
                stands.push((head, first.member.tokens as usize));
            }
        }
        let name = |i: usize| format!("{}@{blob}#crowd{i}", record.path);
        if arm.stand == Stand::Packed {
            let content: String = stands.into_iter().map(|(head, _)| head).collect();
            if !content.is_empty() {
                let spec = MemberSpec {
                    name: name(0),
                    content,
                };
                let sealed = seal_one(base, &behind, &[], &spec)?;
                behind = behind.led_by(vec![sealed.section], sealed.tokens);
            }
        } else {
            let own = contents
                .iter()
                .map(|c| width_of(base, c))
                .sum::<anyhow::Result<usize>>()?;
            behind = scaffolded(base, &behind, stands, own, name)?;
        }
    }
    let mut sealed: Vec<SealedMember> = Vec::with_capacity(texts.len());
    // What each probe section opens on, for a reading of its header alone.
    let heads = headers
        .iter()
        .map(|head| {
            let tokens = match arm.header && record.unit == FileUnit::File {
                true => width_of(base, head)? as u32,
                false => 0,
            };
            Ok(SectionHeader {
                tokens,
                summary: String::new(),
            })
        })
        .collect::<anyhow::Result<Vec<SectionHeader>>>()?;
    for (content, c) in contents.into_iter().zip(&record.chunks) {
        let spec = MemberSpec {
            name: chunk_name(&record.path, &blob, c.lines),
            content,
        };
        let member = seal_one(base, &behind, &sealed, &spec)?;
        sealed.push(member);
    }
    let probe = FileRecord {
        content_key: format!("{}{}", record.content_key, arm.tag()),
        blob,
        chunks: record
            .chunks
            .iter()
            .zip(&sealed)
            .map(|(c, m)| ChunkRecord {
                lines: c.lines,
                member: MemberRef {
                    address: m.address,
                    tokens: m.tokens as u32,
                },
            })
            .collect(),
        headers: Some(heads),
        ..record.clone()
    };
    records::put(&conversation, &probe)?;
    Ok(probe)
}

/// `behind` with `stands` standing at its end, each a header sealed after the
/// ones before it and then a gap as wide as the section it heads: what a range
/// is read on, with its sections left out. What is sealed behind it, `own`
/// tokens, stands straight after the last gap and ends at the range's top.
fn scaffolded(
    base: &Sequence,
    behind: &MembersPrefix,
    stands: Vec<(String, usize)>,
    own: usize,
    name: impl Fn(usize) -> String,
) -> anyhow::Result<MembersPrefix> {
    let mut taken = own;
    for (head, width) in &stands {
        taken += width_of(base, head)? + width;
    }
    let mut whole = MembersPrefix {
        prefix: behind.behind(taken, &[]),
        range: None,
        level: behind.level,
        lead: Vec::new(),
        lead_tokens: 0,
        frame: None,
    };
    for (i, (content, width)) in stands.into_iter().enumerate() {
        let spec = MemberSpec {
            name: name(i),
            content,
        };
        let sealed = seal_one(base, &whole, &[], &spec)?;
        whole.prefix.push(PrefixItem::Section(sealed.section));
        whole.prefix.push(PrefixItem::Hole(width));
    }
    Ok(whole)
}

/// The tokens `content` seals as.
fn width_of(base: &Sequence, content: &str) -> anyhow::Result<usize> {
    base.member_token_ids(content)
        .map(|ids| ids.len())
        .map_err(|e| anyhow::anyhow!("encoding a section: {e}"))
}

/// `spec` sealed behind `behind` and `before`, all of it named by its address,
/// so nothing stored behind anything else is restored in its place.
fn seal_one(
    base: &Sequence,
    behind: &MembersPrefix,
    before: &[SealedMember],
    spec: &MemberSpec,
) -> anyhow::Result<SealedMember> {
    let tokens = width_of(base, &spec.content)?;
    let earlier: Vec<SectionId> = before.iter().map(|m| m.section).collect();
    let through = before.iter().map(|m| m.tokens).sum::<usize>() + tokens;
    let whole = MembersPrefix {
        prefix: behind.behind(through, &earlier),
        range: None,
        level: behind.level,
        lead: Vec::new(),
        lead_tokens: 0,
        frame: None,
    };
    base.seal_members_behind(&whole, slice::from_ref(spec), SealAs::Member)
        .map_err(|e| anyhow::anyhow!("sealing {}: {e}", spec.name))?
        .pop()
        .with_context(|| format!("sealing {} answered nothing", spec.name))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(path: &str, unit: FileUnit) -> FileRecord {
        FileRecord {
            content_key: format!("v1:{path}@b"),
            path: path.into(),
            blob: "b".into(),
            unit,
            lines: 1,
            lang: String::new(),
            branches: vec!["main".into()],
            chunks: Vec::new(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    /// **Only the arm with no header of its own and no crowd places the
    /// ingest's records**; every other is sealed for the trial, under a tag
    /// that tells its probes from the ingest's.
    #[test]
    fn only_the_arm_that_seals_nothing_places_the_ingests_records() {
        let arm = |header, crowd| Arm {
            header,
            crowd,
            stand: Stand::Near,
            says: Says::Paragraph,
            live: None,
            from_prompt: false,
            anchors: None,
        };
        assert!(arm(false, 0).ingested());
        assert!(!arm(true, 0).ingested());
        assert!(!arm(false, 8).ingested());
        assert_eq!(arm(true, 0).tag(), "~s10ny");
        assert_eq!(arm(false, 8).tag(), "~s08ny");
    }

    /// **A crowd is the files nearest in the tree**, each once, neither the
    /// file itself nor a folder.
    #[test]
    fn a_crowd_is_the_nearest_files() {
        let all = [
            record("r/b/x.rs", FileUnit::File),
            record("r/a/", FileUnit::Folder),
            record("r/a/two.rs", FileUnit::File),
            record("r/a/one.rs", FileUnit::File),
            record("r/a/one.rs", FileUnit::File),
            record("r/a/me.rs", FileUnit::File),
            record("s/y.rs", FileUnit::File),
        ];
        let paths = |n| -> Vec<&str> {
            neighbours(&all, "r/a/me.rs", n)
                .iter()
                .map(|r| r.path.as_str())
                .collect()
        };
        assert_eq!(paths(3), ["r/a/one.rs", "r/a/two.rs", "r/b/x.rs"]);
        assert_eq!(paths(9).len(), 4);
    }

    /// **A draw is the same for one file each time**, holds each other file
    /// once, and is another file's own.
    #[test]
    fn a_draw_is_a_files_own() {
        let all: Vec<FileRecord> = (0..40)
            .map(|i| record(&format!("r/f{i:02}.rs"), FileUnit::File))
            .chain([record("r/", FileUnit::Folder)])
            .collect();
        let of = |path: &str, n| -> Vec<String> {
            drawn(&all, path, n)
                .iter()
                .map(|r| r.path.clone())
                .collect()
        };
        assert_eq!(of("r/f03.rs", 8), of("r/f03.rs", 8));
        assert_ne!(of("r/f03.rs", 8), of("r/f04.rs", 8));
        let every = of("r/f03.rs", 99);
        assert_eq!(every.len(), 39);
        assert!(!every.contains(&"r/f03.rs".to_string()));
    }
}
