//! A calibration set's conversations, from outside (`crate::experience`): what a
//! request asks recorded, each one ended, and the whole set read back.

use anyhow::Context;
use candle_conversation::files::FileRecord;
use candle_conversation::projection::{decode_events, ExperienceRecord};
use serde::{Deserialize, Serialize};

use super::*;
use crate::experience::{sets, ExperienceAsk, Lessons, Source, ENDED_KEY, SET_KEY};

/// How a set's conversation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Ended {
    /// Its task was answered.
    Answered,
    /// It stopped without an answer.
    GaveUp,
    /// It answered, and named something it never found.
    LeftAGap,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EndReq {
    pub conv_id: String,
    pub ended: Ended,
}

/// A section as a reader of the set sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Named {
    pub key: u64,
    pub path: String,
    pub first: u32,
    pub last: u32,
}

/// One turn's records.
#[derive(Debug, Clone, Serialize)]
pub struct TurnRecords {
    pub turn: u32,
    pub records: Vec<ExperienceRecord>,
}

/// One conversation of a set.
#[derive(Debug, Clone, Serialize)]
pub struct SetConversation {
    pub conv_id: String,
    pub timeline: u64,
    /// As [`EndReq::ended`] said; none while it goes on.
    pub ended: Option<String>,
    pub turns: Vec<TurnRecords>,
}

/// A whole set.
#[derive(Debug, Clone, Serialize)]
pub struct SetRead {
    pub conversations: Vec<SetConversation>,
    /// Every section the records name that the knowledge base still holds.
    pub sections: Vec<Named>,
}

/// The sections of `records` among `keys`, by key.
fn named(records: &[Arc<FileRecord>], keys: &HashSet<u64>) -> Vec<Named> {
    let mut out: Vec<Named> = records
        .iter()
        .flat_map(|r| {
            r.chunks.iter().enumerate().filter_map(|(i, c)| {
                let key = r.section_key(i).0;
                keys.contains(&key).then(|| Named {
                    key,
                    path: r.path.clone(),
                    first: c.lines.first,
                    last: c.lines.last,
                })
            })
        })
        .collect();
    out.sort_by(|a, b| (a.key, &a.path).cmp(&(b.key, &b.path)));
    out.dedup_by_key(|n| n.key);
    out
}

impl InferenceState {
    /// The conversations of sets that have ended: those that teach.
    fn lessons(&self) -> Lessons {
        self.engine
            .known_conversations()
            .into_iter()
            .filter_map(|(tl, _, _, _, _)| {
                let set = self.engine.conversation_metadata_value(tl, SET_KEY)?;
                self.engine.conversation_metadata_value(tl, ENDED_KEY)?;
                Some((
                    tl,
                    Source {
                        set: Some(set),
                        person: None,
                    },
                ))
            })
            .collect()
    }
}

impl ZendSession {
    /// Record what a request asks of `conv_id`'s experience ([`sets::record`]).
    pub fn record_experience(&self, conv_id: &str, ask: &ExperienceAsk) -> Result<(), String> {
        let state = self.loaded().ok_or("the model is not loaded")?;
        sets::record(&state.engine, timeline_for(conv_id), ask)
    }

    /// End a set's conversation: from now on it is one that may teach. Its K/V is
    /// let go, and its tokens, signatures and records stay.
    pub fn end_experience(&self, req: &EndReq) -> anyhow::Result<()> {
        let state = self.loaded().context("the model is not loaded")?;
        let timeline = timeline_for(&req.conv_id);
        let engine = &state.engine;
        anyhow::ensure!(
            engine
                .conversation_metadata_value(timeline, SET_KEY)
                .is_some(),
            "{} is of no set",
            req.conv_id
        );
        anyhow::ensure!(
            self.live_turn(&req.conv_id).is_none(),
            "{} has a reply running",
            req.conv_id
        );
        engine.stop_keeping_windows(timeline);
        let ended = serde_json::to_value(req.ended)?;
        engine.set_conversation_metadata(
            timeline,
            ENDED_KEY,
            ended.as_str().unwrap_or_default(),
        )?;
        engine.set_conversation_archived(timeline, true)?;
        engine.distill_timeline(timeline, DistillMode::ProvenanceOnly)?;
        state.retrieval_scope.set_lessons(state.lessons());
        Ok(())
    }

    /// Everything set `set`'s conversations recorded, of those `opens` admits.
    pub fn read_set(&self, set: &str, opens: impl Fn(&str) -> bool) -> anyhow::Result<SetRead> {
        let state = self.loaded().context("the model is not loaded")?;
        let engine = &state.engine;
        let conversation = engine.conversation();
        let mut keys: HashSet<u64> = HashSet::new();
        let mut conversations = Vec::new();
        for (tl, conv_id, _, _, _) in engine.known_conversations() {
            if engine.conversation_metadata_value(tl, SET_KEY).as_deref() != Some(set)
                || !opens(&conv_id)
            {
                continue;
            }
            let read = conversation.read();
            let turns: Vec<TurnRecords> = read
                .turn_indices(tl)
                .filter_map(|index| {
                    let blob = read.projection_events_blob(tl, index).ok()??;
                    let records: Vec<ExperienceRecord> = decode_events(&blob)
                        .into_iter()
                        .flat_map(|e| e.experience)
                        .collect();
                    (!records.is_empty()).then_some(TurnRecords {
                        turn: index.0,
                        records,
                    })
                })
                .collect();
            for r in turns.iter().flat_map(|t| &t.records) {
                keys.extend(r.reading.iter().chain(&r.found));
                keys.extend(r.hits.iter().map(|h| h.section));
                keys.extend(r.standing.iter().map(|&(s, _)| s));
            }
            conversations.push(SetConversation {
                conv_id,
                timeline: tl.raw(),
                ended: engine.conversation_metadata_value(tl, ENDED_KEY),
                turns,
            });
        }
        Ok(SetRead {
            conversations,
            sections: named(&conversation.files_records(), &keys),
        })
    }
}
