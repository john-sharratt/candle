//! A calibration set's conversations, from outside (`crate::experience`): what a
//! request asks recorded, each one ended, and the whole set read back.

use std::fs;

use anyhow::Context;
use candle_conversation::files::{window_log, FileRecord};
use candle_conversation::projection::{decode_events, ExperienceRecord};
use candle_conversation::provenance::three_phase::run::Asked;
use serde::{Deserialize, Serialize};

use super::*;
use crate::experience::{
    set_name, sets, ExperienceAsk, Lessons, Source, DRAWS_KEY, ENDED_KEY, SET_KEY,
};
use crate::retrieval_scope::Reader;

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

/// Windows of a set to be read again.
#[derive(Debug, Clone, Deserialize)]
pub struct ReplayReq {
    pub set: String,
    pub windows: Vec<ReplayWindow>,
}

/// One window: whose it is, its record's `capture`, the files known to answer it
/// and those to be read for it whatever phase 1 thinks.
#[derive(Debug, Clone, Deserialize)]
pub struct ReplayWindow {
    pub timeline: u64,
    pub capture: u64,
    #[serde(default)]
    pub answers: Vec<String>,
    #[serde(default)]
    pub also: Vec<String>,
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
    /// The conversations that teach at `now`, and whose each is: a set's once it
    /// has ended, and a person's once it has ended well ([`ended_well`]).
    fn lessons(&self, now: u64) -> Lessons {
        let engine = &self.engine;
        engine
            .known_conversations()
            .into_iter()
            .filter_map(|(tl, conv_id, _, _, _)| {
                if let Some(set) = engine.conversation_metadata_value(tl, SET_KEY) {
                    engine.conversation_metadata_value(tl, ENDED_KEY)?;
                    let source = Source {
                        set: Some(set),
                        person: None,
                    };
                    return Some((tl, source));
                }
                // One held to a set's lessons is a test, and teaches nothing.
                if engine.conversation_metadata_value(tl, DRAWS_KEY).is_some() {
                    return None;
                }
                let person = self.retrieval_scope.reader_of(&conv_id).name()?.to_string();
                let last = engine
                    .timeline_turn_wall_ms(tl)
                    .iter()
                    .map(|&(_, ms)| ms)
                    .max();
                let answered = resume::unfinished(engine, tl).is_none();
                ended_well(answered, last, now).then(|| {
                    let source = Source {
                        set: None,
                        person: Some(person),
                    };
                    (tl, source)
                })
            })
            .collect()
    }

    /// Learn from every conversation that teaches now, and draw on them from the
    /// next selection on.
    fn learn(&self) {
        let lessons = self.lessons(now_ms());
        let teaching: Vec<TimelineId> = lessons.keys().copied().collect();
        self.retrieval_scope.set_lessons(lessons);
        let learned = self.engine.conversation().learn_steps(&teaching);
        if learned.turns > 0 {
            tracing::info!(
                target: "zend::experience",
                conversations = teaching.len(),
                turns = learned.turns,
                steps = learned.steps,
                "learned from stored conversations",
            );
        }
    }
}

/// How long a person's conversation is quiet before it teaches.
const QUIET: Duration = Duration::from_secs(3600);

/// How often what has ended since is learned from.
const LEARN_EVERY: Duration = Duration::from_secs(600);

/// Whether a person's conversation has ended well at `now`: its last turn
/// `answered`, and nothing added for [`QUIET`] since `last`.
fn ended_well(answered: bool, last: Option<u64>, now: u64) -> bool {
    answered && last.is_some_and(|at| now.saturating_sub(at) >= QUIET.as_millis() as u64)
}

/// Learn once now, behind the load, and again every [`LEARN_EVERY`].
pub(super) fn keep_learning(state: Arc<InferenceState>) {
    tokio::spawn(async move {
        loop {
            let learning = Arc::clone(&state);
            let done = tokio::task::spawn_blocking(move || learning.learn()).await;
            if let Err(e) = done {
                tracing::error!(target: "zend::experience", "learning panicked: {e}");
            }
            tokio::time::sleep(LEARN_EVERY).await;
            if state.leaving.is_leaving() {
                return;
            }
        }
    });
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
        state.learn();
        Ok(())
    }

    /// Run windows kept for a set through the three phases again: `req`'s, each by
    /// its conversation and name, in the order asked. The dump of every phase's
    /// data is their answer.
    pub fn replay_set(&self, req: &ReplayReq) -> anyhow::Result<Vec<u8>> {
        let state = self.loaded().context("the model is not loaded")?;
        let set = set_name(&req.set).map_err(anyhow::Error::msg)?;
        let mut windows = Vec::with_capacity(req.windows.len());
        let mut asked = Vec::with_capacity(req.windows.len());
        for w in &req.windows {
            let timeline = TimelineId::from_raw(w.timeline).context("timeline 0")?;
            let path = window_log::path_of(
                &sets::windows_folder(state.workspace.root(), set, timeline),
                w.capture,
            );
            let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
            windows.push(window_log::decode(&bytes)?);
            asked.push(Asked {
                id: format!("{}/{}", w.timeline, w.capture),
                answers: w.answers.clone(),
                also: w.also.clone(),
            });
        }
        let reader = Reader::nobody();
        let ctx = { state.base_conv.probe_ctx() };
        let report = ctx.replay_windows(&windows, &asked, |path| reader.reads(path))?;
        Ok(report.dump.encode())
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

#[cfg(test)]
mod tests {
    use super::*;

    /// **A person's conversation teaches once it is answered and quiet**: not
    /// with a reply unfinished, not within the hour, and not with no turn.
    #[test]
    fn a_conversation_teaches_once_answered_and_quiet() {
        let hour = 3_600_000;
        assert!(ended_well(true, Some(5), 5 + hour));
        assert!(!ended_well(true, Some(5), 4 + hour));
        assert!(!ended_well(false, Some(5), 5 + hour));
        assert!(!ended_well(true, None, 9 * hour));
    }
}
