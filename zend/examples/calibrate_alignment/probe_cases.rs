//! per-projection retrieval probes built from the persisted signatures.
//!
//! One retrieval probe per projection event: `projection_probe_cases` walks
//! the substrate's projection records and pairs each event's rolling window of
//! signature records (`ROLLING_BACK` tokens, from `final_wide_window`) with
//! the tool its selection placed, as a `ProbeCase`.

use super::*;
use candle_conversation::provenance::sig_v2::decode_records;
use candle_conversation::provenance::sig_v2::record::SIGNS_AT;
use candle_conversation::provenance::SigRecord;

/// A turn's complete per-token signature history from its stored record — the
/// corpus the §77/§78 retrieval scans.
pub(super) fn final_wide_window(bytes: &[u8]) -> Option<Vec<SigRecord>> {
    decode_records(bytes).ok()
}

/// A record's sign bits as words: every head's signs at every signed layer,
/// the bits the §77/§78 vote counts agreement over.
pub(super) fn sign_words(r: &SigRecord) -> Vec<u64> {
    r.0[SIGNS_AT..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| u64::from_le_bytes(*w))
        .collect()
}

/// Whether a record's signs are dead: every sign bit set or none — what a Q
/// read as all zero gives, and real zero-mean Q never does.
pub(super) fn signs_dead(r: &SigRecord) -> bool {
    let signs = &r.0[SIGNS_AT..];
    signs.iter().all(|&b| b == 0xFF) || signs.iter().all(|&b| b == 0)
}

/// Rolling wide-Q lookback: how many tokens of live `sign(Q)` immediately
/// preceding a projection point form that projection's lookup signature. This is
/// the production reprojection query — at each reprojection the retriever keys on
/// the last `ROLLING_BACK` tokens of Q, not the whole turn.
pub(super) const ROLLING_BACK: usize = 64;

/// One retrieval probe = a single projection event: the rolling wide-Q window
/// ending at the projection point, the `tools` section that projection locked,
/// and the conversation (turn stream) it belongs to so probe and gallery can be
/// held out by conversation.
pub(super) struct ProbeCase {
    pub(super) tool: String,
    pub(super) conv: u64,
    pub(super) window: Vec<SigRecord>,
}

/// Build per-projection probe cases from the substrate. For every projection
/// event that locked a `tools` section, the lookup signature is the last
/// `ROLLING_BACK` tokens of the turn's wide-Q `sign(Q)` history ending at the
/// projection point (`assistant_content_start + end_token`). Early projections
/// naturally reach back through the think block into the user-prompt prefill;
/// later ones ride the reasoning — exactly the query production reprojection
/// issues. The tool label comes from the projection event's own selection, so
/// each probe's ground truth is the substrate-native provenance marker.
pub(super) fn projection_probe_cases(substrate: &Substrate) -> Vec<ProbeCase> {
    use candle_conversation::projection::{decode_events, SystemItem};

    let mut cases = Vec::new();
    for (sid, e) in substrate.all_streams() {
        let Some(StreamDecl::Turn(d)) = &e.decl else {
            continue;
        };
        let Some(history) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| substrate.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| final_wide_window(&b))
        else {
            continue;
        };
        if history.is_empty() {
            continue;
        }
        let Some(events) = e
            .projection_events
            .as_ref()
            .and_then(|v| substrate.located_bytes(v, e.ids.projection_events).ok())
            .map(|b| decode_events(&b))
        else {
            continue;
        };
        let asst = d.assistant_content_start() as usize;
        for ev in &events {
            // The `tools` section this projection locked — the provenance label.
            let Some(tool) = ev.selection.system.iter().find_map(|item| match item {
                SystemItem::Collection { name, sections, .. } if name == "tools" => {
                    sections.iter().find(|s| s.selected).map(|s| s.name.clone())
                }
                _ => None,
            }) else {
                continue; // this projection didn't lock a tool — not a scorable probe
            };
            // Rolling-`ROLLING_BACK` wide-Q window ending at the projection point
            // (point-model event: `start_token` is the generated position at
            // which the projection was applied).
            let point = (asst + ev.start_token as usize).min(history.len());
            let lo = point.saturating_sub(ROLLING_BACK);
            let window = history[lo..point].to_vec();
            if window.is_empty() {
                continue;
            }
            cases.push(ProbeCase {
                tool,
                conv: sid.0,
                window,
            });
        }
    }
    cases
}
