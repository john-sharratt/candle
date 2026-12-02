//! per-projection retrieval probes built from the persisted wide-Q signatures.
//!
//! One retrieval probe per projection event: `projection_probe_cases` walks
//! the substrate's projection records and pairs each event's rolling wide
//! `sign(Q)` window (`ROLLING_BACK` tokens, from `final_wide_window`) with the
//! tool its selection placed, as a `ProbeCase`.

use super::*;

/// A turn's complete per-token wide `sign(Q)` history from its `WideQSig` record —
/// the widened `Signatures` corpus the §74/§77/§78 retrieval scans.
pub(super) fn final_wide_window(
    bytes: &[u8],
) -> Option<Vec<candle_conversation::provenance::WideQSig>> {
    candle_conversation::provenance::decode_wide_sigs(bytes)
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
    pub(super) window: Vec<candle_conversation::provenance::WideQSig>,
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
