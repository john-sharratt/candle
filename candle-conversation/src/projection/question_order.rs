//! A section's calibration questions in forced rank order, as the ranking
//! stores it (`docs/calibration_ranking.md` §3.3–§3.4), and which of them the
//! scan keeps (§5).
//!
//! Each question is one signature stream (`CalRecord::sids`), so an order is
//! a list of streams, best first, with what ranked each. **An order stands only
//! for the questions it ranked**: a section calibrated again since holds other
//! streams, and its old order is no order — the section is scanned whole until
//! it is ranked again (§2).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::persistence::record::CustomObjectPayload;
use crate::persistence::streams::StreamId;
use crate::projection::TimelineId;
use crate::substrate::calibration_record::CalRecord;
use crate::substrate::Substrate;

/// Where a section's order is kept: `calibration/rank/{section scan id}`.
pub const QUESTION_ORDER_PREFIX: &str = "calibration/rank/";

/// The key of `section`'s order.
pub fn question_order_key(section: TimelineId) -> String {
    format!("{QUESTION_ORDER_PREFIX}{}", section.raw())
}

/// One question as the ranking scored it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedQuestion {
    /// Its signature stream.
    pub sid: u64,
    /// Where its own section landed among the sections it competed with (its
    /// batch's field), 1 the best.
    pub own_rank: u32,
    /// Its own section's band less the best other section's.
    pub margin: f32,
    /// That best other section's scan id, when one scored above its own.
    pub best_other: Option<u64>,
}

/// A section's questions, best first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuestionOrder {
    pub questions: Vec<RankedQuestion>,
}

impl QuestionOrder {
    /// `scored` in forced rank order: by own rank, then by margin, then by
    /// stream — every question a place of its own.
    pub fn forced(mut scored: Vec<RankedQuestion>) -> Self {
        scored.sort_by(|a, b| {
            a.own_rank
                .cmp(&b.own_rank)
                .then(b.margin.total_cmp(&a.margin))
                .then(a.sid.cmp(&b.sid))
        });
        Self { questions: scored }
    }

    /// Whether this order ranked exactly the questions `sids` names.
    pub fn covers(&self, sids: &[StreamId]) -> bool {
        let ranked: HashSet<u64> = self.questions.iter().map(|q| q.sid).collect();
        let held: HashSet<u64> = sids.iter().map(|s| s.0).collect();
        ranked == held && ranked.len() == self.questions.len()
    }

    /// The JSON it is kept as.
    pub fn to_object(&self, section: TimelineId) -> CustomObjectPayload {
        CustomObjectPayload::new(
            question_order_key(section),
            serde_json::to_value(self).unwrap_or(Value::Null),
        )
    }

    /// The order kept in `obj`, if it holds one.
    pub fn from_object(obj: &CustomObjectPayload) -> Option<Self> {
        serde_json::from_value(obj.blob.clone()).ok()
    }
}

/// Each section's order as last parsed, beside the address of the object it
/// was parsed from: the scan reads every ranked section's order on every
/// selection, and an object is replaced, never changed in place, so the same
/// address is the same order.
static PARSED: LazyLock<Mutex<HashMap<u64, (usize, Arc<QuestionOrder>)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// `section`'s stored order in `sub`, if one is kept — parsed once for each
/// object it is kept as.
pub fn question_order(sub: &Substrate, section: TimelineId) -> Option<Arc<QuestionOrder>> {
    let obj = sub.custom_object(&question_order_key(section))?;
    let at = obj as *const CustomObjectPayload as usize;
    let mut parsed = PARSED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((was, order)) = parsed.get(&section.raw()) {
        if *was == at {
            return Some(Arc::clone(order));
        }
    }
    let order = Arc::new(QuestionOrder::from_object(obj)?);
    parsed.insert(section.raw(), (at, Arc::clone(&order)));
    Some(order)
}

/// Which of `sections` owe a rank — calibrated, and holding no order that
/// ranked exactly the questions their calibration holds now — by index, with
/// that calibration. Reads each section's calibration record and order and
/// builds no gallery: the ranking assembles galleries only for the sections a
/// batch competes among.
pub fn owing_ranks(sub: &Substrate, sections: &[TimelineId]) -> Vec<(usize, Arc<CalRecord>)> {
    let records = sub.calibration_snapshot();
    let mut fresh = Vec::new();
    let owing = sections
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| {
            let cal = sub.calibration_record(id, &records, &mut fresh)?;
            let owes = !cal.sids.is_empty()
                && question_order(sub, id).is_none_or(|o| !o.covers(&cal.sids));
            owes.then_some((i, cal))
        })
        .collect();
    sub.publish_calibration_records(fresh);
    owing
}

/// Which of a section's questions `sids` the scan keeps at `k` a section:
/// `None` keeps every one — no order, an order that ranked other questions,
/// `k` of 0, or `k` at least the questions there are — and otherwise the best
/// `k` of `order`.
pub fn kept_questions(
    order: Option<&QuestionOrder>,
    sids: &[StreamId],
    k: usize,
) -> Option<HashSet<StreamId>> {
    let order = order.filter(|o| o.covers(sids))?;
    if k == 0 || k >= sids.len() {
        return None;
    }
    Some(
        order
            .questions
            .iter()
            .take(k)
            .map(|q| StreamId(q.sid))
            .collect(),
    )
}

/// Where the case `own` stands among `bands` — each with its `raws` beside it
/// to break ties — on one probe: its rank among every case, 1 the best; its
/// band less the best other case's; and that best other case.
pub fn standing(bands: &[f32], raws: &[f32], own: usize) -> (u32, f32, Option<usize>) {
    let key = |j: usize| (bands[j], raws.get(j).copied().unwrap_or(0.0));
    let beats = |j: usize| {
        let (b, r) = key(j);
        let (ob, or) = key(own);
        match b.total_cmp(&ob) {
            Ordering::Greater => true,
            Ordering::Equal => r > or,
            Ordering::Less => false,
        }
    };
    let ahead = (0..bands.len()).filter(|&j| j != own && beats(j)).count();
    let best = (0..bands.len()).filter(|&j| j != own).max_by(|&a, &b| {
        key(a)
            .0
            .total_cmp(&key(b).0)
            .then(key(a).1.total_cmp(&key(b).1))
    });
    let margin = best.map_or(bands[own], |j| bands[own] - bands[j]);
    (ahead as u32 + 1, margin, best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(sid: u64, own_rank: u32, margin: f32) -> RankedQuestion {
        RankedQuestion {
            sid,
            own_rank,
            margin,
            best_other: None,
        }
    }

    fn sids(of: &[u64]) -> Vec<StreamId> {
        of.iter().map(|&s| StreamId(s)).collect()
    }

    /// **A section with no calibration owes no rank.**
    #[test]
    fn an_uncalibrated_section_owes_no_rank() {
        let sub = Substrate::default();
        let ids = [TimelineId::for_test(1), TimelineId::for_test(2)];
        assert!(owing_ranks(&sub, &ids).is_empty());
    }

    /// **A forced order is by own rank, then margin, then stream**: no two
    /// questions share a place.
    #[test]
    fn a_forced_order_is_by_rank_then_margin_then_stream() {
        let order = QuestionOrder::forced(vec![
            q(5, 3, 0.9),
            q(7, 1, -0.2),
            q(9, 1, 1.4),
            q(2, 3, 0.9),
        ]);
        let got: Vec<u64> = order.questions.iter().map(|q| q.sid).collect();
        assert_eq!(got, vec![9, 7, 2, 5]);
    }

    /// **An order stands only for the questions it ranked**: one more, one
    /// fewer or another stream is no order.
    #[test]
    fn an_order_covers_only_the_questions_it_ranked() {
        let order = QuestionOrder::forced(vec![q(1, 1, 0.0), q(2, 2, 0.0)]);
        assert!(order.covers(&sids(&[2, 1])));
        assert!(!order.covers(&sids(&[1, 2, 3])));
        assert!(!order.covers(&sids(&[1])));
        assert!(!order.covers(&sids(&[1, 3])));
    }

    /// **An unranked section, a stale order, a dial at 0 or one past the
    /// questions there are keep every question**; otherwise the best `k`.
    #[test]
    fn the_scan_keeps_every_question_unless_a_standing_order_cuts_it() {
        let held = sids(&[1, 2, 3, 4]);
        let order =
            QuestionOrder::forced(vec![q(1, 4, 0.0), q(2, 1, 0.0), q(3, 2, 0.0), q(4, 3, 0.0)]);
        assert_eq!(kept_questions(None, &held, 2), None, "unranked");
        assert_eq!(
            kept_questions(Some(&order), &sids(&[1, 2, 3, 5]), 2),
            None,
            "calibrated again since"
        );
        assert_eq!(kept_questions(Some(&order), &held, 0), None, "dial at 0");
        assert_eq!(kept_questions(Some(&order), &held, 4), None, "k covers all");
        assert_eq!(
            kept_questions(Some(&order), &held, 2),
            Some(HashSet::from([StreamId(2), StreamId(3)]))
        );
    }

    /// **An order round-trips through its keyed object.**
    #[test]
    fn an_order_round_trips_through_its_object() {
        let order = QuestionOrder::forced(vec![RankedQuestion {
            sid: 8,
            own_rank: 2,
            margin: -0.5,
            best_other: Some(77),
        }]);
        let section = TimelineId::for_test(41);
        let obj = order.to_object(section);
        assert_eq!(obj.key, "calibration/rank/41");
        assert_eq!(QuestionOrder::from_object(&obj), Some(order));
    }

    /// **A case's standing is its place among every case, its band against
    /// the best other's, and that case**; ties on the band go by raw score.
    #[test]
    fn a_cases_standing_is_its_place_margin_and_best_rival() {
        let bands = [0.0, 3.0, 5.0, 3.0];
        let raws = [1.0, 9.0, 2.0, 4.0];
        assert_eq!(standing(&bands, &raws, 2), (1, 2.0, Some(1)));
        assert_eq!(standing(&bands, &raws, 3), (3, -2.0, Some(2)));
        assert_eq!(standing(&bands, &raws, 1), (2, -2.0, Some(2)));
        assert_eq!(standing(&[4.0], &[1.0], 0), (1, 4.0, None));
    }
}
