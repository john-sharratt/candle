//! How much of a creep rides a step that also carries decode rows.
//!
//! The airtime ratio `R` (`docs/continuous_fair_waves.md` §3) sets how the GPU
//! is *shared* between the creep and the decodes beside it: a co-batched step
//! owes decode its creep share times `R` before the creep rides again. It used
//! to set the *slice* too — `ceil(N / R)` layers a step — and at `R = 1` that is
//! the whole sweep. An 8K-row ingest group at depth rode one decode step for
//! 1.7 s (`.5`, 2026-10-17, `decode:cobatched:step` 28 × 1,737 ms against
//! `decode_only:step` 1,636 × 34 ms), and every decode beside it — the ingest's
//! own summaries — stood still for each of them: ~5 tokens a second where it
//! ran ~100 alone.
//!
//! So a slice is bounded in time as well: no more layers than one decode-only
//! step's worth of creep, learned from what a layer-row of creep has cost on
//! the steps it rode. The share is unchanged — the debt still owes decode the
//! slice times `R` — but it is paid in turns of a step or two, not seconds, so
//! a co-batched step costs at most about twice a decode-only one. With nothing
//! decoding there is nothing to protect and the creep runs its `ceil(N / R)`.
//!
//! **Beside only its own band's decodes the slice is the arrival bound**
//! ([`slice_target`]). Nothing it yields to is decoding (`R = 1`), so the
//! cadence of the decodes beside it is not what the bound protects: they are
//! background work like the creep, and the debt `R = 1` sets — equal airtime —
//! is the whole of what they are owed. A decode-only step's worth of layers
//! under-pays the creep even that: the debt is its share over a decode-only
//! step, repaid by the next decode step, which is longer. BlackWorld's layer
//! ingest (2026-10-29, 3,072-row `Low` cohorts beside 1–3 `Low` decodes) ran
//! co-batched steps of 115 ms against 72 ms decode-only ones, so the creep held
//! 43 ms of every ~190 — under a quarter of the device — and prefilled at
//! 0.5–2.6k tok/s on a card measured at 6.7k. The slice a decode-less creep
//! takes ([`super::prefill::decode_less_slice`]) still bounds what a prompt of
//! a higher band waits at the step's end.

use std::time::Duration;

use crate::projection::DecodePriority;
use crate::tuning::forward::CREEP_COST_WEIGHT;

/// The rows a step carries whole beside decodes for one question held up for a reply, a
/// share: on the 35B about 170 ms of sections' heads, 300,000 tokens deep.
const BESIDE_DECODES: usize = 1024;

/// The most of those a step carries at once, whoever waits: more than a second of one.
const MOST_SHARES: usize = 8;

/// The rows a step carries whole beside `decoding` replies while `waiting` questions have
/// no first word for want of theirs: [`BESIDE_DECODES`] for each question a reply is held
/// up for.
///
/// **A reply's pace is weighed against the people behind it.** One newcomer beside four
/// replies reads its sections' heads in shares each barely notices. Twenty-eight behind
/// one reply read in the same shares had four and a half thousand tokens each to read, a
/// thousand a step between them, and their first words came after 69 s (BlackWorld,
/// 2026-12-28).
pub(super) fn beside_decodes(waiting: usize, decoding: usize) -> usize {
    BESIDE_DECODES * (waiting / decoding.max(1)).clamp(1, MOST_SHARES)
}

/// Whether a creep of `rows` rows, `waiting` prompts of band `work`, sweeps every layer in
/// one step beside `decoding` replies: when people wait for it, as many as the replies it
/// holds up, and it is within what a step carries for them ([`beside_decodes`]).
///
/// **A slice's price is the wide creep's, and a question is not one.** Of thirty-two
/// questions asked together, thirteen had their heads read and were let in after 27 s,
/// 280 rows in all. Beside nine replies they were advanced a slice a step, in steps that
/// ran every layer for the other questions' heads, and but for one question no first word
/// came before 53 s (BlackWorld, 2026-12-28).
///
/// **`decoding` is the replies somebody waits on** (`Scheduler::replies_awaited`). Counted
/// with the journal drafts decoding beside it, one reply was 23: two questions of 70 rows
/// between them crept for 16 s, and the fourteen behind them, who could not join a group
/// under way, had their first words with the last (BlackWorld, 2026-12-28).
pub(super) fn questions_ride_whole(
    work: DecodePriority,
    waiting: usize,
    decoding: usize,
    rows: usize,
) -> bool {
    work == DecodePriority::Urgent
        && waiting >= decoding
        && rows <= beside_decodes(waiting, decoding)
}

/// How long a creep slice may run beside decode rows: one decode-only step's
/// worth (`slice_steps` of them) while the creep yields to a decode beside it
/// (`yields`) — an outranking band, or `High` beside `High` — and otherwise the
/// arrival bound `arrival` a decode-less creep takes. `None` while no
/// decode-only step has been measured, which takes a single layer.
pub(super) fn slice_target(
    yields: bool,
    decode_only: Option<Duration>,
    slice_steps: f64,
    arrival: Duration,
) -> Option<Duration> {
    if yields {
        decode_only.map(|d| d.mul_f64(slice_steps))
    } else {
        Some(arrival)
    }
}

/// Where a creep's window ends, and how many head blocks it runs: `budget`
/// layers on from `cursor` in a sweep of `n` trunk layers whose last also runs
/// `head` blocks past the trunk (`ManagedBatchedModel::sweep_head_layers`), each
/// counted as one more layer of the sweep.
///
/// **A window that reaches the last trunk layer pays for the head.** The head
/// runs over every row of the step that completes the trunk, so a slice priced
/// on trunk layers alone overran by the head's whole pass over the creep's rows:
/// on BlackWorld (2026-11-15) a 44 ms decode step spent 25 ms in Qwen3.8-Flash-
/// Next's draft head, 234 experts routed beside a trunk carrying a few decode
/// rows. So a budget that covers the last trunk layer but not its head stops one
/// layer short, and the next step carries the last layer and the head together —
/// unless the last layer is all that is left, which runs with its head whatever
/// the budget, because a creep always advances.
pub(super) fn window_end(cursor: usize, budget: usize, n: usize, head: usize) -> (usize, usize) {
    let budget = budget.max(1);
    let left = n.saturating_sub(cursor);
    if left == 0 {
        return (n, 0);
    }
    if budget >= left + head {
        return (n, head);
    }
    if budget >= left {
        return if left > 1 { (n - 1, 0) } else { (n, head) };
    }
    (cursor + budget, 0)
}

/// Whether a creep whose members carry `member_rows` this step sweeps every
/// layer left in one step, as a stencil's static run does: when every member
/// is within the model's short span (`span`,
/// `ManagedBatchedModel::short_span_rows`).
///
/// **A short prompt is a stencil run, not a creep.** Within the short span a
/// recurrent stack writes the rows into its timeline and claims no prefill
/// scratch, and the rows route about what a few decode rows do, so a layer of
/// them costs what a decode row's layer does. The slice's per-layer floor is
/// learned from wide creeps, which route most of a layer's experts: priced at
/// it, a 7-row prompt on the RTX 3090 (a ~60 ms layer floor against a 95 ms
/// decode step, a 250 ms decode-less slice) advanced one to four layers a
/// step, every step a forward of its own. Swept whole it costs one forward. A
/// card that holds its experts pays the same for slicing in another coin: on
/// BlackWorld (2026-11-23, 72 GB, eight answers in flight) 75 of 241 prefill
/// forwards in 27 minutes carried nine rows or fewer, each beside six to eight
/// waiting decodes. A stack with no short span (`None`) slices every creep.
pub(super) fn sweeps_whole(
    span: Option<usize>,
    mut member_rows: impl Iterator<Item = usize>,
) -> bool {
    let Some(span) = span else {
        return false;
    };
    let mut any = false;
    member_rows.all(|rows| {
        any = true;
        rows <= span
    }) && any
}

/// Short spans a short prompt may ride in: a prompt of up to this many spans
/// is cut into pieces of the span ([`short_piece`]), each swept whole on a
/// step of its own, rather than claiming the prefill scratch a longer span
/// writes.
pub(super) const SHORT_PIECES: usize = 4;

/// The piece a prompt with `left` rows still to prefill is cut to, when it
/// rides in short spans: a prompt of at most [`SHORT_PIECES`] spans of the
/// model's short span (`span`) rides one span a step, as a stencil's played
/// run does — each piece written into the recurrent timeline, none claiming
/// the prefill scratch, and the whole of it priced without one. `None` for a
/// longer prompt or a stack with no short span.
pub(super) fn short_piece(span: Option<usize>, left: usize) -> Option<usize> {
    span.filter(|&s| s > 0 && left <= s.saturating_mul(SHORT_PIECES))
}

/// The newest step's weight in [`next_layer_row_cost`] ([`CREEP_COST_WEIGHT`]).
fn cost_weight() -> f64 {
    CREEP_COST_WEIGHT.get().clamp(0.0, 1.0)
}

/// Layers a creep of `rows` rows advances beside decode rows: at most `cap`
/// (`ceil(N / R)`, and what is left of the sweep), at least one, and no more
/// than fit in `target` (a decode-only step) at the larger of `per_layer_row`
/// times the rows and `per_layer` — what a layer of creep has cost whatever
/// its rows. Unmeasured, a single layer — which errs toward the decodes and
/// measures.
///
/// **A layer costs what its experts cost, not only what its rows do.** On a
/// model that streams its experts, a layer of creep pays for staging every
/// expert its rows route, which a few hundred rows already route most of: a
/// prompt's layer on Qwen3.8-Flash-Next over the RTX 3090's PCIe 3.0 link is
/// ~60 ms at any width. Priced per row alone, the cost learned from a wide
/// slice predicted a few milliseconds for a narrower one, and slices of ~15
/// layers rode a 95 ms decode step: co-batched steps of 772 ms, 46% of the
/// wall clock, every decode beside them standing still for each (WhiteWorld,
/// 2026-10-26). The per-layer term is the floor the rows cannot go under.
pub(super) fn time_bounded_layers(
    cap: usize,
    rows: usize,
    per_layer_row: Option<Duration>,
    per_layer: Option<Duration>,
    target: Option<Duration>,
) -> usize {
    let cap = cap.max(1);
    let (Some(cost), Some(target)) = (per_layer_row, target) else {
        return 1;
    };
    let by_rows = cost.as_secs_f64() * rows.max(1) as f64;
    let per_layer = by_rows.max(per_layer.map_or(0.0, |d| d.as_secs_f64()));
    if per_layer <= 0.0 {
        return cap;
    }
    ((target.as_secs_f64() / per_layer) as usize).clamp(1, cap)
}

/// What a layer-row of creep costs after a step of length `step` that carried
/// `layer_rows` of it beside decode rows a decode-only step takes
/// `decode_only` for: the step's excess over decode, per layer-row, folded
/// into an exponential average. A step no longer than decode-only teaches
/// nothing.
pub(super) fn next_layer_row_cost(
    avg: Option<Duration>,
    step: Duration,
    decode_only: Duration,
    layer_rows: usize,
) -> Option<Duration> {
    if layer_rows == 0 {
        return avg;
    }
    let excess = step.saturating_sub(decode_only);
    if excess.is_zero() {
        return avg;
    }
    let sample = excess.div_f64(layer_rows as f64);
    Some(match avg {
        None => sample,
        Some(a) => {
            let w = cost_weight();
            a.mul_f64(1.0 - w) + sample.mul_f64(w)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// **A step carries a share for each question a reply is held up for**: one share
    /// while the replies are as many, a whole one each past that, eight at most.
    #[test]
    fn a_step_carries_a_share_for_each_question_behind_a_reply() {
        assert_eq!(beside_decodes(0, 16), 1024);
        assert_eq!(beside_decodes(1, 4), 1024);
        assert_eq!(beside_decodes(7, 4), 1024);
        assert_eq!(beside_decodes(8, 4), 2048);
        assert_eq!(beside_decodes(28, 4), 7168);
        assert_eq!(beside_decodes(32, 1), 8192);
        assert_eq!(beside_decodes(3, 0), 3072);
    }

    /// **Questions as many as the replies ride whole**, within their share; fewer, a wider
    /// creep, and any band nobody waits on are sliced.
    #[test]
    fn questions_as_many_as_the_replies_ride_whole() {
        let urgent = DecodePriority::Urgent;
        assert!(questions_ride_whole(urgent, 13, 9, 280));
        assert!(questions_ride_whole(urgent, 39, 2, 860));
        assert!(questions_ride_whole(urgent, 2, 1, 70));
        assert!(!questions_ride_whole(urgent, 2, 23, 70));
        assert!(questions_ride_whole(urgent, 1, 1, 1024));
        assert!(!questions_ride_whole(urgent, 1, 1, 1025));
        assert!(!questions_ride_whole(urgent, 8, 9, 200));
        assert!(!questions_ride_whole(DecodePriority::High, 13, 9, 280));
        assert!(!questions_ride_whole(DecodePriority::Low, 13, 0, 280));
    }

    /// **A creep that yields is bounded by the decode cadence; one beside only
    /// its own band takes the arrival bound.** The measured case: 72 ms
    /// decode-only steps, a 250 ms arrival bound.
    #[test]
    fn a_slice_is_the_decode_cadence_only_where_the_creep_yields() {
        assert_eq!(slice_target(true, Some(ms(72)), 1.0, ms(250)), Some(ms(72)));
        assert_eq!(
            slice_target(true, Some(ms(72)), 2.0, ms(250)),
            Some(ms(144))
        );
        assert_eq!(
            slice_target(true, None, 1.0, ms(250)),
            None,
            "unmeasured, a layer"
        );
        assert_eq!(
            slice_target(false, Some(ms(72)), 1.0, ms(250)),
            Some(ms(250))
        );
        assert_eq!(slice_target(false, None, 1.0, ms(250)), Some(ms(250)));
        // The 3,072-row cohort ran four layers in a 43 ms share, ~3.5 µs a
        // layer-row: the arrival bound carries twenty-three.
        let cost = Duration::from_nanos(3_500);
        assert_eq!(
            time_bounded_layers(48, 3_072, Some(cost), None, Some(ms(250))),
            23
        );
    }

    /// **The 1.7 s step, bounded.** 8,190 rows at 4.4 µs a layer-row is ~36 ms
    /// a layer; beside a 34 ms decode-only step that is one layer, not the 48
    /// a ratio of one allowed.
    #[test]
    fn a_whole_sweep_beside_decodes_becomes_a_layer() {
        let cost = Duration::from_nanos(4_400);
        assert_eq!(
            time_bounded_layers(48, 8_190, Some(cost), None, Some(ms(34))),
            1
        );
        // A short prompt's layers are cheap: many fit.
        assert_eq!(
            time_bounded_layers(48, 160, Some(cost), None, Some(ms(34))),
            48
        );
        // Never past the cap the ratio sets.
        assert_eq!(
            time_bounded_layers(3, 160, Some(cost), None, Some(ms(34))),
            3
        );
    }

    /// **A layer's own cost is the floor.** The WhiteWorld case: a per-row cost
    /// learned from a wide slice put 300 rows at 3 ms a layer, and 31 layers in
    /// a 95 ms decode step; each layer costs ~60 ms whatever its rows, so one
    /// fits.
    #[test]
    fn a_layer_that_streams_its_experts_rides_alone() {
        let row = Duration::from_nanos(10_000);
        assert_eq!(
            time_bounded_layers(48, 300, Some(row), None, Some(ms(95))),
            31
        );
        assert_eq!(
            time_bounded_layers(48, 300, Some(row), Some(ms(60)), Some(ms(95))),
            1
        );
        // Where the rows cost more than the layer's floor, the rows decide.
        assert_eq!(
            time_bounded_layers(48, 8_190, Some(row), Some(ms(1)), Some(ms(250))),
            3
        );
    }

    /// **A short creep sweeps whole.** Every member within the short span
    /// sweeps; one member past it, an empty creep, or a stack with no short
    /// span all slice.
    #[test]
    fn a_short_creep_sweeps_whole() {
        assert!(sweeps_whole(Some(8), [7].into_iter()));
        assert!(sweeps_whole(Some(8), [8, 3, 1].into_iter()));
        assert!(
            !sweeps_whole(Some(8), [7, 9].into_iter()),
            "one past the span"
        );
        assert!(!sweeps_whole(Some(8), [].into_iter()), "no creep");
        assert!(!sweeps_whole(None, [7].into_iter()), "no short span");
    }

    /// **A prompt of up to four short spans rides one span a step.** Past four,
    /// or on a stack with no short span, it is not cut.
    #[test]
    fn a_prompt_of_four_spans_rides_in_short_pieces() {
        assert_eq!(short_piece(Some(8), 7), Some(8));
        assert_eq!(short_piece(Some(8), 32), Some(8));
        assert_eq!(short_piece(Some(8), 33), None, "past four spans");
        assert_eq!(short_piece(None, 7), None, "no short span");
        assert_eq!(short_piece(Some(0), 0), None, "a zero span");
        // 20 rows ride 8, 8 and 4: every piece within the span, so each sweeps.
        let pieces: Vec<usize> = std::iter::successors(Some(20usize), |l| l.checked_sub(8))
            .take_while(|&l| l > 0)
            .map(|l| l.min(short_piece(Some(8), 20).unwrap()))
            .collect();
        assert_eq!(pieces, vec![8, 8, 4]);
        assert!(sweeps_whole(Some(8), pieces.into_iter()));
    }

    /// The WhiteWorld case the rule replaces: a 7-row creep beside a 95 ms
    /// decode step at a 60 ms layer floor took one layer of 48.
    #[test]
    fn a_short_creep_priced_at_the_layer_floor_took_a_layer() {
        let row = Duration::from_nanos(10_000);
        assert_eq!(
            time_bounded_layers(48, 7, Some(row), Some(ms(60)), Some(ms(95))),
            1
        );
        assert!(sweeps_whole(Some(8), [7].into_iter()));
    }

    /// Unmeasured, the first slice is one layer.
    #[test]
    fn an_unmeasured_creep_rides_a_single_layer() {
        assert_eq!(time_bounded_layers(48, 8_190, None, None, Some(ms(34))), 1);
        assert_eq!(time_bounded_layers(48, 8_190, Some(ms(1)), None, None), 1);
    }

    /// The cost is the step's excess over decode-only, per layer-row, and it
    /// averages: the first sample stands, later ones move it by a quarter.
    #[test]
    fn the_layer_row_cost_is_the_excess_over_decode() {
        let first = next_layer_row_cost(None, ms(70), ms(34), 8_000).unwrap();
        assert_eq!(first, Duration::from_nanos(4_500));
        let second = next_layer_row_cost(Some(first), ms(34 + 72), ms(34), 8_000).unwrap();
        assert_eq!(second, Duration::from_nanos(4_500 * 3 / 4 + 9_000 / 4));
        assert_eq!(
            next_layer_row_cost(Some(first), ms(30), ms(34), 8_000),
            Some(first)
        );
        assert_eq!(next_layer_row_cost(None, ms(70), ms(34), 0), None);
    }

    /// **A window that reaches the last trunk layer has budgeted the head.**
    /// Flash-Next's 48 trunk layers and one head block: a budget that covers
    /// the trunk and the head runs both; one that covers the trunk alone stops a
    /// layer short, leaving the last layer and the head for the next step; and
    /// a window short of the end is untouched.
    #[test]
    fn a_window_reaching_the_trunks_end_pays_for_the_head() {
        assert_eq!(window_end(40, 9, 48, 1), (48, 1), "trunk and head fit");
        assert_eq!(window_end(40, 8, 48, 1), (47, 0), "the head does not fit");
        assert_eq!(window_end(40, 3, 48, 1), (43, 0), "short of the end");
        assert_eq!(window_end(47, 2, 48, 1), (48, 1), "the last and the head");
    }

    /// **A creep always advances**: the last trunk layer alone, its budget one,
    /// still runs with its head; a zero budget is one layer.
    #[test]
    fn the_last_layer_runs_with_its_head_whatever_the_budget() {
        assert_eq!(window_end(47, 1, 48, 1), (48, 1));
        assert_eq!(window_end(10, 0, 48, 1), (11, 0));
        assert_eq!(window_end(48, 3, 48, 1), (48, 0), "nothing left to run");
    }

    /// Without a head the window is the trunk's alone.
    #[test]
    fn without_a_head_the_window_is_the_budget() {
        assert_eq!(window_end(40, 8, 48, 0), (48, 0));
        assert_eq!(window_end(40, 20, 48, 0), (48, 0));
        assert_eq!(window_end(40, 3, 48, 0), (43, 0));
    }
}
