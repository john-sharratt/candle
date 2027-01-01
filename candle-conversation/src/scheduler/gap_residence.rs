//! The gap's work on sealed residences (`docs/kv_quantize_in_the_gap.md` §5):
//! the turns the seal gap could not finish, and the idle demote. A turn's seal quantizes its last
//! blocks in gaps of its own, and what the ground could not cover is stored
//! native. Each housekeeping pass then quantizes one such residence's native
//! chunks in a gap and swaps the result in over the hot copy it read, by
//! lineage — so a compaction that relocated the copy meanwhile is installed
//! over, and a residence that moved on keeps what it has.

use std::time::Duration;

use super::turn_seal::{turn_seal, GapSeal};
use super::*;
use crate::substrate::idle_clock::idle_limit;
use crate::substrate::EvictionReport;

impl Scheduler {
    /// Whether something would take the ground idle K/V stands on: the KV side
    /// is under its free setpoint, or the weight zone is smaller than it could
    /// be, so experts stream that would otherwise be resident.
    ///
    /// On a card that holds every expert the second is false and idle K/V may
    /// stay; on a smaller one it is true for as long as the model runs.
    pub(super) fn ground_is_wanted(&self) -> bool {
        let experts_short = self
            .published_expert_stats()
            .is_some_and(|s| s.zone_max_bytes > 0 && s.zone_bytes < s.zone_max_bytes);
        experts_short || self.vram_under_pressure()
    }

    /// Drop the hot copy of every residence unused for the limit the pressure
    /// gives (`idle_clock`) whose warm or cold copy holds the same bytes, on
    /// every substrate this scheduler serves. The next `elevate_to_hot` lifts it
    /// again.
    pub(super) fn demote_idle_hot(&mut self) {
        let wanted = self.ground_is_wanted();
        let limit = idle_limit(wanted);
        let shed = self.shed_idle(limit, u64::MAX);
        if shed.count > 0 {
            tracing::debug!(
                target: "candle_conversation::persistence::tier",
                residences = shed.count,
                mib = shed.bytes >> 20,
                limit_s = limit.as_secs(),
                ground_is_wanted = wanted,
                "idle demote: dropped the hot copy of residences no wave has attended"
            );
        }
    }

    /// Drop hot copies unused for `limit`, the longest unused of each substrate
    /// first, until `target_bytes` are freed.
    pub(super) fn shed_idle(&self, limit: Duration, target_bytes: u64) -> EvictionReport {
        let mut shed = EvictionReport::default();
        for conversation in self.distinct_substrates() {
            let left = target_bytes.saturating_sub(shed.bytes);
            if left == 0 {
                break;
            }
            let here = conversation.read().demote_idle_hot_to_free(limit, left);
            shed.count += here.count;
            shed.bytes += here.bytes;
        }
        shed
    }

    /// Quantize the oldest pending-warm turn residence that still holds
    /// native chunks, across every substrate this scheduler serves. Nothing
    /// when none does.
    pub(super) fn quantize_a_native_residence(&mut self) {
        let session_policy = self.session.seal_policy();
        for conversation in self.distinct_substrates() {
            let Some((idx, hot, cc)) = conversation.read().native_pending_warm() else {
                continue;
            };
            let GapSeal::Policy(policy) = turn_seal(session_policy.as_ref(), cc) else {
                continue;
            };
            let t = Instant::now();
            let done = self.session.gap_quantize_sealed(&policy, &hot[..]);
            self.kv_gap.spent(t.elapsed());
            match done {
                Ok(Some(done)) => {
                    self.kv_gap.sealed(&done.caught);
                    self.kv_gap.residence(&done);
                    if !conversation
                        .read()
                        .install_gap_quantized(idx, &hot, done.seqs)
                    {
                        tracing::debug!(
                            target: "candle_conversation::scheduler::kv_gap",
                            residence = idx.0,
                            "gap-quantized residence moved on before its install"
                        );
                    }
                }
                Ok(None) => {}
                Err(e) => tracing::warn!(
                    target: "candle_conversation::scheduler::kv_gap",
                    residence = idx.0,
                    "gap quantize of a native residence failed: {e}"
                ),
            }
            return;
        }
    }
}
