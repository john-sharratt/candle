//! The sections' own prefill: every section sealing at once, each alone.
//!
//! Each section is given a twin: a fresh sequence holding, on every KV layer
//! past its own, the section's rows as its slot's prefixed prefill wrote them —
//! borrowed chunks, no copy — and nothing on its own layers. Its token prefix
//! is what its own layers hold, the least of its layers, so each pass of the
//! twins' forward through the model layers below the last own KV layer writes
//! where the last one ended, its attention reading the section's own rows and
//! no others, and its recurrent state begun empty. The passes are ragged
//! forwards over every twin, packed by [`own_pass`]. Once a twin has taken
//! every token its own layers' records are read, and the twin and its state
//! released; the records hold the chunks.
//!
//! A pass the device has no room for ([`waits_for_ground`]) ends the prefill:
//! the frontier is lowered by what the tier was short of, every twin is
//! released, and each section not yet through waits to be prefilled again
//! once there is ground.

use std::time::Instant;

use candle_nn::kv_cache::{tier_refusal_shortfall, SealedSequence};

use super::super::section_pack;
use super::super::*;
use super::pass::own_pass;
use super::refusal::waits_for_ground;
use super::{own_layer_end, OWN_KV_LAYERS};

/// How one section's own prefill ended.
pub(in super::super) enum OwnPrefill {
    /// Its own KV layers' records, layer `i` the record of KV layer `i`; none
    /// where the model has no own layers or the section is one token.
    Made(Vec<SealedSequence>),
    /// A pass found no ground before it was through: the refusal, as text.
    Waits(String),
    /// A fault, which fails the section.
    Failed(ConversationError),
}

/// One sealing section's rows on its slot: from `from_block` to the end.
pub(in super::super) struct OwnSection<'a> {
    pub slot: SequenceId,
    pub from_block: usize,
    pub tokens: &'a [u32],
}

/// Where one section's own prefill stands.
enum Own {
    /// Nothing to prefill: a section of one token keeps its prefixed row.
    Stands,
    /// Its twin could not be made.
    Refused(ConversationError),
    /// Its twin, prefilled `done` tokens in; `failed` once a pass refuses it.
    Twin {
        seq: usize,
        done: usize,
        started: bool,
        failed: Option<ConversationError>,
    },
}

impl Scheduler {
    /// Each of `sections` prefilled alone: per section the records of its own
    /// KV layers, layer `i` the record of KV layer `i`, in the windows its seal
    /// cuts. An empty list where the model has no own layers
    /// ([`own_layer_end`]), and for a section of one token, whose one row the
    /// prefill would read on the decode path ([`own_pass`]) and whose prefixed
    /// row stands. A section a refused pass left short [`OwnPrefill::Waits`].
    pub(in super::super) fn prefill_own_layers(
        &mut self,
        sections: &[OwnSection<'_>],
    ) -> Vec<OwnPrefill> {
        let props = self.model.model_core_properties();
        let n_layers = self.session.num_layers();
        let Some(layer_end) = own_layer_end(
            self.model.carries_recurrent_state(),
            props.capture_first,
            props.capture_step,
            n_layers,
        ) else {
            return sections
                .iter()
                .map(|_| OwnPrefill::Made(Vec::new()))
                .collect();
        };
        let began = Instant::now();
        let mut owns: Vec<Own> = sections
            .iter()
            .map(|s| {
                if s.tokens.len() < 2 {
                    Own::Stands
                } else {
                    self.twin_of(s)
                }
            })
            .collect();
        let mut passes = 0usize;
        let mut refused: Option<candle::Error> = None;
        while refused.is_none() {
            let remaining: Vec<usize> = owns
                .iter()
                .zip(sections)
                .map(|(own, s)| match own {
                    Own::Twin {
                        done, failed: None, ..
                    } => s.tokens.len() - done,
                    _ => 0,
                })
                .collect();
            if remaining.iter().all(|&r| r == 0) {
                break;
            }
            let started: Vec<bool> = owns
                .iter()
                .map(|own| matches!(own, Own::Twin { started: true, .. }))
                .collect();
            let room = self.admit_headroom(self.standing_ground_bytes()).free_kv;
            let fresh_allowed = section_pack::fresh_allowance(room, self.recurrent_cost());
            let pass = own_pass(
                &remaining,
                &started,
                self.prefill_pass_budget(),
                fresh_allowed,
            );
            let mut seqs = Vec::with_capacity(pass.len());
            let mut inputs = Vec::with_capacity(pass.len());
            let mut riding = Vec::with_capacity(pass.len());
            for &(i, advance) in &pass {
                let Own::Twin {
                    seq,
                    done,
                    started,
                    failed,
                } = &mut owns[i]
                else {
                    continue;
                };
                if !*started {
                    // Claimed before the forward, as admission claims a turn's:
                    // a fault is this section's alone.
                    match self.model.claim_carried_state(*seq) {
                        Ok(()) => *started = true,
                        Err(e) if waits_for_ground(&e) => {
                            refused = Some(e);
                            break;
                        }
                        Err(e) => {
                            *failed = Some(ConversationError::Model(e));
                            continue;
                        }
                    }
                }
                let part = &sections[i].tokens[*done..*done + advance];
                match Tensor::new(part, &Device::Cpu).and_then(|t| t.unsqueeze(0)) {
                    Ok(input) => {
                        seqs.push(*seq);
                        inputs.push(input);
                        riding.push((i, advance));
                    }
                    Err(e) => *failed = Some(ConversationError::Model(e)),
                }
            }
            if refused.is_some() || riding.is_empty() {
                continue;
            }
            let rows: usize = riding.iter().map(|&(_, a)| a).sum();
            let ran = self
                .model
                .claim_residual(&self.session, rows)
                .and_then(|mut residual| {
                    self.model.forward_wave(
                        &mut self.session,
                        &[],
                        &[],
                        &seqs,
                        &inputs,
                        &[],
                        &[],
                        0,
                        layer_end,
                        Some(&mut residual),
                    )
                })
                .map(|_| ());
            passes += 1;
            let ran = match ran {
                Err(e) if waits_for_ground(&e) => {
                    if let Some(short) = tier_refusal_shortfall(&e) {
                        self.lower_frontier_for(short);
                    }
                    refused = Some(e);
                    continue;
                }
                other => other.map_err(|e| e.to_string()),
            };
            for &(i, advance) in &riding {
                let Own::Twin {
                    seq, done, failed, ..
                } = &mut owns[i]
                else {
                    continue;
                };
                let advanced = match &ran {
                    Ok(()) => self.session.advance_sequence(*seq, advance),
                    Err(e) => Err(candle::Error::Msg(format!(
                        "the sections' own prefill: a pass of {rows} rows failed: {e}"
                    ))),
                };
                match advanced {
                    Ok(()) => *done += advance,
                    Err(e) => *failed = Some(ConversationError::Model(e)),
                }
            }
        }
        let refusal = refused.as_ref().map(|e| e.to_string());
        let out: Vec<OwnPrefill> = owns
            .into_iter()
            .zip(sections)
            .map(|(own, s)| match own {
                Own::Stands => OwnPrefill::Made(Vec::new()),
                Own::Refused(e) => OwnPrefill::Failed(e),
                Own::Twin {
                    seq, done, failed, ..
                } => {
                    let outcome = match (failed, &refusal) {
                        (Some(e), _) => OwnPrefill::Failed(e),
                        (None, Some(why)) if done < s.tokens.len() => {
                            OwnPrefill::Waits(why.clone())
                        }
                        (None, _) => match self.own_records(seq, s.tokens.len()) {
                            Ok(records) => OwnPrefill::Made(records),
                            Err(e) => OwnPrefill::Failed(e),
                        },
                    };
                    let _ = self.model.release_sequence(seq);
                    let _ = self.session.free_sequence(seq);
                    outcome
                }
            })
            .collect();
        tracing::debug!(
            target: "candle_conversation::scheduler::section",
            sections = sections.len(),
            tokens = sections.iter().map(|s| s.tokens.len()).sum::<usize>(),
            passes,
            layer_end,
            refused = refusal.is_some(),
            took_ms = began.elapsed().as_millis() as u64,
            "sections' own KV layers prefilled"
        );
        out
    }

    /// A fresh sequence holding `section`'s rows on every KV layer past its
    /// own, borrowed from its slot, and nothing on its own; left native for
    /// the gap. A twin whose borrow fails is freed again and refused.
    fn twin_of(&mut self, section: &OwnSection<'_>) -> Own {
        let seq = match self.session.create_sequence() {
            Ok(seq) => seq,
            Err(e) => return Own::Refused(ConversationError::Model(e)),
        };
        self.seal_section_natively(SequenceId(seq));
        let borrowed = (|| -> candle::Result<()> {
            for backing in &self.session.backings()[OWN_KV_LAYERS..] {
                let mut rows =
                    backing.record_turn_blocks(section.slot.0, section.from_block, usize::MAX)?;
                rows.drop_empty_tail();
                backing.inject_sealed_at_tail(seq, &rows)?;
            }
            Ok(())
        })();
        match borrowed {
            Ok(()) => Own::Twin {
                seq,
                done: 0,
                started: false,
                failed: None,
            },
            Err(e) => {
                let _ = self.session.free_sequence(seq);
                Own::Refused(ConversationError::Model(e))
            }
        }
    }

    /// The own KV layers' records of twin `seq`, which must hold `rows` rows
    /// on each.
    fn own_records(
        &self,
        seq: usize,
        rows: usize,
    ) -> Result<Vec<SealedSequence>, ConversationError> {
        self.session.backings()[..OWN_KV_LAYERS]
            .iter()
            .enumerate()
            .map(|(layer, backing)| {
                let mut record = backing.record_turn(seq).map_err(ConversationError::Model)?;
                record.drop_empty_tail();
                if record.token_count != rows {
                    return Err(ConversationError::Channel(format!(
                        "own KV layer {layer}: the section's own prefill left {} rows of {rows}",
                        record.token_count
                    )));
                }
                Ok(record)
            })
            .collect()
    }
}
