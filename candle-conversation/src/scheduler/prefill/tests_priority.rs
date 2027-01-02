//! Tests that work is grouped, paced and admitted by the band it runs at, so a
//! person's prompt is not held behind background work.
//!
//! A dialogue's prompt forms its own group, and a `High` group carries only
//! `High` prompts, so its first token does not wait on ingest rows. A second
//! conversation's prompt creeps beside the first's decode at the shared ratio,
//! while ingest takes the dialogue's own ratio. A waiting prompt outranks an
//! ingest creep even when that creep is not throttled. A summary probe decodes
//! at `Normal`, and a decode whose priority does not resolve counts as `High`.

use super::*;

#[cfg(test)]
pub(super) mod priority_admission_tests {
    use std::sync::Arc;

    use super::super::super::tests::{boundary_state, make_test_scheduler};
    use super::super::super::*;
    use super::wave_chunk_tests::dialogue_prefill;
    use super::{high_beside_high_ratio, throttle_ratio};
    use crate::projection::{Conversation, DecodePriority, ReasoningKept};
    use crate::tenant_rank::TenantRank;

    const YAML: &str = r#"
system_prompt:
  sections:
    - id: frame
      content: "frame"
layers:
  - name: dialogue
    window: 8000
    decode_priority: high
    summary:
      turns:
        max_tokens: 256
        user: { system_prompt: s, user_prompt: u }
        assistant: { system_prompt: s, user_prompt: u }
    score_formula: max
    budget: { priority: 40 }
    groups:
      - id: chat
        selection: { kind: top_k, k: 2 }
  - name: ingest
    window: 8000
    decode_priority: low
    summary:
      turns:
        max_tokens: 256
        user: { system_prompt: s, user_prompt: u }
        assistant: { system_prompt: s, user_prompt: u }
    score_formula: max
    budget: { priority: 10 }
    groups:
      - id: files
        selection: { kind: top_k, k: 2 }
"#;

    /// Bind `seq` to `layer`'s group on its own timeline, so its priority
    /// resolves through the schema the way a live slot's does.
    fn bind(sched: &mut Scheduler, builder: &Arc<Builder>, seq: SequenceId, layer: &str, tl: u64) {
        let group = if layer == "dialogue" { "chat" } else { "files" };
        let timeline = TimelineId::from_raw(tl).expect("timeline id");
        sched.slot_targets.insert(
            seq,
            ProjectionTarget {
                layer: builder.id_for_layer(layer).unwrap(),
                group: builder.id_for_group(group).unwrap(),
                timeline,
            },
        );
        sched
            .timeline_projections
            .insert(timeline, Arc::clone(builder));
    }

    /// A slot is projected at the layer of its own conversation, so a setting
    /// of one layer reaches that layer's slots alone; a slot with no
    /// conversation has none.
    #[test]
    fn a_slots_layer_is_its_own_conversations() {
        let (mut sched, _tx) = make_test_scheduler();
        let yaml = YAML.replacen(
            "  - name: dialogue\n",
            "  - name: dialogue\n    reasoning_turns: 3\n    reasoning_tokens: 900\n",
            1,
        );
        let builder = Arc::new(Builder::from_yaml(&yaml).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let dialogue = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        bind(&mut sched, &builder, dialogue, "dialogue", 2);

        let reasoning = |slot| sched.slot_layer(slot).and_then(|l| l.reasoning);
        assert_eq!(
            reasoning(dialogue),
            Some(ReasoningKept {
                turns: 3,
                tokens: 900
            })
        );
        assert_eq!(reasoning(ingest), None);
        assert!(sched.slot_layer(SequenceId(9999)).is_none());
    }

    /// **A dialogue prompt's group is its own.** An ingest prefill queued
    /// first waits for the next group: a `High` group carries `High` prompts
    /// only, so the dialogue's first token does not wait on the ingest's rows.
    /// The ingest still advances — it is not held out of the device, only out
    /// of this group.
    #[test]
    fn a_dialogue_prompts_group_is_its_own() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let dialogue = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        bind(&mut sched, &builder, dialogue, "dialogue", 2);
        sched
            .active_prefills
            .push(dialogue_prefill(ingest, vec![1; 8]));
        sched
            .active_prefills
            .push(dialogue_prefill(dialogue, vec![1; 8]));

        sched.form_wave_group(false);

        let members = sched.wave_prefill_members.clone();
        let seqs: Vec<usize> = members.iter().map(|m| m.seq_id()).collect();
        assert_eq!(seqs, vec![dialogue.0], "the dialogue alone");
        assert_eq!(sched.creep_priority(&members), DecodePriority::High);
        assert_eq!(sched.running_prefills(), 2, "both can advance");
    }

    /// **The forced head is the highest band's.** With admission closed and
    /// nothing in flight, a dialogue turn queued behind ingest is the one the
    /// keep-one-alive rule forces in.
    #[test]
    fn the_forced_head_is_the_highest_bands_first_turn() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let dialogue = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        bind(&mut sched, &builder, dialogue, "dialogue", 2);
        sched
            .prefill_queue
            .push_back(dialogue_prefill(ingest, vec![1; 8]).work);
        sched
            .prefill_queue
            .push_back(dialogue_prefill(dialogue, vec![1; 8]).work);

        let head = sched.pop_highest_band_head().expect("a head");

        assert_eq!(head.sequence_id, dialogue);
        assert_eq!(
            sched.prefill_queue.len(),
            1,
            "the ingest turn keeps its place"
        );
        assert_eq!(sched.prefill_queue[0].sequence_id, ingest);
    }

    /// **A second conversation's prompt creeps beside the first's decode** at
    /// `high_beside_high_ratio`, while an ingest prompt takes the dialogue's own
    /// ratio — and both run every layer in one wave again once that decode is
    /// gone.
    #[test]
    fn a_dialogue_prompt_creeps_beside_a_dialogue_decode_until_it_clears() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let decoding = SequenceId(sched.session.create_sequence().expect("create"));
        let second = SequenceId(sched.session.create_sequence().expect("create"));
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, decoding, "dialogue", 1);
        bind(&mut sched, &builder, second, "dialogue", 2);
        bind(&mut sched, &builder, ingest, "ingest", 3);
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(decoding, state);

        let creep = [WaveMember::Prefill {
            seq_id: second.0,
            advance: 26,
        }];
        let work = sched.creep_priority(&creep);
        assert_eq!(work, DecodePriority::High);
        assert_eq!(sched.airtime_ratio_over(work), high_beside_high_ratio());

        let ingest_creep = [WaveMember::Prefill {
            seq_id: ingest.0,
            advance: 26,
        }];
        let ingest_work = sched.creep_priority(&ingest_creep);
        assert_eq!(ingest_work, DecodePriority::Low);
        assert_eq!(sched.airtime_ratio_over(ingest_work), 64);

        sched.active_decodes.remove(&decoding);
        assert_eq!(sched.airtime_ratio_over(work), 1, "the decode cleared");
        assert_eq!(sched.airtime_ratio_over(ingest_work), 1);
    }

    /// **Tenants are equal; the band decides.** npcd's live conversation
    /// throttles zend's ingest exactly as zend's own would — its creep yields
    /// at the dialogue's ratio — and zend's ingest never holds npcd's
    /// conversation back. Two tenants' ingests run side by side, and keep
    /// running beside the conversation.
    #[test]
    fn a_second_tenants_dialogue_outranks_a_first_tenants_ingest() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let zend = Conversation::new();
        let npcd = || Conversation::new().with_tenant_rank(TenantRank::nth(1).unwrap());
        let zend_ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let npcd_dialogue = SequenceId(sched.session.create_sequence().expect("create"));
        let npcd_ingest = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, zend_ingest, "ingest", 1);
        bind(&mut sched, &builder, npcd_dialogue, "dialogue", 2);
        bind(&mut sched, &builder, npcd_ingest, "ingest", 3);
        sched.slot_conversations.insert(zend_ingest, zend);
        sched.slot_conversations.insert(npcd_dialogue, npcd());
        sched.slot_conversations.insert(npcd_ingest, npcd());

        // Both tenants ingesting, nobody talking: both creep at full speed.
        sched
            .active_prefills
            .push(dialogue_prefill(zend_ingest, vec![1; 8]));
        sched
            .active_prefills
            .push(dialogue_prefill(npcd_ingest, vec![1; 8]));
        assert_eq!(sched.airtime_ratio_over(DecodePriority::Low), 1);

        // npcd's conversation decodes: zend's ingest yields to it at the
        // dialogue's ratio, and both ingests still advance beside it.
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(npcd_dialogue, state);
        let creep = [WaveMember::Prefill {
            seq_id: zend_ingest.0,
            advance: 26,
        }];
        let work = sched.creep_priority(&creep);
        assert_eq!(work, DecodePriority::Low);
        assert_eq!(sched.airtime_ratio_over(work), 64);
        assert_eq!(sched.running_prefills(), 2, "neither ingest is held out");
        sched.form_wave_group(false);
        let seqs: Vec<usize> = sched
            .wave_prefill_members
            .iter()
            .map(|m| m.seq_id())
            .collect();
        assert_eq!(seqs, vec![zend_ingest.0, npcd_ingest.0]);
    }

    /// **A dialogue prompt waiting behind an ingest creep outranks it, throttled
    /// or not.** Every creep step is bounded in time, so an unthrottled group
    /// still takes many steps to reach its boundary. A waiting prompt that does
    /// not outrank it leaves it at its pace.
    #[test]
    fn a_waiting_dialogue_prompt_outranks_an_ingest_creep() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let cast = SequenceId(sched.session.create_sequence().expect("create"));
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let other_ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let prompt = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, cast, "dialogue", 1);
        bind(&mut sched, &builder, ingest, "ingest", 2);
        bind(&mut sched, &builder, other_ingest, "ingest", 3);
        bind(&mut sched, &builder, prompt, "dialogue", 4);
        sched
            .active_prefills
            .push(dialogue_prefill(ingest, vec![1; 8]));
        sched.form_wave_group(false);
        sched.wave_prefill_cursor = 5;

        // Nothing decodes: the creep is unthrottled, and the prompt still
        // outranks it.
        sched
            .active_prefills
            .push(dialogue_prefill(prompt, vec![1; 8]));
        assert!(sched.creep_outranked_by_a_waiting_prompt());

        // The cast decodes: the ingest creep is throttled, the prompt waits.
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(cast, state);
        assert!(sched.creep_outranked_by_a_waiting_prompt());

        // Another ingest prompt waiting does not outrank it.
        sched.active_prefills.pop();
        sched
            .active_prefills
            .push(dialogue_prefill(other_ingest, vec![1; 8]));
        assert!(!sched.creep_outranked_by_a_waiting_prompt());
    }

    /// **The paused ingest creep waits out the dialogue prompt, and a `High`
    /// group carries `High` prompts only.** The group formed beside the paused
    /// creep holds the prompt and neither the paused member nor another
    /// ingest's; the paused creep resumes only once the prompt has run.
    #[test]
    fn a_paused_creep_waits_out_the_prompt_that_outranked_it() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let other_ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let prompt = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        bind(&mut sched, &builder, other_ingest, "ingest", 2);
        bind(&mut sched, &builder, prompt, "dialogue", 3);
        sched
            .active_prefills
            .push(dialogue_prefill(ingest, vec![1; 8]));
        sched.form_wave_group(false);
        sched.wave_prefill_cursor = 5;
        sched.pause_creep();

        sched
            .active_prefills
            .push(dialogue_prefill(other_ingest, vec![1; 8]));
        sched
            .active_prefills
            .push(dialogue_prefill(prompt, vec![1; 8]));
        assert!(!sched.resume_creep(), "the dialogue prompt is waiting");
        sched.form_wave_group(false);
        let seqs: Vec<usize> = sched
            .wave_prefill_members
            .iter()
            .map(|m| m.seq_id())
            .collect();
        assert_eq!(seqs, vec![prompt.0], "the prompt alone");

        // The prompt has run.
        sched.reset_wave_prefill();
        sched
            .active_prefills
            .retain(|p| p.work.sequence_id != prompt);
        assert!(sched.resume_creep());
        assert_eq!(sched.wave_prefill_cursor, 5);
        assert_eq!(sched.wave_prefill_members[0].seq_id(), ingest.0);
    }

    /// A section in flight on `seq`, at `band`, with `tokens` left to ingest.
    fn active_section(seq: SequenceId, band: DecodePriority, tokens: usize) -> ActiveSectionIngest {
        let (response_tx, _rx) = flume::bounded(1);
        ActiveSectionIngest {
            sequence_id: seq,
            section_id: SectionId::new(1),
            tokens: TokenBuffer::from(vec![1u32; tokens]),
            offset: 0,
            seal_block_from: 0,
            address: ContentAddress::default(),
            debug_name: "s".into(),
            seal: SectionSeal::Member { level: 4 },
            export_end: false,
            band,
            response_tx,
            error: None,
            timing: SectionTiming::new(Instant::now(), Instant::now(), Instant::now()),
        }
    }

    /// **A dialogue's own section outranks an ingest creep, and runs apart
    /// from ingest rows.** A journal entry its next turn reads was measured
    /// waiting out a 6,213-row ingest sweep: here it pauses the creep, the group
    /// formed beside it leaves the ingest prompt out, and the paused creep
    /// resumes only once the section has run. A `Low` section changes nothing.
    #[test]
    fn a_dialogues_section_outranks_an_ingest_creep_and_rides_apart() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let other_ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let section = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        bind(&mut sched, &builder, other_ingest, "ingest", 2);
        sched
            .active_prefills
            .push(dialogue_prefill(ingest, vec![1; 8]));
        sched.form_wave_group(true);
        sched.wave_prefill_cursor = 5;

        sched
            .active_section_ingests
            .push(active_section(section, DecodePriority::Low, 38));
        assert!(
            !sched.creep_outranked_by_a_waiting_prompt(),
            "a schema's section is background"
        );

        sched.active_section_ingests[0].band = DecodePriority::High;
        assert!(sched.creep_outranked_by_a_waiting_prompt());
        sched.pause_creep();
        sched
            .active_prefills
            .push(dialogue_prefill(other_ingest, vec![1; 8]));
        assert!(!sched.resume_creep(), "the section is waiting");
        sched.form_wave_group(true);
        assert!(
            sched.wave_prefill_members.is_empty(),
            "no ingest rides beside it; it runs in the standalone section pass"
        );

        // The section has sealed.
        sched.active_section_ingests.clear();
        assert!(sched.resume_creep());
        assert_eq!(sched.wave_prefill_members[0].seq_id(), ingest.0);
    }

    /// Groups that form and run to their boundary until `old` has run its whole prompt,
    /// while `arrive` brings the work that keeps arriving before each. Panics past
    /// `most`.
    fn groups_until_done(
        sched: &mut Scheduler,
        old: SequenceId,
        most: usize,
        mut arrive: impl FnMut(&mut Scheduler),
    ) -> usize {
        for group in 1..=most {
            arrive(sched);
            sched.form_wave_group(true);
            let members = sched.wave_prefill_members.clone();
            sched.complete_wave_group(&members, &[]);
            let done = |p: &ActivePrefill| p.offset >= p.work.tokens.len();
            if sched
                .active_prefills
                .iter()
                .any(|p| p.work.sequence_id == old && done(p))
            {
                return group;
            }
            sched.active_prefills.retain(|p| !done(p));
        }
        let at = sched
            .active_prefills
            .iter()
            .find(|p| p.work.sequence_id == old)
            .map(|p| (p.offset, p.work.tokens.len(), p.passed));
        panic!("the old prompt had not run in {most} groups: {at:?}");
    }

    /// A scheduler with one old prompt on `layer`, four passes long, and the groups it
    /// may take: each fourth one is its own, for at least half a pass.
    fn with_an_old_prompt(layer: &str) -> (Scheduler, Arc<Builder>, SequenceId, usize) {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let old = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, old, layer, 1);
        let pass = sched.prefill_group_budget(usize::MAX);
        sched
            .active_prefills
            .push(dialogue_prefill(old, vec![1; 4 * pass]));
        (sched, builder, old, 8 * 4)
    }

    /// Before each group: a fresh dialogue prompt a pass long, nearer its end than the
    /// old one, and one live section always waiting.
    fn a_busy_dialogue(builder: Arc<Builder>) -> impl FnMut(&mut Scheduler) {
        let mut timeline = 100;
        move |sched| {
            let pass = sched.prefill_group_budget(usize::MAX);
            let prompt = SequenceId(sched.session.create_sequence().expect("create"));
            timeline += 1;
            bind(sched, &builder, prompt, "dialogue", timeline);
            sched
                .active_prefills
                .push(dialogue_prefill(prompt, vec![1; pass]));
            let section = SequenceId(sched.session.create_sequence().expect("create"));
            sched.active_section_ingests.clear();
            sched
                .active_section_ingests
                .push(active_section(section, DecodePriority::High, 2 * pass));
        }
    }

    /// **A steady stream of short prompts and live sections does not hold an old long
    /// one of their band for ever**: passed over by three groups, it has half of the
    /// next.
    #[test]
    fn an_old_long_prompt_finishes_behind_a_stream_of_short_ones() {
        let (mut sched, builder, old, most) = with_an_old_prompt("dialogue");
        groups_until_done(&mut sched, old, most, a_busy_dialogue(builder));
    }

    /// **Nor one of a lower band**, which a live band's group would never carry.
    #[test]
    fn an_old_prompt_of_a_lower_band_finishes_behind_live_ones() {
        let (mut sched, builder, old, most) = with_an_old_prompt("ingest");
        groups_until_done(&mut sched, old, most, a_busy_dialogue(builder));
    }

    /// **Nor one of another adapter**: the group it leads runs its adapter, and the
    /// others wait that one group.
    #[test]
    fn an_old_prompt_of_another_adapter_finishes_behind_the_rest() {
        let (mut sched, builder, old, most) = with_an_old_prompt("dialogue");
        sched
            .session
            .set_sequence_adapter(old.0, Some(Arc::from("tuned")))
            .expect("adapter");
        groups_until_done(&mut sched, old, most, a_busy_dialogue(builder));
    }

    /// **Nor does a live section alone**, whose groups form empty for the step to
    /// carry the section instead.
    #[test]
    fn an_old_ingest_prompt_finishes_behind_live_sections() {
        let (mut sched, _builder, old, most) = with_an_old_prompt("ingest");
        groups_until_done(&mut sched, old, most, |sched| {
            let section = SequenceId(sched.session.create_sequence().expect("create"));
            sched.active_section_ingests.clear();
            sched
                .active_section_ingests
                .push(active_section(section, DecodePriority::High, 64));
        });
    }

    /// **A creep set aside comes back once three groups have gone ahead of it**, and
    /// the prompts still waiting above it do not set it aside again.
    #[test]
    fn a_paused_creep_resumes_after_three_groups_went_ahead() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, ingest, "ingest", 1);
        sched
            .active_prefills
            .push(dialogue_prefill(ingest, vec![1; 8]));
        sched.form_wave_group(false);
        sched.wave_prefill_cursor = 5;
        sched.pause_creep();

        let mut arrive = a_busy_dialogue(builder);
        for _ in 0..3 {
            arrive(&mut sched);
            assert!(!sched.resume_creep(), "a dialogue prompt goes ahead");
            sched.form_wave_group(false);
            let members = sched.wave_prefill_members.clone();
            sched.complete_wave_group(&members, &[]);
        }
        arrive(&mut sched);
        assert!(sched.resume_creep());
        assert_eq!(sched.wave_prefill_members[0].seq_id(), ingest.0);
        assert!(!sched.creep_outranked_by_a_waiting_prompt());
    }

    /// **A section chunk with no creep beside it rides at its own band.** A
    /// schema's sections alone are `Low`; a dialogue's own waiting puts the
    /// batch at `High`, and beside a `High` decode it then yields at `High`
    /// beside `High` rather than at background's 64. A section already creeping
    /// in a group is not counted.
    #[test]
    fn a_standalone_section_chunk_rides_at_its_own_band() {
        let (mut sched, _tx) = make_test_scheduler();
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let journal = SequenceId(sched.session.create_sequence().expect("create"));
        assert_eq!(sched.section_batch_band(), None, "nothing to ride");

        sched
            .active_section_ingests
            .push(active_section(ingest, DecodePriority::Low, 512));
        assert_eq!(sched.section_batch_band(), Some(DecodePriority::Low));

        sched
            .active_section_ingests
            .push(active_section(journal, DecodePriority::High, 38));
        assert_eq!(sched.section_batch_band(), Some(DecodePriority::High));
        assert_eq!(
            throttle_ratio(DecodePriority::High, [DecodePriority::High]),
            high_beside_high_ratio()
        );
        assert_eq!(
            throttle_ratio(DecodePriority::Low, [DecodePriority::High]),
            DecodePriority::High.ratio()
        );

        sched.wave_prefill_members = vec![WaveMember::Section {
            seq_id: journal.0,
            advance: 32,
        }];
        assert_eq!(
            sched.section_batch_band(),
            None,
            "the journal entry creeping in a group outranks the ingest: its \
             debt would hold the group"
        );
        sched.wave_prefill_members.clear();
        sched
            .active_section_ingests
            .retain(|s| s.sequence_id != journal);
        assert_eq!(sched.section_batch_band(), Some(DecodePriority::Low));

        // A dialogue's prompt that can advance holds the ingest section back:
        // it would owe decode 64 times its share, and the debt holds the
        // prompt's creep too.
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let prompt = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, prompt, "dialogue", 1);
        sched
            .active_prefills
            .push(dialogue_prefill(prompt, vec![1; 8]));
        assert_eq!(sched.section_batch_band(), None, "the prompt outranks it");
        sched.active_prefills.clear();
        assert_eq!(sched.section_batch_band(), Some(DecodePriority::Low));
    }

    /// A section chunk runs at the band it was submitted at: a schema's alone
    /// at `Low`, a dialogue's at `High`, and beside a dialogue prompt the group
    /// rides at the prompt's band.
    #[test]
    fn a_creep_runs_at_its_highest_prompt_and_sections_alone_are_low() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let prompt = SequenceId(sched.session.create_sequence().expect("create"));
        let ingest = SequenceId(sched.session.create_sequence().expect("create"));
        let section = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, prompt, "dialogue", 1);
        bind(&mut sched, &builder, ingest, "ingest", 2);

        let alone = [WaveMember::Section {
            seq_id: section.0,
            advance: 32,
        }];
        assert_eq!(sched.creep_priority(&alone), DecodePriority::Low);
        sched
            .active_section_ingests
            .push(active_section(section, DecodePriority::High, 32));
        assert_eq!(sched.creep_priority(&alone), DecodePriority::High);
        sched.active_section_ingests[0].band = DecodePriority::Low;
        assert_eq!(sched.creep_priority(&alone), DecodePriority::Low);

        let mixed = [
            WaveMember::Prefill {
                seq_id: ingest.0,
                advance: 32,
            },
            WaveMember::Prefill {
                seq_id: prompt.0,
                advance: 32,
            },
            WaveMember::Section {
                seq_id: section.0,
                advance: 32,
            },
        ];
        assert_eq!(sched.creep_priority(&mixed), DecodePriority::High);
    }

    /// **A section chunk yields to any tenant's conversation.** zend's
    /// section ingest runs at `Low`, so npcd's dialogue decode holds it to the
    /// dialogue's ratio.
    #[test]
    fn a_section_chunk_yields_to_another_tenants_dialogue() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let zend = Conversation::new();
        let npcd = Conversation::new().with_tenant_rank(TenantRank::nth(1).unwrap());
        let zend_section = SequenceId(sched.session.create_sequence().expect("create"));
        let npcd_dialogue = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, npcd_dialogue, "dialogue", 2);
        sched.slot_conversations.insert(zend_section, zend);
        sched.slot_conversations.insert(npcd_dialogue, npcd);
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(npcd_dialogue, state);

        let creep = [WaveMember::Section {
            seq_id: zend_section.0,
            advance: 32,
        }];
        let work = sched.creep_priority(&creep);
        assert_eq!(work, DecodePriority::Low);
        assert_eq!(sched.airtime_ratio_over(work), 64);
    }

    /// A decode whose priority does not resolve (the titler, a summary probe)
    /// is protected as `High` — the band it is gated in — so it holds back
    /// ingest and a dialogue prompt alike.
    #[test]
    fn an_unresolvable_decode_counts_as_high() {
        let (mut sched, _tx) = make_test_scheduler();
        let probe = SequenceId(sched.session.create_sequence().expect("create"));
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(probe, state);

        assert_eq!(sched.airtime_ratio_over(DecodePriority::Low), 64);
        assert_eq!(sched.airtime_ratio_over(DecodePriority::High), 2);
    }

    /// **A background decode is no reply anybody waits on**: a conversation's decode and
    /// an ingest's stand beside each other, and one reply is awaited, not two.
    #[test]
    fn only_a_conversations_decode_is_a_reply_awaited() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        assert_eq!(sched.replies_awaited(), 0);
        for (layer, timeline) in [("ingest", 1), ("dialogue", 2)] {
            let seq = SequenceId(sched.session.create_sequence().expect("create"));
            bind(&mut sched, &builder, seq, layer, timeline);
            let (state, _rx) = boundary_state();
            sched.active_decodes.insert(seq, state);
        }
        assert_eq!(sched.foreground_decode_width(), 2);
        assert_eq!(sched.replies_awaited(), 1);
    }

    /// **A summary probe decodes at `Normal`**, though its slot is bound to the
    /// dialogue it compresses: it holds ingest back at `Normal`'s ratio and
    /// never paces a dialogue prompt.
    #[test]
    fn a_summary_probe_decodes_at_normal() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let probe = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, probe, "dialogue", 1);
        let (mut state, _rx) = boundary_state();
        state.seal_action = SealAction::CompressionPass { job_id: 7 };
        sched.active_decodes.insert(probe, state);

        assert_eq!(sched.decode_priority_or_high(probe), DecodePriority::Normal);
        assert_eq!(
            sched.airtime_ratio_over(DecodePriority::High),
            1,
            "a Normal probe never holds a dialogue prompt back"
        );
    }

    /// **A `High` creep yields to a `High` decode at the shared ratio**, and
    /// runs at full speed the moment that decode is gone.
    #[test]
    fn a_high_creep_shares_with_a_high_decode_and_runs_whole_when_it_clears() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let decoding = SequenceId(sched.session.create_sequence().expect("create"));
        let prompt = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, decoding, "dialogue", 1);
        bind(&mut sched, &builder, prompt, "dialogue", 2);
        sched
            .active_prefills
            .push(dialogue_prefill(prompt, vec![1; 8]));
        sched.form_wave_group(false);
        let (state, _rx) = boundary_state();
        sched.active_decodes.insert(decoding, state);

        assert_eq!(sched.airtime_ratio_over(DecodePriority::High), 2);
        assert_eq!(sched.airtime_ratio_over(DecodePriority::Low), 64);

        sched.active_decodes.remove(&decoding);
        assert_eq!(
            sched.airtime_ratio_over(DecodePriority::High),
            1,
            "the decode cleared"
        );
    }

    /// A finished decode and a compression pass protect nothing: only a
    /// foreground decode still generating holds work back.
    #[test]
    fn only_a_running_foreground_decode_holds_work_back() {
        let (mut sched, _tx) = make_test_scheduler();
        let builder = Arc::new(Builder::from_yaml(YAML).unwrap());
        let done = SequenceId(sched.session.create_sequence().expect("create"));
        bind(&mut sched, &builder, done, "dialogue", 1);
        let (mut state, _rx) = boundary_state();
        state.finished = true;
        sched.active_decodes.insert(done, state);

        assert_eq!(sched.airtime_ratio_over(DecodePriority::Low), 1);
    }
}
