//! Tests that a turn whose reasoning begins in its prefill seals a span a later
//! projection can take out.
//!
//! Such a prefill ends with the `<think>` its grammar goes on from, so the
//! reasoning starts some tokens ahead of the generated run. The pages are cut by the
//! wave's chunks and the decode's commits, the span is measured by the seal, and the
//! two have to name the same positions: the next turn of the conversation reads this
//! one without the span, and only whole pages can be left out.

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::super::tests::{
        boundary_state, make_test_scheduler_recurrent, RecurrentProbe,
    };
    use super::super::super::*;
    use super::super::tests_wave_admission::wave_chunk_tests::dialogue_prefill;
    use crate::index_pages;
    use crate::turn_layout::{TurnLayout, TurnSegment};

    const IM_END: u32 = 900;
    const OPEN: u32 = 901;
    const CLOSE: u32 = 902;
    const BREAKS: &[u32] = &[IM_END, OPEN, CLOSE];
    /// `…<|im_end|>` and the newline and role line behind it: where the assistant's
    /// own text begins.
    const BODY: u32 = 184;

    /// A record of 180 tokens, the assistant's role line, and its text: the opened
    /// block and the newline the grammar plays into the prefill.
    fn prompt() -> Vec<u32> {
        let mut t = vec![1u32; 179];
        t.push(IM_END);
        t.extend([2, 3, 4, 5]);
        assert_eq!(t.len(), BODY as usize);
        t.extend([OPEN, 6]);
        t
    }

    /// Creep `prompt` through the wave group to its end, the way a turn's prefill
    /// rides it.
    fn prefill(scheduler: &mut Scheduler, probe: &RecurrentProbe, seq: SequenceId) {
        let mut p = dialogue_prefill(seq, prompt());
        p.work.assistant_content_start = BODY;
        scheduler.active_prefills.push(p);
        let total = prompt().len();
        let mut done = 0;
        while done < total {
            scheduler.form_wave_group(false);
            let (members, _, inputs, _) = scheduler.build_wave_group_inputs();
            let rows = inputs[0].dims()[1];
            probe.advance_index(seq.0, rows);
            done += rows;
            if done == total {
                break;
            }
            scheduler.complete_wave_group(&members, &[]);
        }
    }

    /// Seal a turn that wrote `reply` behind [`prompt`]: its layout, and its pages as
    /// the index holds them.
    fn sealed(reply: &[u32]) -> (TurnLayout, Vec<u8>, usize) {
        let (mut scheduler, _tx, probe) = make_test_scheduler_recurrent();
        scheduler.page_break_tokens = BREAKS.to_vec();
        scheduler.boundary_markers.assistant_end = Arc::new(vec![IM_END]);
        let seq = SequenceId(scheduler.session.create_sequence().expect("create"));
        prefill(&mut scheduler, &probe, seq);

        let (mut state, _rx) = boundary_state();
        for (i, &t) in reply.iter().enumerate() {
            state.push_committed(t, Some(CLOSE), BREAKS);
            flush_page_cut(scheduler.model.as_ref(), seq, &mut state);
            // The last token is sampled and never forwarded.
            if i + 1 < reply.len() {
                probe.advance_index(seq.0, 1);
            }
        }
        // The turn's own `<|im_end|>`, forwarded ahead of the seal.
        probe.advance_index(seq.0, 1);

        let prefilled = prompt().len() as u32;
        let total = prefilled + reply.len() as u32;
        let layout = scheduler.build_turn_layout(
            1,
            179,
            BODY,
            total,
            "asked".to_string(),
            "answered".to_string(),
            false,
            prefilled,
            state.think_close_at,
        );
        let held = probe.get_pages(seq.0);
        let pages: Vec<(usize, Vec<u8>)> = held
            .closed
            .iter()
            .chain([&held.tail])
            .filter(|&&w| w > 0)
            .map(|&w| (w as usize, vec![0u8; 4]))
            .collect();
        (layout, index_pages::encode(&pages), total as usize)
    }

    fn span_of(layout: &TurnLayout) -> Option<std::ops::Range<usize>> {
        layout.segments.iter().find_map(|s| match s {
            TurnSegment::Thinking { kv, .. } => kv.map(|kv| kv.range()),
            _ => None,
        })
    }

    /// The span is the whole block, `<think>` to `</think>`, and leaves by whole pages.
    fn leaves(reply: &[u32], thought: usize) {
        let (layout, blob, total) = sealed(reply);
        let span = span_of(&layout).expect("the turn has a reasoning span");
        let start = BODY as usize;
        assert_eq!(span, start..start + thought);
        let bounds = index_pages::boundaries(&blob);
        let kept = index_pages::without_span(&blob, span.clone())
            .unwrap_or_else(|| panic!("{span:?} misses its pages {bounds:?}"));
        let width: usize = index_pages::decode(&kept)
            .expect("pages")
            .iter()
            .map(|(w, _)| w)
            .sum();
        assert_eq!(width, total - thought, "only the reasoning leaves");
    }

    /// Forty tokens of thought behind the two prefilled, and the close.
    fn thought() -> Vec<u32> {
        let mut t = vec![7u32; 40];
        t.push(CLOSE);
        t
    }

    #[test]
    fn a_block_opened_in_the_prefill_leaves_whole() {
        let mut reply = thought();
        reply.extend([8, 8, 8, IM_END]);
        leaves(&reply, 43);
    }

    /// A turn that goes on for six calls, each with its record's end.
    #[test]
    fn it_leaves_whole_with_six_calls_behind_it() {
        let mut reply = thought();
        for _ in 0..6 {
            reply.extend([10, 11, 12, IM_END, 13, 14]);
        }
        reply.push(IM_END);
        leaves(&reply, 43);
    }

    /// A thought the budget ended is closed by the grammar, and what follows is a call.
    #[test]
    fn a_thought_closed_at_its_budget_leaves_whole() {
        leaves(&[7, 7, CLOSE, 10, 11, IM_END], 5);
    }

    /// Cut off with the block open, or on the close itself, which is never forwarded,
    /// a turn has no whole block to leave out, and says so by sealing no span.
    #[test]
    fn a_thought_cut_off_seals_no_span() {
        assert_eq!(span_of(&sealed(&[7, 7, 7]).0), None);
        assert_eq!(span_of(&sealed(&thought()).0), None);
    }
}
