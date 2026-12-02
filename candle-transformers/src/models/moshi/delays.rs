//! The streams' delays: which token each stream feeds the model at each frame.
//!
//! A stream with delay `d` runs `d` frames behind the frame it belongs to, so
//! the model's acoustic codebooks see the frame's semantic codebook and text
//! first. Over a block of `T` frames (`codes[stream][frame]`), the model is fed
//! the block delayed by each stream's delay, behind one column of start tokens:
//!
//! - input at frame `t` is `start` for `t = 0`, and the delayed block at `t − 1`
//!   after it;
//! - the delayed block at `t` is `codes[k][t − d_k]`, or `start` while
//!   `t < d_k`;
//! - the token the model predicts at frame `t` for stream `k` is the delayed
//!   block at `t`, which is `codes[k][t − d_k]`. So the code `codes[k][t]` is
//!   predicted at frame `t + d_k`, and the last `d_k` codes of a block are not
//!   predicted within it.
//!
//! This is the arrangement the reference trains and scores with
//! (`LMModel.forward_train`); a stepped run feeds the same tokens one frame at a
//! time.

/// The delayed block: `codes[k][t − delays[k]]`, `starts[k]` before it.
pub fn delayed(codes: &[Vec<u32>], delays: &[usize], starts: &[u32]) -> Vec<Vec<u32>> {
    codes
        .iter()
        .zip(delays)
        .zip(starts)
        .map(|((row, &d), &start)| {
            (0..row.len())
                .map(|t| if t < d { start } else { row[t - d] })
                .collect()
        })
        .collect()
}

/// What the model reads at each frame of the block: the start column, then the
/// delayed block shifted one frame, its last column dropped.
pub fn model_inputs(codes: &[Vec<u32>], delays: &[usize], starts: &[u32]) -> Vec<Vec<u32>> {
    delayed(codes, delays, starts)
        .into_iter()
        .zip(starts)
        .map(|(row, &start)| {
            let mut input = Vec::with_capacity(row.len());
            input.push(start);
            input.extend_from_slice(&row[..row.len().saturating_sub(1)]);
            input
        })
        .collect()
}

/// The frame at which the code `codes[stream][frame]` is predicted, or `None`
/// when its delay puts it past the block.
pub fn predicted_at(frame: usize, delay: usize, frames: usize) -> Option<usize> {
    let at = frame + delay;
    (at < frames).then_some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three streams of four frames: text undelayed, one codebook delayed by
    /// one, one by two. Asserted token by token.
    #[test]
    fn the_block_is_delayed_behind_its_start_tokens() {
        let codes = vec![
            vec![10, 11, 12, 13],
            vec![20, 21, 22, 23],
            vec![30, 31, 32, 33],
        ];
        let delays = [0, 1, 2];
        let starts = [100, 200, 300];
        assert_eq!(
            delayed(&codes, &delays, &starts),
            vec![
                vec![10, 11, 12, 13],
                vec![200, 20, 21, 22],
                vec![300, 300, 30, 31]
            ]
        );
        assert_eq!(
            model_inputs(&codes, &delays, &starts),
            vec![
                vec![100, 10, 11, 12],
                vec![200, 200, 20, 21],
                vec![300, 300, 300, 30]
            ]
        );
    }

    /// A code is predicted its delay's frames late, and not at all past the
    /// block.
    #[test]
    fn a_code_is_predicted_its_delay_late() {
        assert_eq!(predicted_at(0, 0, 4), Some(0));
        assert_eq!(predicted_at(2, 1, 4), Some(3));
        assert_eq!(predicted_at(3, 1, 4), None);
        assert_eq!(predicted_at(1, 2, 4), Some(3));
    }
}
