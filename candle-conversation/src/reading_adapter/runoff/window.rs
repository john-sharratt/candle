//! A limited prefill of the first KV layer: each corrected section's first
//! rows recomputed from an empty recurrent state over a window of the prompt
//! — `lookback` tokens before the section's start, then its first `rows` —
//! the rest of the section left as stored.

use std::fmt;
use std::str::FromStr;

/// A window's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Tokens before the section's start the window opens with.
    pub lookback: usize,
    /// The section's leading rows the window recomputes.
    pub rows: usize,
}

impl FromStr for Window {
    type Err = String;

    /// `lookback:rows`, e.g. `256:1024`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (a, b) = s
            .split_once(':')
            .ok_or_else(|| format!("a window is lookback:rows, not {s:?}"))?;
        let n = |x: &str| {
            x.trim()
                .parse::<usize>()
                .map_err(|e| format!("{x:?} in window {s:?}: {e}"))
        };
        Ok(Self {
            lookback: n(a)?,
            rows: n(b)?,
        })
    }
}

impl fmt::Display for Window {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.lookback, self.rows)
    }
}

/// The tokens a window over a section of `len` rows starting at `start` in
/// `prompt` runs, and how many of them lead the section: the window is cut
/// at the prompt's start and at the section's end.
pub fn window_tokens(prompt: &[u32], start: usize, len: usize, w: Window) -> (Vec<u32>, usize) {
    let from = start.saturating_sub(w.lookback);
    let end = start + w.rows.min(len);
    (prompt[from..end].to_vec(), start - from)
}

/// One head's section rows `stored` (`[row·d]`) with the flat dims of its
/// first rows taken from `window` (`[row·d]`, `lead` rows before the
/// section's first): as many as the window holds past its lead.
pub fn splice(
    stored: &[f32],
    window: &[f32],
    lead: usize,
    flat: &[bool],
    d: usize,
) -> anyhow::Result<Vec<f32>> {
    let total = window.len() / d.max(1);
    anyhow::ensure!(
        total >= lead && window.len() == total * d,
        "a window of {} floats leads with {lead} rows of {d}",
        window.len()
    );
    let take = total - lead;
    anyhow::ensure!(
        take * d <= stored.len(),
        "a window recomputes {take} rows of a section of {}",
        stored.len() / d.max(1)
    );
    let mut out = stored.to_vec();
    for r in 0..take {
        let src = &window[(lead + r) * d..(lead + r + 1) * d];
        for (i, x) in out[r * d..(r + 1) * d].iter_mut().enumerate() {
            if flat[i] {
                *x = src[i];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A window reads `lookback:rows`** and prints the same way.
    #[test]
    fn a_window_reads_lookback_rows() {
        let w: Window = "256:1024".parse().unwrap();
        assert_eq!(
            w,
            Window {
                lookback: 256,
                rows: 1024
            }
        );
        assert_eq!(w.to_string(), "256:1024");
        assert!("256".parse::<Window>().is_err());
        assert!("a:1".parse::<Window>().is_err());
    }

    /// **A window is cut at the prompt's start and the section's end**: a
    /// section of 3 at token 4 of 10, lookback 2 rows 5 → tokens 2..7, lead 2;
    /// lookback 9 → from token 0, lead 4.
    #[test]
    fn a_window_is_cut_at_the_prompt_and_the_section() {
        let prompt: Vec<u32> = (0..10).collect();
        let w = |lookback, rows| Window { lookback, rows };
        assert_eq!(
            window_tokens(&prompt, 4, 3, w(2, 5)),
            (vec![2, 3, 4, 5, 6], 2)
        );
        assert_eq!(
            window_tokens(&prompt, 4, 3, w(9, 1)),
            (vec![0, 1, 2, 3, 4], 4)
        );
    }

    /// **A splice takes the window's flat dims for the rows past its lead**:
    /// dim 1 flat; a section of 3 rows, a window of lead 1 and 2 more rows.
    #[test]
    fn a_splice_takes_the_windows_flat_dims() {
        let stored = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let window = [9.0, 9.0, 7.0, 70.0, 8.0, 80.0];
        let out = splice(&stored, &window, 1, &[false, true], 2).unwrap();
        assert_eq!(out, vec![1.0, 70.0, 3.0, 80.0, 5.0, 6.0]);
        // A window that recomputes more rows than the section holds is refused.
        assert!(splice(&stored[..2], &window, 1, &[false, true], 2).is_err());
    }
}
