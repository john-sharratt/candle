//! A section's stored rows with the flat dims of its leading rows taken from
//! a pass over the prompt: how the calibration's reference is laid over what
//! the slot stores.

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
