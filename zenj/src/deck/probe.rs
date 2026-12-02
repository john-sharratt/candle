//! What changes in rekordbox's objects as a control is pressed (`zenj
//! offsets probe`, §6.4): an object and those it points to, by class, are
//! read before and after each press, and every field whose value moved is
//! said with its values in turn — one that steps by one with each press of
//! the browser's down is a cursor. Fields are named by their path from the
//! object (`@+238+40`), so an object that moves between reads is still the
//! same field.

use std::collections::BTreeMap;

use super::map::SPAN;
use super::memory::Memory;
use super::rtti::class_of;

/// The objects read at one moment, by path from the first: each one's bytes
/// up to [`SPAN`], or less where its memory ends.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Taken {
    pub objects: BTreeMap<String, Vec<u8>>,
}

/// The object at `root` and, `depth` deep, the objects its fields point to.
pub fn take(mem: &dyn Memory, root: usize, depth: usize) -> Taken {
    let mut t = Taken::default();
    let mut seen = Vec::new();
    walk(mem, root, "@".into(), depth, &mut seen, &mut t);
    t
}

fn walk(
    mem: &dyn Memory,
    obj: usize,
    path: String,
    depth: usize,
    seen: &mut Vec<usize>,
    t: &mut Taken,
) {
    if seen.contains(&obj) {
        return;
    }
    seen.push(obj);
    let mut bytes = Vec::new();
    for off in (0..SPAN).step_by(8) {
        match mem.read_u64(obj + off) {
            Ok(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            Err(_) => break,
        }
    }
    let children: Vec<(usize, usize)> = match depth {
        0 => Vec::new(),
        _ => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(i, b)| {
                let v = u64::from_le_bytes(*b) as usize;
                class_of(mem, v).map(|_| (i * 8, v))
            })
            .collect(),
    };
    t.objects.insert(path.clone(), bytes);
    for (off, child) in children {
        walk(mem, child, format!("{path}+{off:X}"), depth - 1, seen, t);
    }
}

/// Every four bytes that differ across `series`, as signed numbers in turn,
/// in path and offset order; one that moves by the same one at every step is
/// marked.
pub fn changes(series: &[Taken]) -> Vec<String> {
    let Some(first) = series.first() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (path, bytes) in &first.objects {
        for off in (0..bytes.len()).step_by(4) {
            let values: Option<Vec<i32>> = series
                .iter()
                .map(|t| {
                    let b = t.objects.get(path)?.get(off..off + 4)?;
                    Some(i32::from_le_bytes(b.try_into().ok()?))
                })
                .collect();
            let Some(values) = values else { continue };
            if values.windows(2).all(|w| w[0] == w[1]) {
                continue;
            }
            let steps: Vec<i64> = values
                .windows(2)
                .map(|w| w[1] as i64 - w[0] as i64)
                .collect();
            let by_one = steps.iter().all(|s| *s == steps[0]) && steps[0].abs() == 1;
            out.push(format!(
                "{path}+{off:X}: {}{}",
                values
                    .iter()
                    .map(i32::to_string)
                    .collect::<Vec<_>>()
                    .join(" → "),
                if by_one { " (steps by one)" } else { "" }
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;

    const BASE: usize = 0x1_4000_0000;
    const ROOT: usize = 0x2000_0000;
    const CHILD: usize = 0x2100_0000;

    /// The root, a `browse::BrowseListManager` pointing at +0x18 to a
    /// `browse::BrowseTreeManager`; the root's +0x10 and the child's +0x40
    /// set to `cursor` and `tree`.
    fn image(cursor: i32, tree: i32, other: i32) -> Image {
        let mut m = Image::at(BASE);
        object(
            &mut m,
            ".?AVBrowseListManager@browse@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            ROOT,
        );
        object(
            &mut m,
            ".?AVBrowseTreeManager@browse@@",
            0x700_1000,
            0x1_4600_1000,
            0x1_4500_1010,
            CHILD,
        );
        let mut root = vec![0u8; 0x40];
        root[..8].copy_from_slice(&0x1_4500_0010u64.to_le_bytes());
        root[0x10..0x14].copy_from_slice(&cursor.to_le_bytes());
        root[0x18..0x20].copy_from_slice(&(CHILD as u64).to_le_bytes());
        root[0x20..0x24].copy_from_slice(&other.to_le_bytes());
        m.write(ROOT, &root);
        let mut child = vec![0u8; 0x48];
        child[..8].copy_from_slice(&0x1_4500_1010u64.to_le_bytes());
        child[0x40..0x44].copy_from_slice(&tree.to_le_bytes());
        m.write(CHILD, &child);
        m
    }

    /// **A field that steps with each press is marked, one that moves
    /// otherwise is said, one that stays is not**: the cursor 3 → 4 → 5, a
    /// field 7 → 9 → 7, the child's field held at 2.
    #[test]
    fn what_moves_with_each_press_is_said() {
        let series: Vec<Taken> = [(3, 7), (4, 9), (5, 7)]
            .into_iter()
            .map(|(c, o)| take(&image(c, 2, o), ROOT, 1))
            .collect();
        assert_eq!(series[0].objects.keys().collect::<Vec<_>>(), ["@", "@+18"]);
        assert_eq!(series[0].objects["@"].len(), 0x40);
        assert_eq!(
            changes(&series),
            ["@+10: 3 → 4 → 5 (steps by one)", "@+20: 7 → 9 → 7"]
        );
    }

    /// **A field of an object it points to is named by its path**: the
    /// child's +0x40 moving down by one.
    #[test]
    fn a_pointed_to_field_is_named_by_its_path() {
        let series: Vec<Taken> = [6, 5]
            .into_iter()
            .map(|t| take(&image(0, t, 0), ROOT, 1))
            .collect();
        assert_eq!(changes(&series), ["@+18+40: 6 → 5 (steps by one)"]);
        assert_eq!(take(&image(0, 0, 0), ROOT, 0).objects.len(), 1, "depth 0");
    }
}
