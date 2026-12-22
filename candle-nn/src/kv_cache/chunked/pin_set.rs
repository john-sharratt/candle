//! The pins a sequence's slot-state serialisation holds, as a vector a launch
//! can share and the next sync can change without copying all of it.
//!
//! A launch holds the pins of the serialisation it reads until it retires, so
//! the vector is nearly always shared when the next sync changes it. Held as
//! one `Arc<Vec<_>>`, every change — a pushed writer chunk, one entry re-taken
//! — copied the whole vector, two reference counts a pin: at 6,500 chunks on
//! BlackWorld (2026-12-22) 270 µs an extend, three extends a step. Here the
//! pins sit in segments of [`SEGMENT`], each shared on its own: a change copies
//! the segment index and the segments it touches, and a clone is one count.

use std::sync::Arc;

/// Pins a segment holds.
pub const SEGMENT: usize = 256;

/// A shared, segmented vector of pins. Cloning it shares every segment.
#[derive(Debug)]
pub struct PinSet<T> {
    segments: Arc<Vec<Arc<Vec<T>>>>,
    len: usize,
}

impl<T> Clone for PinSet<T> {
    fn clone(&self) -> Self {
        Self {
            segments: Arc::clone(&self.segments),
            len: self.len,
        }
    }
}

impl<T> Default for PinSet<T> {
    fn default() -> Self {
        Self {
            segments: Arc::new(Vec::new()),
            len: 0,
        }
    }
}

impl<T: Clone> FromIterator<T> for PinSet<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut set = Self::default();
        set.extend(iter);
        set
    }
}

impl<T: Clone> PinSet<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: usize) -> Option<&T> {
        (i < self.len).then(|| &self.segments[i / SEGMENT][i % SEGMENT])
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.segments.iter().flat_map(|s| s.iter())
    }

    /// Whether `a` and `b` share their segment index — one set, handed out
    /// twice.
    #[cfg(test)]
    pub(crate) fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.segments, &b.segments)
    }

    /// The sets sharing this one's segment index, itself included.
    #[cfg(test)]
    pub(crate) fn holders(&self) -> usize {
        Arc::strong_count(&self.segments)
    }

    /// Replace pin `i`, copying only its segment when another holder shares it.
    pub fn set(&mut self, i: usize, pin: T) {
        assert!(i < self.len, "pin {i} of {}", self.len);
        let segments = Arc::make_mut(&mut self.segments);
        Arc::make_mut(&mut segments[i / SEGMENT])[i % SEGMENT] = pin;
    }

    /// Keep the first `n` pins.
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len {
            return;
        }
        let segments = Arc::make_mut(&mut self.segments);
        segments.truncate(n.div_ceil(SEGMENT));
        if !n.is_multiple_of(SEGMENT) {
            if let Some(last) = segments.last_mut() {
                // A shared segment copies only the pins it keeps.
                match Arc::get_mut(last) {
                    Some(own) => own.truncate(n % SEGMENT),
                    None => *last = Arc::new(last[..n % SEGMENT].to_vec()),
                }
            }
        }
        self.len = n;
    }

    /// Append `pins`, filling the last segment before starting another.
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, pins: I) {
        let mut pins = pins.into_iter().peekable();
        if pins.peek().is_none() {
            return;
        }
        let segments = Arc::make_mut(&mut self.segments);
        while pins.peek().is_some() {
            let open = segments.last().is_some_and(|s| s.len() < SEGMENT);
            if !open {
                segments.push(Arc::new(Vec::with_capacity(SEGMENT)));
            }
            let last = Arc::make_mut(segments.last_mut().expect("a segment was pushed"));
            let room = SEGMENT - last.len();
            let before = last.len();
            last.extend(pins.by_ref().take(room));
            self.len += last.len() - before;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values<T: Clone>(set: &PinSet<T>) -> Vec<T> {
        set.iter().cloned().collect()
    }

    /// **A set reads back what was put in, across segment boundaries**: 600
    /// pins land in segments of 256, 256 and 88; truncated to 300 the third
    /// goes and the second keeps 44; extended by 250 the second fills to 256
    /// and a third takes 38.
    #[test]
    fn a_set_holds_its_pins_across_segments() {
        let mut set: PinSet<u32> = (0..600).collect();
        assert_eq!(set.len(), 600);
        assert_eq!(
            set.segments.iter().map(|s| s.len()).collect::<Vec<_>>(),
            [256, 256, 88]
        );
        assert_eq!(values(&set), (0..600).collect::<Vec<_>>());
        assert_eq!(
            (set.get(255), set.get(256), set.get(600)),
            (Some(&255), Some(&256), None)
        );

        set.truncate(300);
        assert_eq!(
            set.segments.iter().map(|s| s.len()).collect::<Vec<_>>(),
            [256, 44]
        );
        set.extend(1000..1250);
        assert_eq!(
            set.segments.iter().map(|s| s.len()).collect::<Vec<_>>(),
            [256, 256, 38]
        );
        let want: Vec<u32> = (0..300).chain(1000..1250).collect();
        assert_eq!(values(&set), want);

        set.truncate(512);
        assert_eq!(
            set.segments.iter().map(|s| s.len()).collect::<Vec<_>>(),
            [256, 256]
        );
        set.truncate(0);
        assert!(set.is_empty() && set.segments.is_empty());
    }

    /// **A change leaves every other holder's pins as they were, and copies
    /// only the segment it touches**: a clone held across a `set` at 300 and
    /// an `extend` still reads the original 600, and of the changed set's
    /// segments the first and third are still the clone's own.
    #[test]
    fn a_change_copies_only_the_segments_it_touches() {
        let mut set: PinSet<u32> = (0..600).collect();
        let held = set.clone();
        assert!(PinSet::ptr_eq(&set, &held));

        set.set(300, 7);
        set.extend([9, 9]);
        assert!(!PinSet::ptr_eq(&set, &held));
        assert_eq!(values(&held), (0..600).collect::<Vec<_>>());
        assert_eq!(set.get(300), Some(&7));
        assert_eq!(set.len(), 602);
        assert!(Arc::ptr_eq(&set.segments[0], &held.segments[0]));
        assert!(!Arc::ptr_eq(&set.segments[1], &held.segments[1]));
        assert!(
            !Arc::ptr_eq(&set.segments[2], &held.segments[2]),
            "the extended tail"
        );
    }

    /// **A truncate through a shared segment keeps the holder's pins and
    /// copies only the ones it keeps**: cut to 300 while a clone holds 600,
    /// the cut set's second segment is a fresh 44 and the clone's is still 256.
    #[test]
    fn a_truncate_through_a_shared_segment_copies_what_it_keeps() {
        let mut set: PinSet<u32> = (0..600).collect();
        let held = set.clone();
        set.truncate(300);
        assert_eq!(set.segments[1].len(), 44);
        assert_eq!(set.segments[1].capacity(), 44);
        assert_eq!(held.segments[1].len(), 256);
        assert!(Arc::ptr_eq(&set.segments[0], &held.segments[0]));
        assert_eq!(values(&set), (0..300).collect::<Vec<_>>());
        assert_eq!(values(&held), (0..600).collect::<Vec<_>>());
    }
}
