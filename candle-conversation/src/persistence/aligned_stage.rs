//! The group-commit staging buffer, sector-aligned, so a flush writes it to
//! the unbuffered log file straight from where the records were staged.
//!
//! The log file is opened unbuffered, so every write's source must sit on a
//! sector boundary. Staged in a `Vec<u8>`, whose base the allocator aligns to
//! 8 or 16 bytes, every byte was copied once more into aligned scratch on its
//! way out — under the log's owner, which every other write on the substrate
//! waits for. Here the buffer is aligned itself, and grows by doubling,
//! keeping what it holds.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::ptr::{copy_nonoverlapping, null_mut, NonNull};

use candle::direct_io::DIRECT_IO_SECTOR;

/// A growable byte buffer whose base is [`DIRECT_IO_SECTOR`]-aligned.
pub struct AlignedStage {
    ptr: *mut u8,
    len: usize,
    capacity: usize,
}

// The buffer owns its allocation outright, as a `Vec<u8>` does.
unsafe impl Send for AlignedStage {}
unsafe impl Sync for AlignedStage {}

impl AlignedStage {
    /// An empty buffer: nothing is allocated until the first append.
    pub fn new() -> Self {
        Self {
            ptr: null_mut(),
            len: 0,
            capacity: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.capacity
    }

    /// What it holds, from its aligned base.
    pub fn as_slice(&self) -> &[u8] {
        match NonNull::new(self.ptr) {
            Some(p) => unsafe { std::slice::from_raw_parts(p.as_ptr(), self.len) },
            None => &[],
        }
    }

    /// Append `bytes`, growing to twice the room it needs when it has too
    /// little — what it holds kept, the base still aligned. An allocation that
    /// fails aborts, as a `Vec`'s does.
    pub fn extend_from_slice(&mut self, bytes: &[u8]) {
        let need = self.len + bytes.len();
        if need > self.capacity {
            self.grow(need.max(self.capacity * 2));
        }
        if !bytes.is_empty() {
            unsafe { copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(self.len), bytes.len()) };
        }
        self.len = need;
    }

    /// Hold nothing, keeping the allocation for the next batch.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    fn grow(&mut self, at_least: usize) {
        let capacity = at_least.next_multiple_of(DIRECT_IO_SECTOR);
        let layout = Layout::from_size_align(capacity, DIRECT_IO_SECTOR)
            .expect("a whole number of sectors, aligned to one");
        let grown = unsafe { alloc(layout) };
        if grown.is_null() {
            handle_alloc_error(layout);
        }
        if !self.ptr.is_null() {
            unsafe {
                copy_nonoverlapping(self.ptr, grown, self.len);
                dealloc(self.ptr, self.layout());
            }
        }
        self.ptr = grown;
        self.capacity = capacity;
    }

    fn layout(&self) -> Layout {
        Layout::from_size_align(self.capacity, DIRECT_IO_SECTOR)
            .expect("the layout it was allocated with")
    }
}

impl Default for AlignedStage {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AlignedStage {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **It holds what was appended, in order, across every growth, from an
    /// aligned base**: three appends of 4096, 5000 and 3 bytes read back as
    /// those bytes, and the capacity grows 4096 → 12288 → 24576.
    #[test]
    fn appends_survive_growth_on_an_aligned_base() {
        let mut s = AlignedStage::new();
        assert!(s.is_empty());
        assert_eq!(s.as_slice(), &[] as &[u8]);
        let a = vec![0xA1; 4096];
        let b: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let c = vec![7, 8, 9];
        s.extend_from_slice(&a);
        assert_eq!(s.capacity(), 4096);
        s.extend_from_slice(&b);
        assert_eq!(s.capacity(), 12288);
        s.extend_from_slice(&c);
        assert_eq!(s.capacity(), 12288);
        let mut want = a.clone();
        want.extend_from_slice(&b);
        want.extend_from_slice(&c);
        assert_eq!(s.as_slice(), want.as_slice());
        assert_eq!(s.as_slice().as_ptr() as usize % DIRECT_IO_SECTOR, 0);
        s.extend_from_slice(&[1; 12288]);
        assert_eq!(s.capacity(), 24576);
        assert_eq!(&s.as_slice()[..want.len()], want.as_slice());
        assert_eq!(s.len(), want.len() + 12288);
    }

    /// **A clear keeps the room**: the next batch is staged without growing.
    #[test]
    fn a_clear_keeps_the_allocation() {
        let mut s = AlignedStage::new();
        s.extend_from_slice(&[1; 8192]);
        let base = s.as_slice().as_ptr();
        s.clear();
        assert!(s.is_empty());
        s.extend_from_slice(&[2; 4096]);
        assert_eq!(s.as_slice().as_ptr(), base);
        assert_eq!(s.as_slice(), &[2; 4096][..]);
        assert_eq!(s.capacity(), 8192);
    }
}
