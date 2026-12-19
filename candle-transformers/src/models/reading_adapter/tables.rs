//! Each sequence's class table on the device (`docs/kv_reading_adapter.md`
//! §3.3): a byte per chunk of its slot, as the projection that placed its
//! sections declared it (`prefill_utils::slice_byte`), 0 for a chunk that is
//! not corrected — on the reservation's held ground, for as long as the slot
//! keeps it.
//!
//! A declaration replaces the table whole. A table that corrects nothing is
//! kept as none, so its slot runs the base kernels. A wave holds every table
//! it points at ([`ClassTables::snapshot`]) until its launches are enqueued,
//! so a reprojection that replaces one while a wave is in flight frees it
//! only behind that wave's work on the stream.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use candle::{Device, Result, Tensor};

use crate::models::held_tensor::held_bytes;
use crate::models::slot_state::tensor_u8_device_ptr;

/// One table: its device bytes and how many there are.
#[derive(Clone)]
pub struct ClassTable {
    bytes: Arc<Tensor>,
    len: usize,
}

impl ClassTable {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The table's device address.
    pub fn address(&self) -> Result<u64> {
        tensor_u8_device_ptr(&self.bytes)
    }
}

/// The class tables of a model's sequences.
#[derive(Default)]
pub struct ClassTables {
    tables: Mutex<HashMap<usize, ClassTable>>,
}

impl ClassTables {
    /// `seq`'s table is `bytes`, replacing any declared before; none when no
    /// byte corrects anything.
    pub fn declare(&self, seq: usize, bytes: &[u8], device: &Device) -> Result<()> {
        let table = match bytes.iter().rposition(|&b| b != 0) {
            None => None,
            Some(last) => {
                let kept = &bytes[..=last];
                Some(ClassTable {
                    bytes: Arc::new(held_bytes(kept, device)?),
                    len: kept.len(),
                })
            }
        };
        let mut tables = self.lock()?;
        match table {
            Some(t) => tables.insert(seq, t),
            None => tables.remove(&seq),
        };
        Ok(())
    }

    /// `seq` is gone: its table with it.
    pub fn release(&self, seq: usize) -> Result<()> {
        self.lock()?.remove(&seq);
        Ok(())
    }

    /// `child` is a view of `parent`, borrowing its chunks in place: it reads
    /// them through `parent`'s table, its own chunks after them uncorrected.
    /// Replaces any table `child` held.
    pub fn fork(&self, parent: usize, child: usize) -> Result<()> {
        let mut tables = self.lock()?;
        match tables.get(&parent).cloned() {
            Some(t) => tables.insert(child, t),
            None => tables.remove(&child),
        };
        Ok(())
    }

    /// The tables of `seqs`, in their order: `None` for a sequence with none.
    pub fn snapshot(&self, seqs: &[usize]) -> Result<Vec<Option<ClassTable>>> {
        let tables = self.lock()?;
        Ok(seqs.iter().map(|s| tables.get(s).cloned()).collect())
    }

    fn lock(&self) -> Result<MutexGuard<'_, HashMap<usize, ClassTable>>> {
        self.tables
            .lock()
            .map_err(|_| candle::Error::Msg("class tables lock poisoned".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A table is cut after its last corrected chunk**, and one that
    /// corrects nothing is none: its slot reads the base kernels.
    #[test]
    fn a_table_ends_at_its_last_corrected_chunk() -> Result<()> {
        let t = ClassTables::default();
        t.declare(3, &[0, 0x82, 0x02, 0x02, 0, 0], &Device::Cpu)?;
        t.declare(4, &[0, 0, 0], &Device::Cpu)?;
        let got = t.snapshot(&[3, 4, 5])?;
        assert_eq!(got[0].as_ref().map(ClassTable::len), Some(4));
        assert!(got[1].is_none() && got[2].is_none());
        let bytes = got[0].as_ref().expect("declared").bytes.to_vec1::<u8>()?;
        assert_eq!(bytes, vec![0, 0x82, 0x02, 0x02]);
        Ok(())
    }

    /// **A view reads its parent's table**, and a parent with none leaves the
    /// view with none.
    #[test]
    fn a_view_reads_its_parents_table() -> Result<()> {
        let t = ClassTables::default();
        t.declare(1, &[0x83, 0x03], &Device::Cpu)?;
        t.declare(2, &[0x85], &Device::Cpu)?;
        t.fork(1, 7)?;
        t.fork(9, 2)?;
        let got = t.snapshot(&[7, 2])?;
        assert_eq!(
            got[0].as_ref().expect("forked").bytes.to_vec1::<u8>()?,
            vec![0x83, 0x03]
        );
        assert!(got[1].is_none());
        Ok(())
    }

    /// **A declaration replaces the table, and a release drops it.**
    #[test]
    fn a_declaration_replaces_and_a_release_drops() -> Result<()> {
        let t = ClassTables::default();
        t.declare(1, &[0x83, 0x03], &Device::Cpu)?;
        t.declare(1, &[0x85], &Device::Cpu)?;
        let got = t.snapshot(&[1])?;
        assert_eq!(
            got[0].as_ref().expect("declared").bytes.to_vec1::<u8>()?,
            vec![0x85]
        );
        t.release(1)?;
        assert!(t.snapshot(&[1])?[0].is_none());
        Ok(())
    }
}
