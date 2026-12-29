// FFI binding for following whole arenas that moved, in every resident KvHead record.
// See `simple/kv_record_rebase.cu`.

use std::ffi::c_void;

/// Words per moved arena: its base before the move, and its base after less that.
/// Mirrors `KvRebase` in the `.cu`, whose `static_assert`s hold the same layout.
pub const REBASE_WORDS: usize = 2;

extern "C" {
    /// Add each moved arena's difference to every band address that lay inside it, in
    /// every slot of `n_arenas` record arenas of one geometry.
    ///
    /// # Safety
    ///
    /// `arenas` names `n_arenas` device-resident record arenas of `slots` slots, `stride`
    /// bytes apart, each holding a `KvHead[n_kv_head]` record at its start. `moved` names
    /// `n_moved` entries of [`REBASE_WORDS`] words, ascending by the first and at least
    /// `extent` bytes apart. Nothing else reads or writes the records while it runs.
    pub fn run_kv_record_rebase(
        arenas: *const u64,
        moved: *const c_void,
        n_arenas: i32,
        n_moved: i32,
        slots: i32,
        stride: i32,
        extent: u64,
        n_kv_head: i32,
        head_dim: i32,
        n_palette: i32,
        stream: *mut c_void,
    );
}
