//! Reading another process's memory: rekordbox, found by its executable's
//! name, its module's base, and values read through pointer chains from
//! there (`offsets::Chain`).

use super::offsets::Chain;

/// What reading can fail at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemError {
    /// No process by that name is running.
    NotRunning,
    /// The process is running and its memory could not be read at `at`.
    Read { at: usize },
    /// The operating system refused to open the process.
    Open(String),
}

/// What is said of a running `exe`, process `pid`, whose own module Windows
/// does not show: a program run as administrator hides them from one that is
/// not, and rekordbox's updater starts the new release so.
fn hidden(exe: &str, pid: u32) -> String {
    format!(
        "{exe} (process {pid}) hides its modules, as one run as administrator does: \
         close it and open it the ordinary way"
    )
}

/// What is said of a rekordbox that does not run.
pub const NOT_RUNNING: &str = "rekordbox is not running";

impl std::fmt::Display for MemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemError::NotRunning => f.write_str(NOT_RUNNING),
            MemError::Read { at } => write!(f, "rekordbox's memory at {at:#x} could not be read"),
            MemError::Open(why) => write!(f, "rekordbox could not be opened: {why}"),
        }
    }
}

/// The addresses a program of Windows' has things at: none in its first
/// 64 KiB, none past its half of the address space.
const ADDRESSES: std::ops::Range<u64> = 0x1_0000..1 << 47;

/// The address `word` is, when it can be one: what is read as a pointer from
/// an object that is gone may be any number, and a field's offset added to
/// it past the last one there is.
pub fn address(word: u64) -> Option<usize> {
    ADDRESSES.contains(&word).then_some(word as usize)
}

/// Reads bytes of a process at an address.
pub trait Memory {
    /// The address the module's chains start from.
    fn base(&self) -> usize;
    fn read_into(&self, at: usize, out: &mut [u8]) -> Result<(), MemError>;
    /// The process's committed, writable private regions — its heaps, where
    /// live objects are — each a start and a length, in address order.
    fn regions(&self) -> Vec<(usize, usize)>;

    fn read_u64(&self, at: usize) -> Result<u64, MemError> {
        let mut b = [0u8; 8];
        self.read_into(at, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// The address `chain` resolves to: from the base, each hop added and
    /// dereferenced, the last added.
    fn resolve(&self, chain: &Chain) -> Result<usize, MemError> {
        let mut at = self.base();
        for hop in &chain.hops {
            at = self.read_u64(at.wrapping_add(*hop))? as usize;
        }
        Ok(at.wrapping_add(chain.last))
    }

    fn f32_at(&self, chain: &Chain) -> Result<f32, MemError> {
        let mut b = [0u8; 4];
        self.read_into(self.resolve(chain)?, &mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    fn i64_at(&self, chain: &Chain) -> Result<i64, MemError> {
        let mut b = [0u8; 8];
        self.read_into(self.resolve(chain)?, &mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    fn u8_at(&self, chain: &Chain) -> Result<u8, MemError> {
        let mut b = [0u8; 1];
        self.read_into(self.resolve(chain)?, &mut b)?;
        Ok(b[0])
    }

    /// A NUL-terminated UTF-8 string of at most `max` bytes.
    fn text_at(&self, chain: &Chain, max: usize) -> Result<String, MemError> {
        let mut b = vec![0u8; max];
        self.read_into(self.resolve(chain)?, &mut b)?;
        let end = b.iter().position(|&x| x == 0).unwrap_or(max);
        Ok(String::from_utf8_lossy(&b[..end]).into_owned())
    }
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::mem::size_of;

    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, STILL_ACTIVE};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Module32FirstW, Module32NextW, MODULEENTRY32W, TH32CS_SNAPMODULE,
        TH32CS_SNAPMODULE32,
    };
    use windows_sys::Win32::System::Memory::{
        VirtualQueryEx, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_PRIVATE, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ,
    };

    use super::{hidden, MemError, Memory};
    use crate::rekordbox::process::id_of;

    fn wide_name(raw: &[u16]) -> String {
        let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        String::from_utf16_lossy(&raw[..end])
    }

    /// The base address of module `exe` in process `pid`.
    fn module_base(pid: u32, exe: &str) -> Option<usize> {
        // SAFETY: as `process_id`.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
            if snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut entry: MODULEENTRY32W = std::mem::zeroed();
            entry.dwSize = size_of::<MODULEENTRY32W>() as u32;
            let mut found = None;
            if Module32FirstW(snap, &mut entry) != 0 {
                loop {
                    if wide_name(&entry.szModule).eq_ignore_ascii_case(exe) {
                        found = Some(entry.modBaseAddr as usize);
                        break;
                    }
                    if Module32NextW(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    /// A process open for reading.
    pub struct Process {
        handle: HANDLE,
        base: usize,
        id: u32,
    }

    // SAFETY: the handle is a kernel object handle, usable from any thread.
    unsafe impl Send for Process {}

    impl Process {
        /// The running process whose executable is `exe`.
        pub fn open(exe: &str) -> Result<Process, MemError> {
            let pid = id_of(exe).ok_or(MemError::NotRunning)?;
            let base = module_base(pid, exe).ok_or_else(|| MemError::Open(hidden(exe, pid)))?;
            // SAFETY: the returned handle is checked and closed on drop.
            let handle =
                unsafe { OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, 0, pid) };
            if handle.is_null() {
                return Err(MemError::Open(std::io::Error::last_os_error().to_string()));
            }
            Ok(Process {
                handle,
                base,
                id: pid,
            })
        }

        /// The process's id: another run of rekordbox has another.
        pub fn id(&self) -> u32 {
            self.id
        }

        /// Whether the process still runs: a crashed or closed one has an
        /// exit code.
        pub fn running(&self) -> bool {
            let mut code = 0u32;
            // SAFETY: the handle is open with query access; `code` is a
            // valid out-parameter.
            let ok = unsafe { GetExitCodeProcess(self.handle, &mut code) };
            ok != 0 && code == STILL_ACTIVE as u32
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            // SAFETY: the handle was opened by `open` and is closed once.
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }

    impl Memory for Process {
        fn base(&self) -> usize {
            self.base
        }

        fn read_into(&self, at: usize, out: &mut [u8]) -> Result<(), MemError> {
            let mut read = 0usize;
            // SAFETY: `out` is a valid buffer of `out.len()` bytes; the
            // kernel checks the remote range.
            let ok = unsafe {
                ReadProcessMemory(
                    self.handle,
                    at as *const c_void,
                    out.as_mut_ptr() as *mut c_void,
                    out.len(),
                    &mut read,
                )
            };
            if ok == 0 || read != out.len() {
                return Err(MemError::Read { at });
            }
            Ok(())
        }

        fn regions(&self) -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut at = 0usize;
            loop {
                // SAFETY: Windows fills `info`, sized for it; a query past the
                // address space's end answers 0 and ends the walk.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let n = unsafe {
                    VirtualQueryEx(
                        self.handle,
                        at as *const c_void,
                        &mut info,
                        size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if n == 0 || info.RegionSize == 0 {
                    return out;
                }
                if info.State == MEM_COMMIT
                    && info.Type == MEM_PRIVATE
                    && info.Protect == PAGE_READWRITE
                {
                    out.push((info.BaseAddress as usize, info.RegionSize));
                }
                match (info.BaseAddress as usize).checked_add(info.RegionSize) {
                    Some(next) if next > at => at = next,
                    _ => return out,
                }
            }
        }
    }
}

#[cfg(windows)]
pub use windows::Process;

/// rekordbox runs on Windows here: elsewhere there is no process to open.
#[cfg(not(windows))]
pub struct Process;

#[cfg(not(windows))]
impl Process {
    pub fn id(&self) -> u32 {
        0
    }

    pub fn open(_exe: &str) -> Result<Process, MemError> {
        Err(MemError::NotRunning)
    }

    pub fn running(&self) -> bool {
        false
    }
}

#[cfg(not(windows))]
impl Memory for Process {
    fn base(&self) -> usize {
        0
    }

    fn read_into(&self, at: usize, _out: &mut [u8]) -> Result<(), MemError> {
        Err(MemError::Read { at })
    }

    fn regions(&self) -> Vec<(usize, usize)> {
        Vec::new()
    }
}

#[cfg(test)]
pub mod fake {
    use std::collections::BTreeMap;

    use super::{hidden, MemError, Memory};

    /// A process image of a few written regions: what a test resolves
    /// chains through.
    #[derive(Default)]
    pub struct Image {
        pub base: usize,
        regions: BTreeMap<usize, Vec<u8>>,
    }

    impl Image {
        /// An empty image whose module is at `base`.
        pub fn at(base: usize) -> Image {
            Image {
                base,
                regions: BTreeMap::new(),
            }
        }

        pub fn write(&mut self, at: usize, bytes: &[u8]) {
            self.regions.insert(at, bytes.to_vec());
        }

        pub fn pointer(&mut self, at: usize, to: usize) {
            self.write(at, &(to as u64).to_le_bytes());
        }
    }

    impl Memory for Image {
        fn base(&self) -> usize {
            self.base
        }

        fn read_into(&self, at: usize, out: &mut [u8]) -> Result<(), MemError> {
            let (start, bytes) = self
                .regions
                .range(..=at)
                .next_back()
                .ok_or(MemError::Read { at })?;
            let from = at - start;
            let src = bytes
                .get(from..from + out.len())
                .ok_or(MemError::Read { at })?;
            out.copy_from_slice(src);
            Ok(())
        }

        /// Every region written, as the heap a test scans.
        fn regions(&self) -> Vec<(usize, usize)> {
            self.regions.iter().map(|(at, b)| (*at, b.len())).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fake::Image;
    use super::*;

    #[test]
    fn a_rekordbox_run_as_administrator_is_named_so() {
        assert_eq!(
            MemError::Open(hidden("rekordbox.exe", 41048)).to_string(),
            "rekordbox could not be opened: rekordbox.exe (process 41048) hides its modules, as \
             one run as administrator does: close it and open it the ordinary way"
        );
    }

    /// **Only what can be an address is one.**
    #[test]
    fn a_word_past_the_programs_half_is_no_address() {
        assert_eq!(address(0x7ff7_5256_8d38), Some(0x7ff7_5256_8d38));
        assert_eq!(address(0x1_0000), Some(0x1_0000));
        for no in [0, 0xffff, 1 << 47, 1 << 63, u64::MAX, u64::MAX - 0x27] {
            assert_eq!(address(no), None, "{no:#x}");
        }
    }

    /// **A chain resolves as rkbx_link's do**: each hop added and
    /// dereferenced, the last only added — and reads the value there.
    #[test]
    fn a_chain_resolves_through_its_hops() {
        let mut m = Image::at(0x1000);
        m.pointer(0x1000 + 0x40, 0x9000);
        m.pointer(0x9000 + 0x8, 0x5000);
        m.write(0x5000 + 0x1A0, &128.5f32.to_le_bytes());
        m.write(0x6000, b"/PIONEER/USBANLZ/abc/ANLZ0000.DAT\0junk");
        let chain = Chain {
            hops: vec![0x40, 0x8],
            last: 0x1A0,
        };
        assert_eq!(m.resolve(&chain), Ok(0x51A0));
        assert_eq!(m.f32_at(&chain), Ok(128.5));
        let text = Chain {
            hops: vec![],
            last: 0x5000,
        };
        assert_eq!(
            m.text_at(&text, 64),
            Err(MemError::Read { at: 0x6000 }),
            "fewer than 64 bytes written there"
        );
        assert_eq!(
            m.text_at(&text, 38),
            Ok("/PIONEER/USBANLZ/abc/ANLZ0000.DAT".into())
        );
        let broken = Chain {
            hops: vec![0x80],
            last: 0,
        };
        assert_eq!(m.resolve(&broken), Err(MemError::Read { at: 0x1080 }));
    }
}
