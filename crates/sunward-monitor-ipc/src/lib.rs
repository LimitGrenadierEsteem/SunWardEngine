//! Versioned local Windows shared-memory protocol. Atomic, best-effort samples.
#![cfg(windows)]
use std::{
    io,
    mem::size_of,
    ptr::{NonNull, null},
    sync::atomic::{AtomicU64, Ordering},
};
use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, FILETIME, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::*;
use windows_sys::Win32::System::SystemInformation::GetTickCount64;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

pub const MAGIC: u64 = 0x5355_4e57_4152_4431;
pub const VERSION: u64 = 1;
pub const UNKNOWN: u64 = u64::MAX;
pub const WORDS: usize = 32;
pub const MAGIC_I: usize = 0;
pub const VERSION_I: usize = 1;
pub const SIZE: usize = 2;
pub const PID: usize = 3;
pub const CREATED: usize = 4;
pub const STARTED: usize = 5;
pub const RUNTIME: usize = 6;
pub const RENDER: usize = 7;
pub const PRESENT: usize = 8;
pub const FRAMES: usize = 9;
pub const SUBMISSION: usize = 10;
pub const SUBMISSIONS: usize = 11;
pub const FENCE: usize = 12;
pub const RETIRED: usize = 13;
pub const HWND: usize = 14;
pub const VISIBLE: usize = 15;
pub const DRAWS: usize = 16;
pub const DISPATCH: usize = 17;
pub const PIPELINES: usize = 18;
pub const RECORD_NS: usize = 19;
pub const SUBMIT_US: usize = 20;
pub const GPU_SAMPLE: usize = 21;
pub const GPU_PERCENT: usize = 22;
pub const VRAM: usize = 23;
pub const BUDGET: usize = 24;
pub const FENCE_VALUE: usize = 25;
pub const RETIRE_HEARTBEAT: usize = 26;
#[repr(C, align(64))]
struct Shared([AtomicU64; WORDS]);
const _: () = assert!(size_of::<Shared>() == 256);
pub fn tick() -> u64 {
    unsafe { GetTickCount64() }.saturating_add(1)
}
pub fn age(now: u64, stamp: u64) -> Option<u64> {
    (stamp != 0).then(|| now.saturating_sub(stamp))
}
pub fn creation(process: HANDLE) -> io::Result<u64> {
    let (mut c, mut e, mut k, mut u) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    if unsafe { GetProcessTimes(process, &mut c, &mut e, &mut k, &mut u) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((u64::from(c.dwHighDateTime) << 32) | u64::from(c.dwLowDateTime))
}
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
struct Mapping {
    handle: HANDLE,
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    ptr: NonNull<Shared>,
}
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.view);
            CloseHandle(self.handle);
        }
    }
}
impl Mapping {
    fn map(handle: HANDLE, access: u32) -> io::Result<Self> {
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = unsafe { MapViewOfFile(handle, access, 0, 0, size_of::<Shared>()) };
        let Some(ptr) = NonNull::new(view.Value.cast::<Shared>()) else {
            let err = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(err);
        };
        Ok(Self { handle, view, ptr })
    }
    fn word(&self, i: usize) -> &AtomicU64 {
        unsafe { &self.ptr.as_ref().0[i] }
    }
    fn get(&self, i: usize) -> u64 {
        self.word(i).load(Ordering::Acquire)
    }
    fn put(&self, i: usize, v: u64) {
        self.word(i).store(v, Ordering::Release);
    }
}
pub struct Publisher(Mapping);
impl Publisher {
    pub fn create() -> io::Result<(Self, String)> {
        let created = creation(unsafe { GetCurrentProcess() })?;
        let name = format!(
            "Local\\SunwardMonitor-v1-{}-{created:016x}",
            std::process::id()
        );
        let h = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                null(),
                PAGE_READWRITE,
                0,
                size_of::<Shared>() as u32,
                wide(&name).as_ptr(),
            )
        };
        if !h.is_null() && unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(h);
            }
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "monitor mapping exists",
            ));
        }
        let m = Mapping::map(h, FILE_MAP_WRITE)?;
        m.put(VERSION_I, VERSION);
        m.put(SIZE, size_of::<Shared>() as u64);
        m.put(PID, std::process::id() as u64);
        m.put(CREATED, created);
        m.put(STARTED, tick());
        m.put(RUNTIME, tick());
        m.put(VISIBLE, 1);
        for i in [GPU_PERCENT, VRAM, BUDGET] {
            m.put(i, UNKNOWN);
        }
        m.put(MAGIC_I, MAGIC);
        Ok((Self(m), name))
    }
    pub fn get(&self, i: usize) -> u64 {
        self.0.get(i)
    }
    pub fn put(&self, i: usize, v: u64) {
        assert!(i >= RUNTIME);
        self.0.put(i, v);
    }
    pub fn increment(&self, i: usize) {
        assert!(i >= RUNTIME);
        self.0.word(i).fetch_add(1, Ordering::Relaxed);
    }
    pub fn max(&self, i: usize, v: u64) {
        let _ = self.advance(i, v);
    }
    pub fn advance(&self, i: usize, v: u64) -> bool {
        assert!(i >= RUNTIME);
        self.0.word(i).fetch_max(v, Ordering::AcqRel) < v
    }
}
pub struct Reader(Mapping);
impl Reader {
    pub fn open(name: &str, pid: u32, created: u64) -> io::Result<Self> {
        let h = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide(name).as_ptr()) };
        let m = Mapping::map(h, FILE_MAP_READ)?;
        if m.get(MAGIC_I) != MAGIC
            || m.get(VERSION_I) != VERSION
            || m.get(SIZE) != size_of::<Shared>() as u64
            || m.get(PID) != u64::from(pid)
            || m.get(CREATED) != created
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "monitor ABI or process identity mismatch",
            ));
        }
        Ok(Self(m))
    }
    pub fn snapshot(&self) -> [u64; WORDS] {
        std::array::from_fn(|i| self.0.get(i))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mapping_roundtrip_and_identity_validation() {
        let (writer, name) = Publisher::create().unwrap();
        let pid = std::process::id();
        let created = writer.get(CREATED);
        let reader = Reader::open(&name, pid, created).unwrap();
        writer.put(FRAMES, 42);
        assert_eq!(reader.snapshot()[FRAMES], 42);
        assert!(Reader::open(&name, pid, created ^ 1).is_err());
        assert!(Reader::open(&name, pid.wrapping_add(1), created).is_err());
        writer.0.put(VERSION_I, VERSION + 1);
        assert!(Reader::open(&name, pid, created).is_err());
    }
    #[test]
    fn heartbeat_age() {
        assert_eq!(age(6000, 1000), Some(5000));
        assert_eq!(age(6000, 0), None);
    }
}
