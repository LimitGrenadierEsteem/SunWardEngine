//! Successful hash allocation is immutable for the Shadow's lifetime.
//! Preserve the old initialization lock for readers of a missing backing.
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

// Actual compatibility reference storage, distinct from the reusable
// transient snapshot pool. Reserved address space is not committed RAM.
static REFERENCE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Live owners, reserved bytes, committed bytes, total owners created,
/// failed VirtualFree operations. Samples are approximate during concurrent
/// allocation/commit/release, and exact after the owners quiesce.
pub(crate) fn cpu_reference_stats() -> [u64; 5] {
    REFERENCE.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// Reference bytes still required by the compatibility merge protocol.
/// Reserve a stable address range, but commit only blocks actually accessed.
/// No D3D12 resource, permanent GPU mapping or full-size CPU commit.
pub(in crate::shadow) struct CpuSnapshot {
    base: std::ptr::NonNull<u8>,
    len: usize,
    committed: Box<[std::sync::atomic::AtomicU64]>,
}
impl CpuSnapshot {
    const BLOCK: usize = 64 << 10;
    pub(in crate::shadow) fn new(bytes: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_READWRITE};
        let reserved = bytes.checked_next_multiple_of(Self::BLOCK)?;
        if reserved == 0 { return None; }
        let count = (reserved / Self::BLOCK).div_ceil(64);
        let mut map = Vec::new();
        map.try_reserve_exact(count).ok()?;
        map.resize_with(count, Default::default);
        let base = std::ptr::NonNull::new(unsafe {
            VirtualAlloc(std::ptr::null(), reserved, MEM_RESERVE, PAGE_READWRITE)
        }.cast())?;
        REFERENCE[0].fetch_add(1, Ordering::Relaxed);
        REFERENCE[1].fetch_add(reserved as u64, Ordering::Relaxed);
        REFERENCE[3].fetch_add(1, Ordering::Relaxed);
        Some(Self { base, len: bytes, committed: map.into_boxed_slice() })
    }

    /// The reserved address is not readable until range() succeeds.
    pub(in crate::shadow) fn data(&self) -> *mut u8 { self.base.as_ptr() }

    fn has(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        self.committed[block / 64].load(Acquire) & (1 << (block % 64)) != 0
    }

    pub(in crate::shadow) fn range(&self, at: usize, len: usize) -> Option<*mut u8> {
        use std::sync::atomic::Ordering::Release;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let end = at.checked_add(len)?;
        if end > self.len { return None; }
        if len == 0 { return Some(self.data().wrapping_add(at)); }
        let mut block = at / Self::BLOCK;
        let last = end.div_ceil(Self::BLOCK);
        while block < last {
            if self.has(block) { block += 1; continue; }
            let first = block;
            block += 1;
            while block < last && !self.has(block) { block += 1; }
            // Windows permits committing already committed pages without
            // changing their contents. Concurrent overlapping commit calls
            // are safe; publish bits only after the actual commit succeeds.
            let start = self.data().wrapping_add(first * Self::BLOCK);
            let bytes = (block - first) * Self::BLOCK;
            let made = unsafe { VirtualAlloc(start.cast(), bytes, MEM_COMMIT, PAGE_READWRITE) };
            if made != start.cast() { return None; }
            for i in first..block {
                let bit = 1u64 << (i % 64);
                if self.committed[i / 64].fetch_or(bit, Release) & bit == 0 {
                    REFERENCE[2].fetch_add(Self::BLOCK as u64, Ordering::Relaxed);
                }
            }
        }
        Some(self.data().wrapping_add(at))
    }
}
impl Drop for CpuSnapshot {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        REFERENCE[0].fetch_sub(1, Ordering::Relaxed);
        if unsafe { VirtualFree(self.data().cast(), 0, MEM_RELEASE) } == 0 {
            REFERENCE[4].fetch_add(1, Ordering::Relaxed);
            tracing::error!("failed to release CPU-only reference bytes");
        } else {
            // No range() calls can still be active while dropping this owner.
            let blocks = self.committed.iter()
                .map(|w| u64::from(w.load(Ordering::Relaxed).count_ones()))
                .sum::<u64>();
            REFERENCE[1].fetch_sub(self.len.next_multiple_of(Self::BLOCK) as u64, Ordering::Relaxed);
            REFERENCE[2].fetch_sub(blocks * Self::BLOCK as u64, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[test]
fn cpu_reference_pages_are_zeroed_and_writable() {
    assert!(CpuSnapshot::new(0).is_none());
    let pages = CpuSnapshot::new(3 * CpuSnapshot::BLOCK + 1).expect("CPU reservation");
    assert!(!pages.has(0) && !pages.has(3));
    let bytes = unsafe { std::slice::from_raw_parts_mut(pages.range(0, 65537).unwrap(), 65537) };
    assert!(bytes.iter().all(|&b| b == 0));
    bytes[0] = 0x37;
    bytes[65536] = 0x42;
    assert!(pages.has(0) && pages.has(1) && !pages.has(2) && !pages.has(3));
    assert_eq!(unsafe { *pages.range(0, 1).unwrap() }, 0x37);
    assert_eq!(unsafe { *pages.range(65536, 1).unwrap() }, 0x42);
    assert!(pages.range(3 * CpuSnapshot::BLOCK, 2).is_none());
    assert!(pages.range(usize::MAX, 1).is_none());
    assert!(!pages.has(3));
}

#[cfg(test)]
#[test]
fn windows_commits_only_accessed_reference_blocks() {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE,
    };
    let n = CpuSnapshot::BLOCK;
    let pages = CpuSnapshot::new(8 * n).unwrap();
    let state = |block| {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let addr = pages.data().wrapping_add(block * n);
        assert_ne!(unsafe {
            VirtualQuery(addr.cast(), &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
        }, 0);
        info.State
    };
    assert_eq!(state(0), MEM_RESERVE);
    assert_eq!(state(7), MEM_RESERVE);
    unsafe { pages.range(4 * n + 9, 1).unwrap().write(0x5a); }
    assert_eq!(state(4), MEM_COMMIT);
    assert_eq!(state(3), MEM_RESERVE);
    assert_eq!(state(5), MEM_RESERVE);
    assert_eq!(state(0), MEM_RESERVE);
    assert_eq!(unsafe { *pages.range(4 * n + 9, 1).unwrap() }, 0x5a);
}

#[cfg(test)]
#[test]
fn reference_commit_is_sparse_and_does_not_clear_existing_bytes() {
    let n = CpuSnapshot::BLOCK;
    let pages = CpuSnapshot::new(70 * n).unwrap();
    unsafe { pages.range(64 * n + 4, 1).unwrap().write(91); }
    assert!(pages.has(64) && !pages.has(63) && !pages.has(65));
    let ptr = pages.range(63 * n, 3 * n).unwrap();
    assert!(pages.has(63) && pages.has(65) && !pages.has(0));
    assert_eq!(unsafe { ptr.add(n + 4).read() }, 91);
    assert_eq!(unsafe { ptr.read() }, 0);
}

pub(in crate::shadow) struct HashBacking<T> {
    ready: OnceLock<T>,
    init: Mutex<()>,
}
impl<T> Default for HashBacking<T> {
    fn default() -> Self {
        Self {
            ready: OnceLock::new(),
            init: Mutex::new(()),
        }
    }
}
impl<T> HashBacking<T> {
    #[inline]
    pub(in crate::shadow) fn get(&self) -> Option<&T> {
        if let Some(ready) = self.ready.get() {
            return Some(ready);
        }
        // A reader arriving during first allocation used to wait on the
        // old mutex. Do not mistake initialization for a missing hash.
        let _init = self.init.lock().unwrap_or_else(|e| e.into_inner());
        self.ready.get()
    }

    pub(in crate::shadow) fn make(&self, make: impl FnOnce() -> Option<T>) -> bool {
        if self.ready.get().is_some() {
            return false;
        }
        let _init = self.init.lock().unwrap_or_else(|e| e.into_inner());
        if self.ready.get().is_some() {
            return false;
        }
        let Some(value) = make() else {
            return false;
        };
        assert!(self.ready.set(value).is_ok(), "serialized hash publication");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[test]
    fn allocation_failure_retries_then_publishes_exactly_once() {
        let backing = HashBacking::default();
        assert_eq!(backing.get(), None);
        assert!(!backing.make(|| None::<u64>));
        let calls = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..16 {
                let b = &backing;
                let calls = &calls;
                s.spawn(move || {
                    b.make(|| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Some(17)
                    });
                    assert_eq!(b.get(), Some(&17));
                });
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!backing.make(|| panic!("already published")));
    }

    #[test]
    fn ready_read_does_not_take_initialization_mutex() {
        let backing = HashBacking::default();
        assert!(backing.make(|| Some(29)));
        let init = backing.init.lock().unwrap();
        assert_eq!(backing.get(), Some(&29));
        assert!(!backing.make(|| panic!("ready path")));
        drop(init);
    }

    #[test]
    fn unpublished_reader_waits_for_in_progress_allocation() {
        use std::sync::mpsc;
        let backing = HashBacking::default();
        let (entered, enter) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (result, read) = mpsc::channel();
        std::thread::scope(|s| {
            let b = &backing;
            let make = s.spawn(move || {
                b.make(|| {
                    entered.send(()).unwrap();
                    wait.recv().unwrap();
                    Some(51)
                })
            });
            enter.recv().unwrap();
            let b = &backing;
            s.spawn(move || result.send(b.get().copied()).unwrap());
            let early = read.recv_timeout(std::time::Duration::from_millis(20));
            release.send(()).unwrap();
            assert!(make.join().unwrap());
            assert!(early.is_err(), "read returned before allocation finished");
            assert_eq!(read.recv().unwrap(), Some(51));
        });
    }
}
