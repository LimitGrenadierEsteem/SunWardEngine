//! Native Win32 virtual allocation and system-memory queries.
//! The caller translates title ABI flags before calling this module.
use std::ffi::c_void;
use windows_sys::Win32::System::Memory::{
    MEM_EXTENDED_PARAMETER, MEM_RESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
    VirtualAlloc, VirtualAlloc2,
};
use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

fn requires_extended_allocation(base: *mut c_void, kind: u32) -> bool {
    base.is_null() || kind & (MEM_RESERVE_PLACEHOLDER | MEM_REPLACE_PLACEHOLDER) != 0
}

/// Fixed-address ordinary allocations use VirtualAlloc. Reservations with
/// address requirements and placeholder operations retain VirtualAlloc2.
/// Caller must supply the same valid, translated flags and parameter as
/// the former VirtualAlloc2 path.
pub(super) unsafe fn allocate(
    base: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
    requirements: &mut MEM_EXTENDED_PARAMETER,
) -> *mut c_void {
    if !requires_extended_allocation(base, kind) {
        return unsafe { VirtualAlloc(base, size, kind, protect) };
    }
    let constrained = base.is_null();
    unsafe {
        VirtualAlloc2(
            GetCurrentProcess(), base, size, kind, protect,
            if constrained { requirements } else { std::ptr::null_mut() },
            constrained.into(),
        )
    }
}

#[derive(Debug)]
pub(super) struct SystemMemory {
    pub ram: usize,
    pub available_ram: usize,
    pub commit_limit: usize,
    pub commit_used: usize,
}

/// Physical memory from GlobalMemoryStatusEx; system-wide commit from
/// GetPerformanceInfo (not the process-relative ullTotalPageFile field).
/// Never add dedicated VRAM or pretend currently available RAM is a stable
/// allocation budget. Both APIs must succeed.
pub(super) fn system_memory() -> Option<SystemMemory> {
    let mut memory = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    let mut performance = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut memory) } == 0
        || unsafe { K32GetPerformanceInfo(&mut performance, performance.cb) } == 0
    {
        return None;
    }
    Some(SystemMemory {
        ram: usize::try_from(memory.ullTotalPhys).ok()?,
        available_ram: usize::try_from(memory.ullAvailPhys).ok()?,
        commit_limit: performance.CommitLimit.checked_mul(performance.PageSize)?,
        commit_used: performance.CommitTotal.checked_mul(performance.PageSize)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualFree, VirtualProtect,
    };

    #[test]
    fn host_memory_snapshot_is_real_and_bounded() {
        let s = system_memory().expect("Windows RAM and commit statistics");
        assert!(s.ram > 0 && s.available_ram <= s.ram);
        assert!(s.commit_limit > 0 && s.commit_used <= s.commit_limit);
    }

    #[test]
    fn ordinary_fixed_commit_uses_win32_and_supports_native_protection() {
        let base = unsafe { VirtualAlloc(std::ptr::null_mut(), 65536, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!base.is_null());
        struct Reservation(*mut c_void);
        impl Drop for Reservation {
            fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } }
        }
        let _reservation = Reservation(base);
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        assert!(!requires_extended_allocation(base, MEM_COMMIT));
        let committed = unsafe { allocate(base, 4096, MEM_COMMIT, PAGE_READWRITE, &mut parameter) };
        assert_eq!(committed, base);
        unsafe { committed.cast::<u8>().write(0x5a) };
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(committed, 4096, PAGE_READONLY, &mut old) }, 0);
        assert_eq!(old, PAGE_READWRITE);
        assert_eq!(unsafe { committed.cast::<u8>().read() }, 0x5a);
        assert_ne!(unsafe { VirtualProtect(committed, 4096, old, &mut old) }, 0);
        assert!(requires_extended_allocation(base, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
        assert!(requires_extended_allocation(base, MEM_REPLACE_PLACEHOLDER));
        assert!(requires_extended_allocation(std::ptr::null_mut(), MEM_RESERVE));
    }
}
