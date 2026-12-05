use super::*;

#[test]
fn legacy_batches_preserve_dirty_order_and_reprotect() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };
    let section = unsafe {
        CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (3 * BLOCK) as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) }.Value as usize;
    assert_ne!(view, 0);
    let first = view / BLOCK;
    assert!(guard(view, view + 3 * BLOCK).is_some());
    {
        let g = guards();
        for b in first..first + 3 {
            g.clean.remove(b);
        }
    }
    assert_eq!(
        guard_legacy_batched(first, first + 3, &[], std::time::Duration::ZERO, 1),
        (first..first + 3).collect::<Vec<_>>()
    );
    assert!(guard_legacy_batched(first, first + 3, &[], std::time::Duration::ZERO, 1).is_empty());
    title_memory_unmapping(view, 3 * BLOCK);
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: view as *mut _,
        });
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

#[test]
fn shared_batches_preserve_dirty_busy_blocks() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };
    let section = unsafe {
        CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (3 * BLOCK) as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) }.Value as usize;
    assert_ne!(view, 0);
    assert!(guard(view, view + 3 * BLOCK).is_some());
    let first = view / BLOCK;
    {
        let g = guards();
        for b in first..first + 3 {
            assert!(g.protected.contains(b));
            g.clean.remove(b);
        }
    }
    let busy = Claims::wait_for(&[first]);
    let dirty = guard_shared_batched(first, first + 3, std::time::Duration::ZERO, 1, true);
    assert_eq!(dirty, (first..first + 3).collect::<Vec<_>>());
    {
        let g = guards_shared();
        assert!(!g.clean.contains(first));
        assert!(g.clean.contains(first + 1));
        assert!(g.clean.contains(first + 2));
    }
    drop(busy);
    assert_eq!(
        guard_shared_batched(first, first + 3, std::time::Duration::ZERO, 1, true),
        vec![first]
    );
    title_memory_unmapping(view, 3 * BLOCK);
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: view as *mut _,
        });
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

#[test]
fn recheck_claim_preserves_hot_open_and_protected_blocks() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };
    let section = unsafe {
        CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (3 * BLOCK) as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) }.Value as usize;
    assert_ne!(view, 0);
    assert!(guard(view, view + 3 * BLOCK).is_some());
    let first = view / BLOCK;
    let previous = REST_IN_TEST.replace(std::time::Duration::from_secs(30));
    {
        let g = guards();
        assert_eq!(open(&g, view + BLOCK, view + BLOCK + 1), 1);
        g.opened(first + 1);
        g.clean.remove(first);
    }
    {
        let g = guards_shared();
        protect_claimed_in(&g, first, first + 3, true);
        assert!(g.protected.contains(first));
        assert!(g.clean.contains(first));
        assert!(!g.protected.contains(first + 1));
        assert!(!g.clean.contains(first + 1));
        assert!(g.protected.contains(first + 2));
    }
    REST_IN_TEST.set(previous);
    title_memory_unmapping(view, 3 * BLOCK);
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: view as *mut _,
        });
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

#[test]
fn adaptive_guard_batch_respects_explicit_limit() {
    assert_eq!(batch_under_pressure(usize::MAX, true, true), 256);
    assert_eq!(batch_under_pressure(64, true, true), 64);
    assert_eq!(batch_under_pressure(512, true, false), 512);
    assert_eq!(batch_under_pressure(usize::MAX, false, true), usize::MAX);
}

#[test]
fn alias_transaction_pins_complete_group_without_cleaning_other_copy() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };
    let section = unsafe {
        CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            BLOCK as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    let one = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK) }.Value as usize;
    let two = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK) }.Value as usize;
    assert_ne!(one, 0);
    assert_ne!(two, 0);
    crate::inplace::title_memory_section(section as usize, BLOCK as u64, true);
    crate::inplace::title_memory_view(one, BLOCK, section as usize, 0);
    crate::inplace::title_memory_view(two, BLOCK, section as usize, 0);
    install();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let g = guards_shared();
        if protect_alias_transaction(&g, one / BLOCK) {
            if g.clean.contains(one / BLOCK) {
                assert!(g.protected.contains(one / BLOCK));
                assert!(g.protected.contains(two / BLOCK));
                assert!(!g.clean.contains(two / BLOCK));
                break;
            }
        }
        drop(g);
        assert!(
            std::time::Instant::now() < until,
            "mapping never stabilized"
        );
        std::thread::yield_now();
    }
    unsafe {
        ((two + 8) as *mut u8).write_volatile(19);
    }
    assert_eq!(unsafe { ((one + 8) as *const u8).read_volatile() }, 19);
    assert_eq!(guard(one, one + BLOCK), Some(vec![one / BLOCK]));
    for view in [one, two] {
        title_memory_unmapping(view, BLOCK);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            });
        }
    }
    crate::inplace::title_memory_section_gone(section as usize);
    unsafe {
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}
