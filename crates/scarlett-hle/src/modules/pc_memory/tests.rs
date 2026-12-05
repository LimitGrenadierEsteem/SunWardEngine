use super::*;

fn query(address: *const c_void) -> BasicInformation {
    // SAFETY: plain data; zero is a valid value.
    let mut info: BasicInformation = unsafe { std::mem::zeroed() };
    // SAFETY: a pseudo handle needs no closing.
    let process = unsafe { GetCurrentProcess() };
    assert_eq!(PcVirtualQuery(process, address, &mut info), 1);
    info
}

#[test]
fn alloc_honours_alignment_and_frees() {
    for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
        let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
        let p = PcAlloc(100, attributes);
        assert!(!p.is_null());
        assert_eq!(p as usize % align, 0, "field {field:#x}");
        // SAFETY: 100 bytes were allocated.
        unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
        PcFree(p, attributes);
    }
    let p = PcAlloc(4096, ALLOC_32BIT);
    assert!(!p.is_null() && (p as usize) < 1 << 32);
    PcFree(p, ALLOC_32BIT);
}

#[test]
fn pc_low_address_allocations_preserve_alignment_and_write_watch() {
    struct Allocation(*mut c_void, u64);
    impl Drop for Allocation {
        fn drop(&mut self) {
            PcFreeDefault(self.0, self.1);
        }
    }

    assert!(PcAllocDefault(usize::MAX, ALLOC_32BIT).is_null());
    for field in [4, 16, 20, 21] {
        let attributes = ALLOC_32BIT | field << ALIGNMENT_SHIFT;
        let alignment = 1usize << field;
        for size in [1, PAGE + 1] {
            let allocation = Allocation(PcAllocDefault(size, attributes), attributes);
            let p = allocation.0;
            assert!(!p.is_null(), "low-address allocation failed for alignment {alignment}");
            assert_eq!(p as usize % alignment, 0, "field {field}");
            assert!((p as usize).checked_add(size - 1).is_some_and(|end| end <= u32::MAX as usize));
            let info = query(p);
            assert_eq!(info.host.State, MEM_COMMIT);
            assert_eq!(info.host.AllocationBase, p);
            // SAFETY: this live allocation covers `size` writable bytes.
            unsafe { p.cast::<u8>().write_bytes(0x5a, size) };
            // The stricter alignment must not lose the GPU copy path's
            // write watching. There are at most 17 written 4 KiB pages here.
            let (mut found, mut count, mut granularity) = ([0usize; 32], 32, 0);
            // SAFETY: our live reservation and room for `count` addresses.
            let watched = unsafe {
                windows_sys::Win32::System::Memory::GetWriteWatch(
                    0,
                    p,
                    info.host.RegionSize,
                    found.as_mut_ptr().cast(),
                    &mut count,
                    &mut granularity,
                )
            };
            assert_eq!(watched, 0);
            assert!(count > 0 && granularity > 0);
        }
    }
}

#[test]
fn virtual_alloc_meets_console_constraints() {
    const GPU_READ_WRITE: u32 = 0x2000;
    let p = PcVirtualAlloc(
        std::ptr::null_mut(),
        4 * MIB,
        PAGES_2M | MEM_RESERVE | MEM_COMMIT,
        GRAPHICS | 7 << 12, // 40-bit addresses
        PAGE_READWRITE | GPU_READ_WRITE,
    );
    assert!(!p.is_null());
    assert_eq!(p as usize % (2 * MIB), 0);
    assert!((p as usize) < 1 << 40);
    let info = query(p);
    assert_eq!(info.host.State, MEM_COMMIT);
    assert_eq!(info.host.Protect, PAGE_READWRITE);
    assert_eq!(info.flags & GRAPHICS, GRAPHICS);
    // Write-watched, for the GPU side's copies.
    let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
    // SAFETY: room for `count` addresses.
    let watched = unsafe {
        windows_sys::Win32::System::Memory::GetWriteWatch(
            0,
            p,
            4 * MIB,
            found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    };
    assert_eq!(watched, 0);
    // SAFETY: our own reservation.
    assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    assert_eq!(query(p).flags, 0);
    // No address field: above the 32-bit range and below 2^40, where
    // the console keeps it.
    let p = PcVirtualAlloc(
        std::ptr::null_mut(),
        16 << 30,
        MEM_RESERVE,
        GRAPHICS,
        PAGE_NOACCESS,
    );
    assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
    assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
    // SAFETY: our own reservation.
    assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
}

#[test]
fn transfers_shrink_the_title_budget() {
    let mut before = WorkingSet::default();
    assert_eq!(PcGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
    assert!(before.title_used > 0);
    assert_eq!(PcTransferMemory(0, 128 * MIB - 1), 1);
    assert_eq!(PcTransferMemory(2, MIB), 0, "no tools memory");
    let standard = scarlett_gpu::console::current().unwrap().title_memory().1;
    assert_eq!(PcTransferMemory(0, standard), 0, "over budget");
    let mut after = WorkingSet::default();
    PcGetWorkingSetStatistics(0x2000_0001, &mut after);
    assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
}

#[test]
fn statistics_have_the_console_layout() {
    assert_eq!(size_of::<WorkingSet>(), 0x50);
    assert_eq!(size_of::<BasicInformation>(), 0x40);
    assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
}

#[test]
fn commit_limit_report_includes_request_and_system_commit() {
    let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
    let info = PERFORMANCE_INFORMATION {
        CommitTotal: 512,
        CommitLimit: 768,
        PageSize: 4096,
        ..Default::default()
    };
    let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
    assert!(report.contains("4194304 bytes of physical pages"));
    assert!(report.contains("2 MiB of 3 MiB in use"));
    let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
    assert!(fallback.contains("4194304 bytes of virtual memory"));
    for report in [&report, &fallback] {
        assert!(report.contains("os error 1455"));
        assert!(report.contains("Windows paging file size"));
    }
    assert!(!fallback.contains("System commit:"));
}

#[test]
fn physical_pages_map_alias_and_unmap() {
    let mut pages = [0usize; 3];
    let mut n = 3;
    assert_eq!(PcAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
    assert_eq!(n, 3);
    // Packed into 21 bits as `number >> 4`, as the title keeps them.
    for p in pages {
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }
    // Reservations of 64 KiB pages, as titles make them for mapping.
    let reserve = || {
        PcVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        )
    };
    let (a, b) = (reserve(), reserve());
    assert!(!a.is_null() && !b.is_null());
    let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
    assert_eq!(PcMapPhysicalPages(a, 3, pages.as_ptr()), a);

    // The same page at a second address shows the same bytes.
    assert_eq!(
        PcMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
        at(b, 1)
    );
    // SAFETY: both pages are mapped read-write.
    unsafe {
        at(a, 2).cast::<u8>().write(7);
        assert_eq!(at(b, 1).cast::<u8>().read(), 7);
        a.cast::<u8>().write(1);
    }
    // Writes into pages (DirectStorage's) show through their views.
    assert!(write_physical(&pages[2..], 1, &[9]));
    // SAFETY: mapped read-write.
    assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

    // Unmapping the middle page keeps its neighbours.
    assert_eq!(
        PcMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
        at(a, 1)
    );
    assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
    // SAFETY: still mapped.
    assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

    // A scattered page lands in the hole.
    let addresses = [at(a, 1)];
    assert_eq!(
        PcMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
        1
    );
    // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
    assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
    // Page number 0 unmaps.
    assert_eq!(
        PcMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
        1
    );
    assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
    // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
    assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
    // SAFETY: mapped read-write.
    assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
    assert!(map_alias(b as u64, 0, PAGE as u64));
    assert_eq!(query(b).host.State, MEM_RESERVE);
    assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
    assert_eq!(PcFreePhysicalPages(3, pages.as_ptr()), 1);
    assert_eq!(PcIsToolsMemAvailable(), 0);
}

/// A thread that reads a mapped page in place, as the GPU side reads a
/// texture, never meets the moment in which the runtime has taken the
/// page's view away to map it again: mapping the same pages at the same
/// address unmaps the view and maps a new one, and without the lock the
/// reader faults on a page "reserved, never committed" (the crashes of
/// runs 71 and 74).
#[test]
fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut pages = [0usize; 3];
    let mut n = 3;
    assert_eq!(PcAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
    let a = PcVirtualAlloc(
        std::ptr::null_mut(),
        3 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!a.is_null());
    assert_eq!(PcMapPhysicalPages(a, 3, pages.as_ptr()), a);
    // SAFETY: mapped read-write.
    unsafe { a.cast::<u8>().write(1) };
    let first = a as usize;
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let reader = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut reads = 0u64;
            // (Once at least: the mapping thread may be done before this
            // one's first turn.)
            while reads == 0 || !stop.load(Ordering::Relaxed) {
                let _reading = scarlett_gpu::title_memory_reading();
                // SAFETY: the page is mapped whenever no change of
                // mapping is under way, and none is while `_reading`
                // is held.
                assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                reads += 1;
            }
            reads
        })
    };
    for _ in 0..2000 {
        // The same pages at the same address: the view goes and comes
        // back, with the same bytes.
        assert_eq!(PcMapPhysicalPages(a, 3, pages.as_ptr()), a);
    }
    stop.store(true, Ordering::Relaxed);
    assert!(reader.join().expect("the reader never faulted") > 0);
    assert_eq!(PcMapPhysicalPages(a, 3, std::ptr::null()), a);
    assert_eq!(PcFreePhysicalPages(3, pages.as_ptr()), 1);
}

/// A title thread that reads and writes a page of a view while other
/// pages of the view are unmapped and mapped again, as the console lets
/// it: the page was never given up.
#[test]
fn a_title_thread_goes_on_using_the_rest_of_a_view() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let pages = allocate(4);
    for _ in 0..200 {
        // A new reservation each time: the pieces of a view cut up stay
        // cut up.
        let a = PcVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(PcMapPhysicalPages(a, 4, pages.as_ptr()), a);
        let (first, stop) = (a as usize, AtomicBool::new(false));
        // SAFETY: mapped read-write.
        unsafe { (first as *mut u64).write_volatile(0) };
        std::thread::scope(|s| {
            let title = s.spawn(|| {
                let mut n = 0u64;
                // SAFETY (the block): the first page is the title's all
                // the time; a fault would end the process.
                unsafe {
                    while !stop.load(Ordering::Relaxed) {
                        assert_eq!((first as *const u64).read_volatile(), n);
                        n += 1;
                        (first as *mut u64).write_volatile(n);
                    }
                }
                n
            });
            // SAFETY: as above.
            while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
            for page in [3, 2, 1] {
                let at = a.wrapping_byte_add(page * PAGE);
                assert_eq!(PcMapPhysicalPages(at, 1, std::ptr::null()), at);
                assert_eq!(PcMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
            }
            stop.store(true, Ordering::Relaxed);
            assert!(title.join().expect("the title's thread never faulted") > 0);
        });
        assert_eq!(PcMapPhysicalPages(a, 4, std::ptr::null()), a);
    }
    assert_eq!(PcFreePhysicalPages(4, pages.as_ptr()), 1);
}

/// Many pages in one call: mapped, moved over each other's addresses,
/// given twice in one list, copied by the GPU's mappings and unmapped.
#[test]
fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
    const N: usize = 200;
    let pages = allocate(N);
    let a = PcVirtualAlloc(
        std::ptr::null_mut(),
        2 * N * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    ) as usize;
    let at = |k: usize| (a + k * PAGE) as *mut c_void;
    let first = |k: usize| at(k).cast::<u64>();
    for round in 0..4_usize {
        // Every address shows another page each round.
        let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
        assert_eq!(
            PcMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()),
            1
        );
        for i in 0..N {
            // SAFETY: mapped read-write.
            unsafe {
                if round > 0 {
                    assert_eq!(
                        first((i + 7 * round) % N).read(),
                        (1000 * (round - 1) + i) as u64
                    );
                }
                first((i + 7 * round) % N).write((1000 * round + i) as u64);
            }
        }
    }
    // The GPU's copies of the mappings, in ranges and one by one; a page
    // mapped from one the same call has mapped shows the same.
    let half = (N / 2 * PAGE) as u64;
    let (from, to) = (a as u64, at(N) as u64);
    assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
    for k in 0..N / 2 {
        // SAFETY: mapped read-write.
        unsafe {
            assert_eq!(first(N + k).read(), first(k).read());
            assert_eq!(first(N + N / 2 + k).read(), first(k).read());
            first(N + k).write(5);
            assert_eq!(first(k).read(), 5);
        }
    }
    // An address twice: the last one counts; page 0 unmaps.
    let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
    let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
    assert_eq!(
        PcMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()),
        1
    );
    assert_eq!(query(at(2)).host.State, MEM_RESERVE);
    // SAFETY: mapped read-write; the same page at both.
    unsafe {
        first(0).write(77);
        assert_eq!(
            PcMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()),
            1
        );
        assert_eq!(
            (first(2).read(), first(4).read(), first(6).read()),
            (77, 77, 77)
        );
    }
    // A page the title does not own.
    assert_eq!(
        PcMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()),
        0
    );
    // All gone, also parts of a larger view.
    assert_eq!(PcMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
    // SAFETY: placeholders of ours, nothing mapped in them.
    unsafe {
        VirtualFree(
            at(0),
            4 * PAGE,
            MEM_RELEASE | 1, /* MEM_COALESCE_PLACEHOLDERS */
        )
    };
    assert_eq!(PcMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
    assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
    assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
    assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
    assert_eq!(PcFreePhysicalPages(N, pages.as_ptr()), 1);
}

/// Pages keep what they hold however often they are mapped, moved and
/// unmapped without a commit or a split of their own.
#[test]
fn pages_mapped_again_hold_what_they_held() {
    let pages = allocate(3);
    let a = PcVirtualAlloc(
        std::ptr::null_mut(),
        8 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!a.is_null());
    let at = |k: usize| a.wrapping_byte_add(k * PAGE);
    for round in 0..6_usize {
        for (k, page) in pages.iter().enumerate() {
            let to = at((round + 2 * k) % 8);
            assert_eq!(PcMapPhysicalPages(to, 1, page), to);
            let first = to.cast::<u64>();
            // SAFETY: mapped read-write; the far end of the page too.
            unsafe {
                if round > 0 {
                    assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                    assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                }
                first.write((round * 16 + k) as u64);
                first.add(PAGE / 8 - 1).write(k as u64);
            }
        }
        for k in 0..pages.len() {
            let to = at((round + 2 * k) % 8);
            assert_eq!(PcMapPhysicalPages(to, 1, std::ptr::null()), to);
            assert_eq!(query(to).host.State, MEM_RESERVE);
        }
        // The title joins what it unmapped: the next view splits it anew.
        if round == 3 {
            // SAFETY: placeholders of ours, nothing mapped in them.
            unsafe {
                VirtualFree(
                    a,
                    8 * PAGE,
                    MEM_RELEASE | 1, /* MEM_COALESCE_PLACEHOLDERS */
                )
            };
        }
    }
    assert_eq!(PcFreePhysicalPages(3, pages.as_ptr()), 1);
}

#[test]
fn pc_identical_remaps_preserve_windows_and_skip_gpu_writer() {
    let pages = allocate(3);
    let a = PcVirtualAlloc(std::ptr::null_mut(), 3 * PAGE,
        MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
    assert!(!a.is_null());
    assert_eq!(PcMapPhysicalPages(a, 3, pages.as_ptr()), a);
    unsafe {
        a.cast::<u8>().write(0x43);
        a.wrapping_byte_add(PAGE).cast::<u8>().write(0x52);
        a.wrapping_byte_add(2 * PAGE).cast::<u8>().write(0x63);
    }
    let start = a as usize;
    let ids = pages.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    // A real remapping must acquire the writer and would block here.
    // Avoid hanging the test on regression: drop the reader before join.
    let reading = scarlett_gpu::title_memory_reading();
    let worker = std::thread::spawn(move || {
        let a = start as *mut c_void;
        let second = a.wrapping_byte_add(PAGE);
        let same = PcMapPhysicalPages(a, 3, ids.as_ptr()) == a
            && PcMapPhysicalPages(second, 1, ids[1..].as_ptr()) == second
            && PcMapPhysicalPagesScatter(&second, 1, ids[1..].as_ptr()) != 0
            && map_alias(second as u64, second as u64, PAGE as u64);
        tx.send(same).unwrap();
    });
    let completed = rx.recv_timeout(std::time::Duration::from_secs(3));
    drop(reading);
    worker.join().unwrap();
    assert_eq!(completed, Ok(true));
    assert_eq!(physical().views.get(&start).map(|v| v.0), Some(3 * PAGE));
    assert_eq!(unsafe { a.wrapping_byte_add(PAGE).cast::<u8>().read() }, 0x52);
    // A changed identity is NOT skipped, even when it belongs to the same section.
    let second = a.wrapping_byte_add(PAGE);
    assert_eq!(PcMapPhysicalPagesScatter(&second, 1, pages.as_ptr()), 1);
    assert_eq!(unsafe { second.cast::<u8>().read() }, 0x43);
    assert_eq!(unsafe { a.wrapping_byte_add(2 * PAGE).cast::<u8>().read() }, 0x63);
    assert_eq!(PcMapPhysicalPages(a, 3, std::ptr::null()), a);
    assert_eq!(PcFreePhysicalPages(3, pages.as_ptr()), 1);
}

#[test]
fn mapping_no_pages_changes_nothing() {
    let pages = allocate(2);
    let a = PcVirtualAlloc(
        std::ptr::null_mut(),
        2 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    );
    assert!(!a.is_null());
    assert_eq!(PcMapPhysicalPages(a, 2, pages.as_ptr()), a);
    // SAFETY: both pages are mapped read-write.
    unsafe { a.cast::<u8>().write(5) };
    let second = a.wrapping_byte_add(PAGE);

    // A count of 0 at the start of a view, inside it and past it: with
    // pages, without (an unmap), and as the GPU's page-mapping copy.
    for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
        assert_eq!(PcMapPhysicalPages(at, 0, pages.as_ptr()), at);
        assert_eq!(PcMapPhysicalPages(at, 0, std::ptr::null()), at);
        assert!(map_alias(at as u64, a as u64, 0));
        assert!(map_alias(at as u64, 0, 0));
    }

    // The view is still the one view it was.
    let view = physical().views.get(&(a as usize)).map(|v| v.0);
    assert_eq!(view, Some(2 * PAGE));
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(query(second).host.State, MEM_COMMIT);
    // SAFETY: still mapped.
    assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

    // A count of 1 still unmaps that page alone.
    assert_eq!(PcMapPhysicalPages(second, 1, std::ptr::null()), second);
    assert_eq!(query(second).host.State, MEM_RESERVE);
    assert_eq!(query(a).host.State, MEM_COMMIT);
    assert_eq!(PcMapPhysicalPages(a, 1, std::ptr::null()), a);
    assert_eq!(PcFreePhysicalPages(2, pages.as_ptr()), 1);
}

#[test]
fn remap_preflight_preserves_previous_views_on_invalid_source() {
    pc_mapping_probe().unwrap();
    assert!(PcMapPhysicalPages(PAGE as *mut c_void,usize::MAX,std::ptr::null()).is_null());
}

/// What a title that maps and unmaps pages all the time costs the
/// workers that write others: 24 threads look pages up, fill one and
/// tell of it, as a request does, while one maps.
/// `cargo test --release -p scarlett-hle --lib map_bench -- --ignored --nocapture`
#[test]
#[ignore = "a benchmark"]
fn map_bench() {
    use std::sync::atomic::AtomicU64;
    use std::time::{Duration, Instant};
    let pages = allocate(1024);
    let a = PcVirtualAlloc(
        std::ptr::null_mut(),
        1024 * PAGE,
        MEM_RESERVE | PAGES_64K,
        0,
        PAGE_READWRITE,
    ) as usize;
    for mapping in [false, true] {
        let (done, waited, worst, maps) = (
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        );
        let until = Instant::now() + Duration::from_secs(3);
        std::thread::scope(|s| {
            if mapping {
                s.spawn(|| {
                    let at: Vec<*mut c_void> =
                        (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                    while Instant::now() < until {
                        assert_eq!(
                            PcMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()),
                            1
                        );
                        assert_eq!(
                            PcMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()),
                            1
                        );
                        maps.fetch_add(512, Ordering::Relaxed);
                    }
                });
            }
            for t in 0..24 {
                let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                s.spawn(move || {
                    let mut i = 256 + t * 16;
                    while Instant::now() < until {
                        let page = &pages[i..=i];
                        i = if i == 256 + t * 16 + 15 {
                            256 + t * 16
                        } else {
                            i + 1
                        };
                        let began = Instant::now();
                        assert!(pages_known(page, 0, PAGE));
                        let mut window = page_window(page, 0, PAGE).unwrap();
                        let looked = began.elapsed();
                        window.bytes().fill(t as u8);
                        let began = Instant::now();
                        pages_written(page, 0, PAGE);
                        let took = (looked + began.elapsed()).as_nanos() as u64;
                        waited.fetch_add(took, Ordering::Relaxed);
                        worst.fetch_max(took, Ordering::Relaxed);
                        done.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        let n = done.load(Ordering::Relaxed).max(1);
        println!(
            "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
            n as f64 / 3.0,
            waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
            worst.load(Ordering::Relaxed) as f64 / 1e6,
            maps.load(Ordering::Relaxed) as f64 / 3.0
        );
    }
    assert_eq!(PcFreePhysicalPages(1024, pages.as_ptr()), 1);
}

/// `n` pages of one new allocation.
fn allocate(n: usize) -> Vec<usize> {
    let (mut pages, mut given) = (vec![0; n], n);
    assert_eq!(
        PcAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
        1
    );
    assert_eq!(given, n);
    pages
}

/// The bytes of one page, through a view of our own.
fn page_bytes(page: usize) -> Vec<u8> {
    let slice = page_table().pages.get(&page).cloned().expect("known page");
    View::map(&slice, 1).expect("mapped").bytes().to_vec()
}

#[test]
fn runs_group_consecutive_pages_of_one_allocation() {
    let (a, b) = (allocate(3), allocate(1));
    let lengths = |pages: &[usize], offset, len| {
        runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
    };
    assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
    // Only the pages the bytes reach.
    assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
    assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
    assert_eq!(lengths(&a, 0, 0), Some(vec![]));
    // Out of order, or across allocations: one run each.
    assert_eq!(
        lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
        Some(vec![1, 1, 1])
    );
    assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
    // A slice that follows on in another section starts a run.
    assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
    // Too few pages for the bytes, or an unknown one.
    assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
    assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
    assert_eq!(lengths(&a, usize::MAX, 2), None);
    assert_eq!(PcFreePhysicalPages(3, a.as_ptr()), 1);
    assert_eq!(PcFreePhysicalPages(1, b.as_ptr()), 1);
}

#[test]
fn writes_cross_runs_and_allocations() {
    let (a, b) = (allocate(2), allocate(1));
    let pages = [a[0], a[1], b[0]];
    let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
    let offset = PAGE - 32;
    // Past the third page: the second run is too short.
    assert!(!write_physical(&pages, offset, &data));
    assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
    let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
    assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
    assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
    assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
    assert!(
        !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
        "unknown page"
    );
    assert_eq!(PcFreePhysicalPages(2, a.as_ptr()), 1);
    assert_eq!(PcFreePhysicalPages(1, b.as_ptr()), 1);
}

/// Pages say where the title has them mapped, byte for byte (after
/// fork PR #571's test; its runs are whole pages).
#[test]
fn pages_say_where_they_are_mapped() {
    let pages = allocate(3);
    let reserve = |n: usize| {
        let at = PcVirtualAlloc(
            std::ptr::null_mut(),
            n * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!at.is_null());
        at
    };
    // `b` keeps a page unmapped at either end, so that no run at `b`
    // ever touches one at `a`, wherever the host puts the two.
    let (a, b) = (reserve(3), reserve(4));
    assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
    // All three at `a`; the last two at `b`, from its second page on.
    assert_eq!(PcMapPhysicalPages(a, 3, pages.as_ptr()), a);
    let second = b.wrapping_byte_add(PAGE);
    assert_eq!(PcMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
    let (a, second) = (a as usize, second as usize);
    let sorted = |mut runs: Vec<(usize, usize)>| {
        runs.sort_unstable();
        runs
    };
    assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
    // A request for part of a page names those bytes alone.
    assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
    // Across two pages, shown at two addresses each: one run at each.
    assert_eq!(
        shown_at(&pages, PAGE + 1, PAGE),
        sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
    );
    // A page unmapped in the middle of a view: the rest still shows.
    let middle = (a + PAGE) as *mut c_void;
    assert_eq!(PcMapPhysicalPages(middle, 1, std::ptr::null()), middle);
    assert_eq!(
        shown_at(&pages, 0, 3 * PAGE),
        sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
    );
    // Too few pages for the bytes: nothing (the write fails too).
    assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
    for (at, n) in [(a, 3), (second, 2)] {
        let at = at as *mut c_void;
        assert_eq!(PcMapPhysicalPages(at, n, std::ptr::null()), at);
    }
    assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
    assert_eq!(PcFreePhysicalPages(3, pages.as_ptr()), 1);
}

#[test]
fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
    let ms = std::time::Duration::from_millis;
    assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
    assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
    // A window without a call, then one short one.
    assert!(!busy_after(true, ms(5), ms(4000)));
}

#[test]
fn fixed_mapping_threads_do_not_wait_for_busy_tracking() {
    let tracking = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
    let (send, receive) = std::sync::mpsc::channel();
    let caller = std::thread::spawn(move || {
        for threads in [1, 8, 32] {
            drop(Busy::for_threads(Some(threads)));
        }
        send.send(()).unwrap();
    });
    let result = receive.recv_timeout(std::time::Duration::from_secs(5));
    drop(tracking);
    caller.join().unwrap();
    result.expect("fixed mapping threads waited for unused busy tracking");
    // Adaptive mode retains the timing guard that selects its thread count.
    assert!(Busy::for_threads(None).is_some());
}

#[test]
fn page_windows_cover_one_run_in_place() {
    let (a, b) = (allocate(3), allocate(1));
    let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
    assert_eq!(window.bytes().len(), PAGE);
    window.bytes().fill(0x5a);
    drop(window);
    let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
    assert!(second[..3].iter().all(|&b| b == 0));
    assert!(second[3..].iter().all(|&b| b == 0x5a));
    assert!(third[..3].iter().all(|&b| b == 0x5a));
    assert!(third[3..].iter().all(|&b| b == 0));
    // Several runs, or an unknown page: no window.
    assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
    assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
    assert!(page_window(&[0x10], 0, 1).is_none());
    // One page of several is still one run.
    assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
    assert!(page_window(&a, usize::MAX, 2).is_none());
    assert!(!pages_known(&a, usize::MAX, 2));
    assert!(page_window(&a, 0, 3 * PAGE + 1).is_none());
    assert_eq!(PcFreePhysicalPages(3, a.as_ptr()), 1);
    assert_eq!(PcFreePhysicalPages(1, b.as_ptr()), 1);
}

#[test]
fn reverse_alias_index_keeps_long_views_and_sections_separate() {
    let a = allocate(SHORT + 3);
    let b = allocate(SHORT + 3);
    let (sa, sb) = {
        let table = page_table();
        (table.pages[&a[0]].clone(), table.pages[&b[0]].clone())
    };
    let mut index = Shown::default();
    let long = (SHORT + 3) * PAGE;
    let (x, y, z) = (0x10000000usize, 0x20000000usize, 0x30000000usize);
    index.note(x, long, &sa);
    index.note(y, long, &sb);
    let last = Slice {
        section: sa.section.clone(),
        index: sa.index + SHORT + 2,
    };
    index.note(z, PAGE, &last);
    let collect = |index: &Shown, slice: &Slice| {
        let mut addresses = Vec::new();
        index.visit(slice, |at| addresses.push(at));
        addresses.sort_unstable();
        addresses
    };
    assert_eq!(collect(&index, &sa), vec![x]);
    assert_eq!(collect(&index, &sb), vec![y]);
    assert_eq!(collect(&index, &last), vec![x + (SHORT + 2) * PAGE, z]);
    index.forget(x, long, &sa);
    assert_eq!(collect(&index, &last), vec![z]);
    assert_eq!(collect(&index, &sb), vec![y]);
    index.forget(z, PAGE, &last);
    index.forget(y, long, &sb);
    assert!(index.long.is_empty() && index.pages.is_empty());
    assert_eq!(PcFreePhysicalPages(a.len(), a.as_ptr()), 1);
    assert_eq!(PcFreePhysicalPages(b.len(), b.as_ptr()), 1);
}

#[test]
fn remap_batch_size_is_independent_from_execution_threads() {
    assert_eq!(parse_map_batch_pages(None), 16);
    assert_eq!(parse_map_batch_pages(Some("1")), 1);
    assert_eq!(parse_map_batch_pages(Some("16")), 16);
    assert_eq!(parse_map_batch_pages(Some("256")), 256);
    assert_eq!(parse_map_batch_pages(Some("1024")), 256);
    assert_eq!(parse_map_batch_pages(Some("0")), 1);
    assert_eq!(parse_map_batch_pages(Some("invalid")), 16);

    assert_eq!(parse_map_threads(None), Some(8));
    assert_eq!(parse_map_threads(Some("1")), Some(1));
    assert_eq!(parse_map_threads(Some("8")), Some(8));
    assert_eq!(parse_map_threads(Some("64")), Some(32));
    assert_eq!(parse_map_threads(Some("auto")), None);
    assert_eq!(parse_map_threads(Some("invalid")), Some(8));

    assert_eq!(active_map_threads(Some(1), true, WIDE), 1);
    assert_eq!(active_map_threads(Some(8), false, WIDE), 8);
    assert_eq!(active_map_threads(None, false, 2), 1);
    assert_eq!(active_map_threads(None, true, 2), 2);
    assert_eq!(active_map_threads(None, true, WIDE), WIDE);
    assert_eq!(host_map_thread_limit(16, 1), 1);
    assert_eq!(host_map_thread_limit(16, 4), 2);
    assert_eq!(host_map_thread_limit(16, 8), 6);
    assert_eq!(host_map_thread_limit(16, 32), 16);
}

