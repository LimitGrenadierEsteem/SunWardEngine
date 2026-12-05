use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
const MEM_WRITE_WATCH: u32 = 0x20_0000;

#[test]
fn written_pages_are_reported_to_every_asker() {
    // SAFETY: a fresh write-watched allocation, freed at the end.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4 * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(p, 0);
    let (start, end) = (p, p + 4 * PAGE);
    // The journal may hold pages of another test's memory that was here.
    let (none, before) = writes(start, end, false).expect("watched");
    assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
    // SAFETY: committed pages of ours.
    unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
    let (now, after) = writes(start, end, false).expect("watched");
    let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
    assert_eq!(new(after), [(p / PAGE + 1, now)]);
    // Another asker after the kernel's bit was cleared still sees it.
    let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
    assert!(later > now);
    assert_eq!(new(again), [(p / PAGE + 1, now)]);
    let mut plain = vec![0u8; PAGE];
    assert!(
        writes(
            plain.as_mut_ptr() as usize,
            plain.as_ptr() as usize + PAGE,
            true
        )
        .is_none()
    );
    // SAFETY: our allocation.
    unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
}

/// A kernel read into a guarded view block fails; opened first, it
/// lands and the block counts as written.
#[test]
fn kernel_reads_into_guarded_blocks_after_opening() {
    use std::io::{Read, Seek, Write};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };
    // SAFETY: a pagefile section of two blocks, mapped read-write.
    let view = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
    };
    assert_ne!(view, 0);
    assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"from the disk").unwrap();
    // `ReadFile` inside: the kernel writes the view.
    let read = |file: &mut std::fs::File| {
        file.rewind().unwrap();
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
        file.read(into).is_ok_and(|n| n == 13)
    };
    assert!(
        !read(&mut file),
        "the kernel does not fault into our handler"
    );
    writing(view + 100, 13);
    assert!(read(&mut file));
    // SAFETY: the bytes just read.
    let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
    assert_eq!(landed, b"from the disk");
    assert_eq!(
        guard(view, view + 2 * BLOCK),
        Some((view / PAGE..view / PAGE + 1).collect())
    );
    // Before the view goes, as the runtime does: the address may be
    // another test's the moment it is free.
    title_memory_unmapping(view, 2 * BLOCK);
    // SAFETY: our view.
    unsafe {
        UnmapViewOfFile(
            windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            },
        )
    };
}

/// A placeholder of `blocks` blocks, each its own.
fn placeholder(blocks: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a fresh placeholder, split.
    unsafe {
        let p = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            blocks * BLOCK,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(p, 0);
        for block in 0..blocks - 1 {
            assert_ne!(
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER
                ),
                0
            );
        }
        p
    }
}

/// Private memory of `protect` in place of the placeholder of one block.
fn private_at(at: usize, protect: u32) {
    use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
    // SAFETY: our placeholder.
    let got = unsafe {
        VirtualAlloc2(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            at as *const _,
            BLOCK,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
            protect,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(got as usize, at);
}

fn protection(at: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data the query fills in.
    unsafe {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery(at as *const _, &mut info, size_of_val(&info));
        info.Protect
    }
}

/// A refresh between the opening of a kernel read's destination and the
/// read itself leaves it open: the read lands, and is seen.
#[test]
fn a_refresh_leaves_open_what_the_kernel_is_writing() {
    use std::io::{Read, Seek, Write};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };
    // SAFETY: a pagefile section of two blocks, mapped read-write.
    let view = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
    };
    let at = view.Value as usize;
    assert_ne!(at, 0);
    let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
    assert!(writes(at, at + 2 * BLOCK, true).is_some());
    assert!(published(at, at + 2 * BLOCK) || !light());
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"from the disk").unwrap();
    file.rewind().unwrap();
    let writing = kernel_writing(at + 100, 13);
    // The refresh: the block being written is new to it every time, and
    // stays open; the other is as it was.
    for _ in 0..2 {
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        let (now, found) = writes(at, at + BLOCK, true).expect("a view");
        assert!(found.contains(&(at / PAGE, now)));
        assert!(writable(at) && !writable(at + BLOCK));
        assert!(!published(at, at + BLOCK));
    }
    // SAFETY: 13 bytes of our view, nothing else refers to them.
    let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
    assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
    assert_eq!(into, b"from the disk");
    drop(writing);
    // Seen by the next refresh, and guarded again.
    assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
    assert!(!writable(at));
    assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
    title_memory_unmapping(at, 2 * BLOCK);
    // SAFETY: our view.
    unsafe { UnmapViewOfFile(view) };
}

/// A hole the kernel is to write is no known hole meanwhile, nor is one
/// the runtime has begun to change; after that it is again.
#[test]
fn what_is_left_alone_is_no_known_hole() {
    let p = placeholder(3);
    let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
    let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
    ask();
    let holes = known_holes();
    assert!((0..3).all(known) == holes);
    let writing = kernel_writing(p + BLOCK + 5, 100);
    for _ in 0..2 {
        assert!(known(0) == holes && !known(1) && known(2) == holes);
        let (now, written) = ask();
        assert!(written.contains(&(p / PAGE + 1, now)));
        assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
    }
    assert!(!guards().held.contains(p / BLOCK + 1));
    drop(writing);
    ask();
    assert!((0..3).all(known) == holes);
    {
        let _changing = title_memory_remapping();
        title_memory_unmapping(p, BLOCK);
        ask();
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
    }
    ask();
    assert!((0..3).all(known) == holes);
    title_memory_freed(p, BLOCK);
    assert!(!known(0) && !guards().held.contains(p / BLOCK));
    title_memory_unmapping(p, 3 * BLOCK);
    // SAFETY: our placeholders.
    unsafe {
        for block in 0..3 {
            VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// A refresh during a change of mapping guards nothing the runtime has
/// begun to unmap: no note of it stays behind.
#[test]
fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };
    // SAFETY: a pagefile section of a block, mapped read-write.
    let view = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            BLOCK as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
    };
    let at = view.Value as usize;
    assert_ne!(at, 0);
    assert!(writes(at, at + BLOCK, true).is_some());
    let changing = title_memory_remapping();
    title_memory_unmapping(at, BLOCK);
    assert!(writes(at, at + BLOCK, true).is_some());
    {
        let g = guards();
        assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
    }
    assert!(!published(at, at + BLOCK));
    // SAFETY: our view.
    unsafe { UnmapViewOfFile(view) };
    drop(changing);
    assert!(!guards().left_alone(at / BLOCK));
}

/// Memory at an address where blocks were guarded or absent is not
/// taken for them: code stays code, private memory is not guarded.
#[test]
fn other_memory_at_a_guarded_address_keeps_its_protection() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let p = placeholder(3);
    // SAFETY: a section's block in place of the first placeholder.
    let view = unsafe {
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            BLOCK as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        MapViewOfFile3(
            section,
            GetCurrentProcess(),
            p as *const _,
            0,
            BLOCK,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    assert_eq!(view.Value as usize, p);
    // One block guarded, two absent.
    assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
    // Not told of what comes: the view goes, code is there; and private
    // memory in the holes.
    // SAFETY: our view.
    assert_ne!(
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) },
        0
    );
    private_at(p, PAGE_EXECUTE_READ);
    private_at(p + BLOCK, PAGE_READWRITE);
    private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
    // (The runtime's allocations it tells of, or the holes stay known.)
    title_memory_allocated(p + BLOCK, 2 * BLOCK);
    let as_made = || {
        assert_eq!(protection(p), PAGE_EXECUTE_READ);
        assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
        assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
    };
    let holes = [p / PAGE + 1, p / PAGE + 2];
    for _ in 0..2 {
        let written = guard(p, p + 3 * BLOCK).expect("as a view");
        assert!(
            holes.iter().all(|page| written.contains(page)),
            "copied every time"
        );
        as_made();
        let g = guards();
        assert!(
            holes
                .iter()
                .all(|&block| !g.held.contains(block) && !g.absent.contains(block))
        );
    }
    writing(p, BLOCK);
    as_made();
    title_memory_unmapping(p, 3 * BLOCK);
    // SAFETY: our allocations.
    unsafe {
        for block in 0..3 {
            VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// Memory the title frees leaves no note of its blocks, whether it names
/// its length or the allocation.
#[test]
fn freed_memory_leaves_no_notes() {
    let p = placeholder(3);
    let noted = |block: usize| {
        let g = guards();
        let block = p / BLOCK + block;
        g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
    };
    assert!(guard(p, p + 3 * BLOCK).is_some());
    assert!(noted(0) && noted(1) && noted(2));
    // The middle allocation.
    title_memory_freed(p + BLOCK, 0);
    assert!(noted(0) && !noted(1) && noted(2));
    title_memory_freed(p, BLOCK);
    assert!(!noted(0) && noted(2));
    // Nothing noted there: nothing to do, and nothing beside it.
    title_memory_freed(p + BLOCK, 0);
    assert!(noted(2));
    title_memory_freed(p + 2 * BLOCK, 0);
    assert!(!noted(2));
    // SAFETY: our placeholders.
    unsafe {
        for block in 0..3 {
            VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
        }
    }
}

/// A write between another thread's asking about a range and the second
/// part of a submission's one asking is later than what that thread
/// copied.
#[test]
fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
    // SAFETY: a fresh write-watched allocation, freed at the end.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4 * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(p, 0);
    // One range: `ask_ahead` leaves it.
    let ranges = [(p, p + 4 * PAGE)];
    ask_ahead(ranges.into_iter());
    let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
    // SAFETY: committed pages of ours.
    unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
    ask_rest(&ranges);
    ask_ahead(std::iter::from_fn(|| {
        panic!("a kept asking must not consume another range plan")
    }));
    let last = journal()
        .history()
        .entries(p / PAGE + 1, p / PAGE + 2)
        .first()
        .map(|&(_, g)| g);
    ask_once_end();
    assert!(
        last.is_some_and(|last| last > copied),
        "{last:?} is not after {copied}"
    );
    // SAFETY: our allocation.
    unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
}

/// The runtime maps a view and then tells us; a copy's refresh on another
/// thread can guard it in between. Told, it is the title's to write: a
/// block left read-only and forgotten would be an access violation in
/// title code.
#[test]
fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };
    // SAFETY: a pagefile section of two blocks, mapped read-write; the
    // view holds it.
    let view = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
        CloseHandle(section);
        view
    };
    let at = view.Value as usize;
    assert_ne!(at, 0);
    // The refresh, then the runtime's word.
    assert!(guard(at, at + 2 * BLOCK).is_some());
    assert!(!writable(at) && !writable(at + BLOCK));
    title_memory_remapped(at, 2 * BLOCK);
    assert!(writable(at) && writable(at + BLOCK));
    // SAFETY: inside the view; a fault would end the process.
    unsafe { ((at + 8) as *mut u8).write_volatile(1) };
    // Looked at again as new, and guarded again.
    assert_eq!(
        guard(at, at + 2 * BLOCK),
        Some((at / PAGE..at / PAGE + 2).collect())
    );
    assert!(!writable(at));
    title_memory_unmapping(at, 2 * BLOCK);
    // SAFETY: our view.
    unsafe { UnmapViewOfFile(view) };
}

#[test]
fn writes_in_partly_committed_view_blocks_are_reported() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, SEC_RESERVE,
        UnmapViewOfFile,
    };

    const SIZE: usize = 3 * BLOCK;
    struct View(MEMORY_MAPPED_VIEW_ADDRESS);
    impl Drop for View {
        fn drop(&mut self) {
            title_memory_unmapping(self.0.Value as usize, SIZE);
            // SAFETY: our view is still mapped.
            unsafe { UnmapViewOfFile(self.0) };
        }
    }
    // SAFETY: a new reserved pagefile section. The view holds its own
    // reference after we close the handle, including on assertion failure.
    let view = unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_RESERVE,
            0,
            SIZE as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
        CloseHandle(section);
        assert!(!view.Value.is_null());
        View(view)
    };
    let start = view.0.Value as usize;
    let commit = |at: usize, len| {
        // SAFETY: these pages belong to our reserved view.
        let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed as usize, at);
    };
    let early = start + BLOCK + 3 * KERNEL_PAGE;
    let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
    commit(start, BLOCK);
    commit(early, KERNEL_PAGE);
    let refresh = || guard(start, start + SIZE).unwrap();
    assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
    // The last block is still entirely reserved.
    assert!(!refresh().contains(&(late / PAGE)));

    commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
    for at in [early, late] {
        assert!(writable(at));
        // SAFETY: each address is inside its committed read-write page.
        unsafe { (at as *mut u8).write_volatile(1) };
    }
    assert_eq!(refresh(), [early / PAGE, late / PAGE]);
}

/// A range of view memory whose first block is not mapped is a view
/// all the same: its blocks are reported once, then the ones written
/// or mapped since.
#[test]
fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
        MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a fresh placeholder of three blocks and a pagefile
    // section of three; the middle block is mapped first.
    let (p, section) = unsafe {
        let p = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            3 * BLOCK,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(p, 0);
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (3 * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        (p, section)
    };
    let map = |block: usize| {
        // SAFETY: splits the placeholder at the block and maps the
        // section's block there.
        let view = unsafe {
            VirtualFree(
                (p + block * BLOCK) as *mut _,
                BLOCK,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                (p + block * BLOCK) as *const _,
                (block * BLOCK) as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p + block * BLOCK);
        view
    };
    let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
    let all: Vec<usize> = (0..3).flat_map(pages).collect();
    // Nothing mapped at all: a view with every block absent.
    assert!(is_view(p, p + 3 * BLOCK));
    let middle = map(1);
    title_memory_remapped(p + BLOCK, BLOCK);
    // The range begins in the placeholder, its middle block is a view.
    assert!(is_view(p, p + 3 * BLOCK));
    assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
    assert_eq!(
        guard(p, p + 3 * BLOCK),
        Some(Vec::new()),
        "nothing written since"
    );
    // SAFETY: inside the mapped middle block.
    unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
    assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
    let first = map(0);
    title_memory_remapped(p, BLOCK);
    assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
    assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
    // Memory of ours that is no view stays none.
    let mut local = [0u8; 16];
    let at = local.as_mut_ptr() as usize;
    assert!(!is_view(at, at + local.len()));
    title_memory_unmapping(p, 3 * BLOCK);
    // SAFETY: our views and placeholder.
    unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
        UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
        for block in 0..3 {
            VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
        }
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

/// Blocks of a placeholder between views are reported once, then not
/// again (they cannot be guarded) until the runtime maps them.
#[test]
fn unmapped_blocks_are_reported_once_until_mapped() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
        MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a fresh placeholder of three blocks and a pagefile
    // section of two; block 0 shows the section's first block, as the
    // runtime maps physical pages.
    let (p, section) = unsafe {
        let p = VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            3 * BLOCK,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        ) as usize;
        assert_ne!(p, 0);
        let section = CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (2 * BLOCK) as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        (p, section)
    };
    let map = |block: usize| {
        // SAFETY: splits the placeholder at the block and maps the
        // section's block there.
        let view = unsafe {
            VirtualFree(
                (p + block * BLOCK) as *mut _,
                BLOCK,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                (p + block * BLOCK) as *const _,
                (block * BLOCK) as u64,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p + block * BLOCK);
        view
    };
    let first = map(0);
    let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
    let all: Vec<usize> = (0..3).flat_map(pages).collect();
    assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
    assert_eq!(
        guard(p, p + 3 * BLOCK),
        Some(Vec::new()),
        "nothing written since"
    );
    let second = map(1);
    title_memory_remapped(p + BLOCK, BLOCK);
    assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
    assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
    title_memory_unmapping(p, 3 * BLOCK);
    // SAFETY: our views and placeholder.
    unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
        UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
        for block in 0..3 {
            VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
        }
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

/// A pagefile section mapped twice: two views of the same physical
/// pages, the second left for the test; the section handle, the two
/// addresses.
fn two_views(bytes: usize) -> (usize, usize, usize) {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
    // SAFETY: a fresh pagefile section, mapped twice; the views keep
    // the section alive and the handle is closed by the caller.
    unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            bytes as u32,
            std::ptr::null(),
        );
        assert!(!section.is_null());
        let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
        let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
        assert_ne!(one, 0);
        assert_ne!(two, 0);
        crate::inplace::title_memory_view(one, bytes, section as usize, 0);
        crate::inplace::title_memory_view(two, bytes, section as usize, 0);
        (section as usize, one, two)
    }
}

/// The section of [`two_views`] is closed and its views unmapped; the
/// guard is told they are gone first.
fn drop_views(section: usize, views: &[usize], bytes: usize) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
    for &view in views {
        title_memory_remapped(view, bytes);
        // SAFETY: a view of the section mapped by `two_views`.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            })
        };
    }
    // SAFETY: the section's last reference.
    unsafe { CloseHandle(section as *mut std::ffi::c_void) };
}
mod alias_writes;

/// Of a page taken before, what is taken again is the kernel's pages
/// written since; where they are not known, all of it.
#[test]
fn what_is_taken_again_is_what_was_written() {
    // SAFETY: a fresh write-watched allocation, freed at the end.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4 * PAGE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(p, 0);
    let write = |at: usize| {
        // SAFETY: committed pages of ours.
        unsafe { ((p + at) as *mut u8).write_volatile(1) }
    };
    let tracked = track(p, 4 * PAGE, false).expect("watched");
    // (Other tests' memory was here.)
    (0..4).for_each(|page| write(page * PAGE + 5));
    assert_eq!(
        tracked.take(p, p + 4 * PAGE),
        [(p, p + 4 * PAGE)],
        "never taken"
    );
    assert!(tracked.take(p, p + 4 * PAGE).is_empty());
    write(PAGE + 5000);
    write(PAGE + 8192);
    write(PAGE + 65535);
    write(2 * PAGE);
    assert_eq!(
        tracked.take(p, p + 4 * PAGE),
        [
            (p + PAGE + 4096, p + PAGE + 3 * 4096),
            (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)
        ]
    );
    write(2 * PAGE + 70);
    // Two askings' writes are in what is taken after both.
    assert!(writes(p, p + 4 * PAGE, false).is_some());
    write(2 * PAGE + 9000);
    assert_eq!(
        tracked.take(p, p + 4 * PAGE),
        [
            (p + 2 * PAGE, p + 2 * PAGE + 4096),
            (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)
        ]
    );
    // SAFETY: our allocation.
    unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
}

/// The frames pages were last landed in.
#[test]
fn landed_pages_are_known_by_their_frame() {
    static LANDED: Landed =
        Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
    let landed = &LANDED;
    for page in [
        0,
        5,
        Landed::PAGES - 1,
        Landed::PAGES,
        7 * Landed::PAGES + 3,
    ] {
        assert!(!landed.since(page, 0, 100));
        landed.note(page, 100);
        assert!(
            landed.since(page, 100, 100)
                && landed.since(page, 0, 100)
                && landed.since(page, 90, 110)
        );
        assert!(!landed.since(page, 101, 110));
        landed.note(page, 0x1_0000_0005);
        assert!(
            landed.since(page, 0x1_0000_0000, 0x1_0000_0007)
                && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007)
        );
        assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
    }
    landed.note(usize::MAX / 4096, 1);
    assert!(!landed.since(usize::MAX / 4096, 0, 1));
}

/// The set of blocks against another of the same.
#[test]
fn blocks_are_a_set() {
    let (set, mut other) = (Blocks::new(), BTreeSet::new());
    let mut seed = 1u64;
    let mut next = |n: usize| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as usize % n
    };
    for round in 0..40_000 {
        // About the ends of pieces and words.
        let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
        if next(3) == 0 {
            assert_eq!(set.remove(block), other.remove(&block));
        } else {
            assert_eq!(set.insert(block), other.insert(block));
        }
        assert_eq!(set.contains(block), other.contains(&block));
        if round % 64 == 0 {
            let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
            assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
            assert!(
                set.range(a..).eq(other.range(a..).copied())
                    && set.range(..).eq(other.iter().copied())
            );
            assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
            assert_eq!(set.len(), other.len());
        }
    }
    assert_eq!(
        set.range(5..usize::MAX).next(),
        other.range(5..).next().copied()
    );
}

/// What is known of a block by its bit is so at every view of its page:
/// the write through one takes the bits of all.
#[test]
fn bits_go_at_every_view() {
    const SIZE: usize = 2 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
    for at in [one, two, one, two] {
        ask(at);
    }
    assert!(published(one, one + SIZE) && published(two, two + SIZE));
    let (before, _) = ask(two);
    // SAFETY: the first view, opened by the handler.
    unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
    assert!(
        published(one, one + BLOCK) && published(two, two + BLOCK),
        "the other block is as it was"
    );
    assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
    let told = |at: usize| {
        ask(at)
            .1
            .iter()
            .find(|w| w.0 == (at + BLOCK) / PAGE)
            .map_or(0, |w| w.1)
    };
    assert!(told(two) > before && told(one) > before);
    drop_views(section, &[one, two], SIZE);
}

/// While the kernel writes through one view, the same page at another
/// is told as written at every asking, and the first is not guarded.
#[test]
fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
    let (section, one, two) = two_views(BLOCK);
    let page = one / PAGE;
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    let writing = kernel_writing(two, 100);
    for _ in 0..3 {
        assert_eq!(
            guard(one, one + BLOCK),
            Some(vec![page]),
            "the kernel may be writing it"
        );
        assert!(writable(two));
    }
    assert!(!written_since_taken(one, 8), "by whom is not known");
    drop(writing);
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    assert!(!writable(two));
    assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
    // SAFETY: opened by the handler.
    unsafe { ((two + 8) as *mut u8).write(1) };
    assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
    drop_views(section, &[one, two], BLOCK);
}

/// What shaders wrote, put in past the guards and told at one view, is
/// told at the others, whose copies have not got it; and so is what we
/// wrote while a submission's one asking stands.
#[test]
fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
    let (section, one, two) = two_views(BLOCK);
    writes(two, two + BLOCK, true).expect("a view");
    let (before, _) = writes(two, two + BLOCK, true).expect("a view");
    assert!(published(two, two + BLOCK));
    landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
    let (_, told) = writes(two, two + BLOCK, true).expect("a view");
    assert!(
        told.iter().any(|w| w.0 == two / PAGE && w.1 > before),
        "{told:?} after {before}"
    );
    assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
    drop_views(section, &[one, two], BLOCK);
}

/// A view is cut in two by the runtime: until that is done, its pages
/// count as written wherever else they are shown.
#[test]
fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
    const SIZE: usize = 3 * BLOCK;
    let (section, one, two) = two_views(SIZE);
    let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
    assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    let changing = title_memory_remapping();
    title_memory_splitting(two, SIZE);
    title_memory_unmapping(two, SIZE);
    for _ in 0..2 {
        assert_eq!(
            guard(one, one + SIZE),
            Some(pages.clone()),
            "written through the part that stays"
        );
    }
    // The first and last page stay mapped.
    for k in [0, 2] {
        title_memory_remapped(two + k * BLOCK, BLOCK);
        crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
    }
    drop(changing);
    assert_eq!(guard(one, one + SIZE), Some(pages));
    assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
    assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
    drop_views(section, &[one, two], SIZE);
}

/// A page shown in more than `MANY_VIEWS` views is guarded at each by
/// itself: the others stay writable, and nothing looks through them all.
#[test]
fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
    let (section, one, two) = two_views(BLOCK);
    let filler = one + (1 << 45);
    for n in 0..MANY_VIEWS {
        crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
    }
    assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
    assert!(writable(two), "another view of it is left alone");
    // SAFETY: the guarded view, opened by the handler.
    unsafe { ((one + 8) as *mut u8).write(1) };
    assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
    title_memory_remapped(filler, MANY_VIEWS * BLOCK);
    drop_views(section, &[one, two], BLOCK);
}

/// A write or mapping that runs past the end of the address space (a
/// title's `fread` with a huge count) covers up to the end; the sum used
/// to overflow. Up there no test has guarded blocks.
#[test]
fn ranges_past_the_address_space_end_do_not_overflow() {
    let top = usize::MAX - 16;
    writing(top, PAGE);
    title_memory_remapped(top, usize::MAX);
}
