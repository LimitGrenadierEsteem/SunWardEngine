//! kernel write.
use super::*;

// Small, non-aliased writes can use the same per-block ownership protocol
// as shared refresh and fault opening. Larger/aliased ranges keep the
// exclusive transaction, including all alias invalidation before opening.
const MAX_SHARED_BLOCKS: usize = 64;

// Counters are relaxed observations; no new lock on the write path.
const SHARED_OK: usize = 0;
const RANGE_FALLBACK: usize = 1;
const CLAIM_FALLBACK: usize = 2;
const ALIAS_FALLBACK: usize = 3;
const RESERVED_EMPTY: usize = 4;
const RESERVED_OPEN: usize = 5;
#[cfg(feature = "diagnostics")]
static KERNEL_OPEN_STATS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

fn note_open(index: usize) {
    #[cfg(feature = "diagnostics")]
    KERNEL_OPEN_STATS[index].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = index;
}

pub(super) fn kernel_open_report() {
    #[cfg(feature = "diagnostics")]
    {
        let [shared, range, claim, alias, empty, reserved] = KERNEL_OPEN_STATS
            .each_ref()
            .map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        if shared | range | claim | alias | empty | reserved != 0 {
            tracing::debug!(
                shared,
                range,
                claim,
                alias,
                empty,
                reserved,
                "kernel write shared transaction totals"
            );
        }
    }
}

fn shared_kernel_open_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    port_guard()
        && *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_KERNEL_WRITE_SHARED").is_some_and(|v| v == "1")
        })
}

fn small_range(first: usize, last: usize) -> bool {
    first < last && last - first <= MAX_SHARED_BLOCKS && last <= Bits::PIECES * Bits::WORDS * 64
}

/// No waits for claims while holding GUARDS. All blocks (not merely the
/// currently protected subset) must be owned before inspecting alias bits.
/// Mapping updates require GUARDS exclusively, and cover/protect requires
/// the same block claims. Return None without changing state on a miss.
fn try_open_small(at: usize, end: usize, open_pages: bool) -> Option<usize> {
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
    if at >= end || !small_range(first, last) {
        note_open(RANGE_FALLBACK);
        return None;
    }
    let blocks: [usize; MAX_SHARED_BLOCKS] = std::array::from_fn(|i| first + i);
    let g = guards_timed_shared();
    let Some(_claims) = Claims::try_all(&blocks[..last - first]) else {
        note_open(CLAIM_FALLBACK);
        return None;
    };
    if g.aliased.range(first..last).next().is_some() {
        note_open(ALIAS_FALLBACK);
        return None;
    }
    let _phase = crate::slow_profile::scope(
        "kernel_write",
        "shared_open",
        (last - first) as u64,
        "64KiB_blocks",
    );
    let count = if open_pages {
        open(&g, at, end)
    } else {
        g.protected.range(first..last).count()
    };
    note_open(SHARED_OK);
    Some(count)
}

fn notify_written_range(at: usize, end: usize, open_pages: bool, enabled: bool) -> usize {
    // Shared path is safe only when every block is claimed and no alias
    // invalidation is required. With no protected block open is a no-op.
    if enabled && let Some(n) = try_open_small(at, end, open_pages) {
        return n;
    }
    let _phase = crate::slow_profile::scope(
        "kernel_write",
        "exclusive_notify",
        end.saturating_sub(at) as u64,
        "bytes",
    );
    let g = guards();
    let count = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count();
    if open_pages && count != 0 {
        open(&g, at, end);
    }
    count
}

fn open_kernel_range(at: usize, end: usize, open_pages: bool, enabled: bool) -> usize {
    if enabled && let Some(n) = try_open_small(at, end, open_pages) {
        return n;
    }
    let _phase = crate::slow_profile::scope(
        "kernel_write",
        "exclusive_open",
        end.saturating_sub(at) as u64,
        "bytes",
    );
    let g = guards_timed();
    if open_pages {
        open(&g, at, end)
    } else {
        g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count()
    }
}

// Register the range before returning the token to the caller. A reserved
// range cannot be protected by subsequent refreshes or alias cover.
fn register_kernel_range(g: &mut Guards, first: usize, last: usize) {
    let _phase = crate::slow_profile::scope(
        "kernel_write",
        "register_range",
        last.saturating_sub(first) as u64,
        "64KiB_blocks",
    );
    let _clear = crate::slow_profile::scope(
        "kernel_write",
        "clear_absent",
        last.saturating_sub(first) as u64,
        "64KiB_blocks",
    );
    let mut cursor = first;
    while cursor < last {
        let mut batch = [0usize; 64];
        let mut n = 0;
        for block in g.absent.range(cursor..last).take(batch.len()) {
            batch[n] = block;
            n += 1;
        }
        if n == 0 {
            break;
        }
        for &block in &batch[..n] {
            g.absent.remove(block);
            if g.held.remove(block) {
                PUBLISHED.clear(block);
            }
        }
        cursor = batch[n - 1] + 1;
    }
    drop(_clear);
    let _insert = crate::slow_profile::scope("kernel_write", "reservation_insert", 1, "range");
    reservations::insert(first, last);
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    scarlett_core::profile_scope!("kernel_will_write", len);
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let opened = {
            scarlett_core::profile_scope!("kernel_guard_open", len);
            open_kernel_range(
                at,
                at.saturating_add(len),
                true,
                shared_kernel_open_enabled(),
            )
        };
        report_kernel_open(at, last, opened);
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

#[inline]
fn report_kernel_open(at: usize, last: usize, opened: usize) {
    #[cfg(feature = "diagnostics")]
    {
        tally(6, opened as u64);
        crate::faultbook::note(
            crate::faultbook::What::Ours,
            at / BLOCK,
            last,
            opened as u64,
        );
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, last, opened);
}

// Bound the number of ranges AND the number of blocks represented by a
// transaction. A larger single range stays on the established path.
const NOTICE_BATCH_RANGES: usize = 8;
const NOTICE_BATCH_BLOCKS: usize = 64;

fn notice_batch_len(ranges: &[(usize, usize)]) -> usize {
    let mut blocks = 0usize;
    let mut count = 0;
    for &(at, len) in ranges.iter().take(NOTICE_BATCH_RANGES) {
        let n = at
            .saturating_add(len)
            .div_ceil(BLOCK)
            .saturating_sub(at / BLOCK);
        if len == 0 || n > NOTICE_BATCH_BLOCKS.saturating_sub(blocks) {
            break;
        }
        blocks += n;
        count += 1;
    }
    count.max(1).min(ranges.len())
}

/// DirectStorage has completed writing its retained physical backing.
/// Batch only notices for this one request; never defer them beyond its
/// completion. The shared-claim mode keeps its existing per-range path.
/// Experimental until real-game acceptance (SCARLETT_STORAGE_BATCH_NOTICE=1).
pub fn writing_ranges(mut ranges: &[(usize, usize)]) {
    scarlett_core::profile_scope!("writing_ranges", ranges.len());
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON
        .get_or_init(|| std::env::var_os("SCARLETT_STORAGE_BATCH_NOTICE").is_some_and(|v| v == "1"))
        || shared_kernel_open_enabled()
    {
        for &(at, len) in ranges {
            writing(at, len);
        }
        return;
    }
    while !ranges.is_empty() {
        let n = notice_batch_len(ranges);
        let (batch, rest) = ranges.split_at(n);
        if batch.len() == 1 {
            writing(batch[0].0, batch[0].1);
        } else {
            writing_batch(batch);
        }
        ranges = rest;
    }
}

fn writing_batch(ranges: &[(usize, usize)]) {
    debug_assert!((2..=NOTICE_BATCH_RANGES).contains(&ranges.len()));
    let light = light();
    let needs_open = |at: usize, len: usize| {
        !light || PROTECTED.any(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK))
    };
    let mut opened = [None; NOTICE_BATCH_RANGES];
    if ranges.iter().any(|&(at, len)| needs_open(at, len)) {
        {
            scarlett_core::profile_scope!("kernel_guard_batch", ranges.len());
            let g = {
                scarlett_core::profile_scope!("kernel_guard_batch_wait", ranges.len());
                guards_timed()
            };
            let _open_phase = crate::slow_profile::scope(
                "kernel_write",
                "guard_batch_open",
                ranges.len() as u64,
                "ranges",
            );
            for (i, &(at, len)) in ranges.iter().enumerate() {
                if needs_open(at, len) {
                    opened[i] = Some(open(&g, at, at.saturating_add(len)));
                }
            }
        }
        // Diagnostic formatting is not part of the guard transaction.
        for (&(at, len), opened) in ranges.iter().zip(opened) {
            if let Some(n) = opened {
                report_kernel_open(at, at.saturating_add(len).div_ceil(BLOCK), n);
            }
        }
    }
    // Never hold the protection lock while taking the descriptor history lock.
    let _phase = crate::slow_profile::scope(
        "kernel_write",
        "descriptor_remap_many",
        ranges.len() as u64,
        "ranges",
    );
    crate::descriptor::host::remapped_many(ranges);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    kernel_writing_impl(at, len, shared_kernel_open_enabled())
}

pub(super) fn kernel_writing_impl(at: usize, len: usize, enabled: bool) -> KernelWrite {
    let end = at.saturating_add(len);
    let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
    // Keep legacy atomic registration/opening for large or aliased ranges.
    // For the small unaliased case, the reservation is installed before
    // dropping the exclusive lock. The kernel cannot write until return.
    let needs_open = {
        let mut g = guards_timed();
        if enabled
            && len != 0
            && at < end
            && small_range(first, last)
            && g.aliased.range(first..last).next().is_none()
        {
            register_kernel_range(&mut g, first, last);
            let needs_open = g.protected.range(first..last).next().is_some();
            note_open(if needs_open {
                RESERVED_OPEN
            } else {
                RESERVED_EMPTY
            });
            needs_open
        } else {
            if enabled {
                note_open(if small_range(first, last) && len != 0 && at < end {
                    ALIAS_FALLBACK
                } else {
                    RANGE_FALLBACK
                });
            }
            let _phase = crate::slow_profile::scope(
                "kernel_write",
                "exclusive_register_open",
                len as u64,
                "bytes",
            );
            open(&g, at, end);
            if len != 0 {
                register_kernel_range(&mut g, first, last);
            }
            false
        }
    };
    let token = KernelWrite(first, if len == 0 { first } else { last });
    if needs_open {
        // Recheck claims and aliases after reacquisition. If either changed,
        // use the original exclusive path; the reservation stays live.
        open_kernel_range(at, end, true, true);
    }
    crate::descriptor::host::remapped(at, len);
    token
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let _phase = crate::slow_profile::scope(
            "kernel_write",
            "release_range",
            self.1.saturating_sub(self.0) as u64,
            "64KiB_blocks",
        );
        reservations::remove(self.0, self.1);
    }
}

/// What `SCARLETT_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("SCARLETT_PAGE_WRITES")
            .as_deref()
            .map(str::trim)
        {
            Ok("0") => 0,
            Ok("1") => 3,
            Ok("slots") => 2,
            Ok("all") => 7,
            _ => 1,
        }
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
/// Observe DirectStorage writing a retained section allocation, including
/// pages that currently have no title mapping. Does not replace guard notice.
pub fn physical_storage_written(section: usize, offset: u64, len: usize) {
    physical_pages::note_storage(section, offset, len);
}

pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    // Physical destinations are observed at their actual section, before
    // alias notification. Plain address writes still use address lookup.
    if !pages {
        physical_pages::note(at, len, physical_pages::Source::Storage);
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        // The original path only opens if a protected block exists. Keep
        // this condition (including its alias semantics) on both paths.
        let enabled = shared_kernel_open_enabled();
        let guarded = notify_written_range(at, end, mode & 1 != 0, enabled);
        if pages {
            WRITTEN[2].fetch_add(guarded as u64, Relaxed);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges
        .iter()
        .any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK)))
    {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let g = guards();
    let blocks: Vec<usize> = ranges
        .iter()
        .flat_map(|&(at, n)| {
            g.protected
                .range(at / BLOCK..(at + n).div_ceil(BLOCK))
                .collect::<Vec<_>>()
        })
        .collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len)
        .into_iter()
        .flat_map(|(_, others)| others)
        .collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&g, at, at.saturating_add(len));
    for other in others {
        open(&g, other, other + BLOCK);
        if mark_changing() {
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

#[cfg(test)]
mod shared_kernel_tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };

    #[test]
    fn storage_notice_batches_are_bounded_and_preserve_range_order() {
        let ranges = vec![(BLOCK, BLOCK); 25];
        assert_eq!(notice_batch_len(&ranges), NOTICE_BATCH_RANGES);
        assert_eq!(notice_batch_len(&[]), 0);
        assert_eq!(notice_batch_len(&[(BLOCK, 0), (BLOCK, BLOCK)]), 1);
        assert_eq!(notice_batch_len(&[(0, 65 * BLOCK), (BLOCK, BLOCK)]), 1);
        assert_eq!(
            notice_batch_len(&[(0, 32 * BLOCK), (BLOCK, 32 * BLOCK), (0, 1)]),
            2
        );
        // Misaligned ranges can span two blocks even for a single page of bytes.
        assert_eq!(notice_batch_len(&[(1, 63 * BLOCK), (0, BLOCK)]), 1);
    }

    #[test]
    fn storage_notice_batch_does_not_open_unrelated_middle_block() {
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
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let previous = PORT_GUARD_IN_TEST.replace(true);
        assert!(guard(at, at + 3 * BLOCK).is_some());
        writing_batch(&[(at, BLOCK), (at + 2 * BLOCK, BLOCK)]);
        {
            let g = guards_shared();
            let first = at / BLOCK;
            assert!(!g.protected.contains(first));
            assert!(g.protected.contains(first + 1));
            assert!(!g.protected.contains(first + 2));
            assert!(!g.clean.contains(first));
            assert!(!g.clean.contains(first + 2));
        }
        title_memory_unmapping(at, 3 * BLOCK);
        PORT_GUARD_IN_TEST.set(previous);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn small_open_uses_claims_and_preserves_unrelated_blocks() {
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
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let previous = PORT_GUARD_IN_TEST.replace(true);
        assert!(guard(at, at + 3 * BLOCK).is_some());
        let first = at / BLOCK;
        {
            let claims = Claims::try_all(&[first + 1]).unwrap();
            assert_eq!(try_open_small(at, at + 2 * BLOCK, true), None);
            assert!(guards_shared().protected.contains(first));
            drop(claims);
        }
        assert_eq!(try_open_small(at, at + 2 * BLOCK, true), Some(2));
        {
            let g = guards_shared();
            assert!(!g.protected.contains(first));
            assert!(!g.protected.contains(first + 1));
            assert!(g.protected.contains(first + 2));
            assert!(!g.clean.contains(first));
        }
        unsafe {
            (at as *mut u8).write_volatile(19);
        }
        assert!(guard(at, at + 3 * BLOCK).is_some());
        let token = kernel_writing_impl(at, 2 * BLOCK, true);
        let overlapping = kernel_writing_impl(at + BLOCK, BLOCK, true);
        drop(token);
        {
            let g = guards_shared();
            assert!(!g.left_alone(first));
            assert!(g.left_alone(first + 1));
        }
        assert!(guard(at, at + 3 * BLOCK).is_some());
        unsafe {
            ((at + BLOCK) as *mut u8).write_volatile(23);
        }
        assert!(!guards_shared().protected.contains(first + 1));
        drop(overlapping);
        assert!(guard(at, at + 3 * BLOCK).is_some());
        assert!(guards_shared().protected.contains(first + 1));
        assert_eq!(
            try_open_small(at, at + (MAX_SHARED_BLOCKS + 1) * BLOCK, true),
            None
        );
        assert_eq!(try_open_small(at, at, true), None);
        title_memory_unmapping(at, 3 * BLOCK);
        PORT_GUARD_IN_TEST.set(previous);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.Value });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }
}
