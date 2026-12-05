//! memory probe.
use super::*;

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    let _span = tex_span(7, len as u64);
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`SCARLETT_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
pub(super) fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
pub(super) fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    readable_sampled(last - first + 1, all, |i| (first + i) * KERNEL_PAGE, |_| {})
}

/// Shared query engine for contiguous and sparse samples. Preserve the
/// checked read fallback for every page not confirmed by the kernel.
fn readable_sampled(
    of: usize,
    all: bool,
    address: impl Fn(usize) -> usize,
    mut on_read: impl FnMut(usize),
) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let mut profile = crate::prep_profile::enabled().then(|| PageProbeSample::new(of));
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = 0;
    while page < of {
        let n = (of - page).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = address(page + i) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        // A disabled query is not evidence of residency. The existing
        // checked-read fallback remains mandatory.
        let asked = probe_policy::query(probe_policy::direct_probe(), || {
            let _span = tex_span(17, (n * KERNEL_PAGE) as u64);
            let start = (profile.is_some() || texture_profile()).then(std::time::Instant::now);
            let asked = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    info.as_mut_ptr().cast(),
                    (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
                )
            } != 0;
            if let Some(start) = start {
                let elapsed = start.elapsed();
                if let Some(sample) = profile.as_mut() {
                    let ns = elapsed.as_nanos() as u64;
                    sample.query_calls += 1;
                    sample.queried_pages += n as u64;
                    sample.query_failures += u64::from(!asked);
                    sample.query_ns += ns;
                    sample.max_query_ns = sample.max_query_ns.max(ns);
                }
                probe_policy::report_slow(address(page), n, asked, elapsed);
            }
            asked
        })
        .unwrap_or(false);
        let _probe_span = tex_span(18, (n * KERNEL_PAGE) as u64);
        // Resident-only batches need neither per-page fallback branches nor
        // repeated timing and profiling checks. Preserve callback ordering.
        let resident = asked
            && info[..n]
                .iter()
                .all(|entry| unsafe { entry.VirtualAttributes.Flags } & 1 != 0);
        if resident {
            if let Some(sample) = profile.as_mut() {
                sample.visited_pages += n as u64;
                sample.confirmed_resident_pages += n as u64;
            }
            there += n;
            for i in 0..n {
                on_read(page + i);
            }
            page += n;
            continue;
        }
        let _fallback = crate::slow_profile::scope(
            "page_probe",
            "mixed_or_cold_batch",
            (n * KERNEL_PAGE) as u64,
            "bytes",
        );
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            let checked_address = address(page + i) as *const u8;
            let can_read = if let Some(sample) = profile.as_mut() {
                sample.visited_pages += 1;
                if valid {
                    sample.confirmed_resident_pages += 1;
                    true
                } else {
                    let start = std::time::Instant::now();
                    let ok = crate::host::read_into(checked_address, &mut byte);
                    let ns = start.elapsed().as_nanos() as u64;
                    sample.fallback_reads += 1;
                    sample.fallback_successes += u64::from(ok);
                    sample.fallback_failures += u64::from(!ok);
                    sample.fallback_read_ns += ns;
                    sample.max_fallback_read_ns = sample.max_fallback_read_ns.max(ns);
                    ok
                }
            } else {
                valid || crate::host::read_into(checked_address, &mut byte)
            };
            if can_read {
                there += 1;
                on_read(page + i);
            } else if all {
                if let Some(sample) = profile.as_mut() {
                    sample.early_stops += 1;
                }
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn sample_block(start: usize, end: usize, first: usize, index: usize) -> (usize, usize) {
    const BLOCK: usize = 64 << 10;
    let block = first + index * BLOCK;
    (block.max(start), block.saturating_add(BLOCK).min(end))
}
#[cfg(test)]
#[test]
fn sparse_probe_samples_cover_exact_bytes() {
    let b = 64usize << 10;
    for start in [0, 1, 4095, b - 1, b, b + 1] {
        for len in [1, 4096, b, b + 1, 3 * b + 17] {
            let end = start + len;
            let first = start & !(b - 1);
            let n = (end - 1 - first) / b + 1;
            let spans: Vec<_> = (0..n).map(|i| sample_block(start, end, first, i)).collect();
            assert_eq!(spans.first().unwrap().0, start);
            assert_eq!(spans.last().unwrap().1, end);
            assert_eq!(spans.iter().map(|(a, z)| z - a).sum::<usize>(), len);
            assert!(spans.windows(2).all(|p| p[0].1 == p[1].0));
        }
    }
}

pub(super) fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let Some(end) = p.checked_add(len) else {
        return false;
    };
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= p {
            return false;
        }
        p = next;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    let _span = tex_span(8, len as u64);
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `SCARLETT_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BY_VIEWS
        .get_or_init(|| std::env::var_os("SCARLETT_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE
            .get_or_init(|| std::env::var_os("SCARLETT_MAPPED_BY_PAGE").is_some_and(|v| v == "1"))
        {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `SCARLETT_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        static BATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BATCH.get_or_init(|| {
            std::env::var_os("SCARLETT_MAPPED_BATCH_PROBE").is_none_or(|v| v != "0")
        }) {
            let first = start & !(BLOCK - 1);
            let count = (end - 1 - first) / BLOCK + 1;
            readable_sampled(
                count,
                false,
                |i| {
                    let (lo, _) = sample_block(start, end, first, i);
                    lo & !4095
                },
                |i| {
                    let (lo, hi) = sample_block(start, end, first, i);
                    there += (hi - lo) as u64;
                },
            );
            return there;
        }
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}
