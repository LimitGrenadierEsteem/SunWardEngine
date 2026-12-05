//! GPU access permissions reported by the title's virtual memory allocator.
//!
//! A buffer UAV can span several allocations with different GPU permissions.
//! The CPU can still write constants in pages that disallow shader stores.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

#[derive(Default)]
struct ReadOnlyRanges(Vec<(u64, u64)>);

impl ReadOnlyRanges {
    fn insert(&mut self, start: u64, end: u64) {
        let first = self.0.partition_point(|&(_, hi)| hi < start);
        let last = self.0.partition_point(|&(lo, _)| lo <= end);
        let merged = if first < last {
            (self.0[first].0.min(start), self.0[last - 1].1.max(end))
        } else {
            (start, end)
        };
        self.0.splice(first..last, [merged]);
    }

    fn remove(&mut self, start: u64, end: u64) {
        let (first, last) = self.overlaps(start, end);
        if first < last {
            let (lo, hi) = (self.0[first].0, self.0[last - 1].1);
            let prefix = (lo < start).then_some((lo, start));
            let suffix = (end < hi).then_some((end, hi));
            self.0.splice(first..last, prefix.into_iter().chain(suffix));
        }
    }

    fn overlaps(&self, start: u64, end: u64) -> (usize, usize) {
        (
            self.0.partition_point(|&(_, hi)| hi <= start),
            self.0.partition_point(|&(lo, _)| lo < end),
        )
    }

    fn writable(&self, start: u64, end: u64) -> Option<Vec<(u64, u64)>> {
        let (first, last) = self.overlaps(start, end);
        if first >= last {
            return None;
        }
        let mut writable = Vec::new();
        let mut cursor = start;
        for &(lo, hi) in &self.0[first..last] {
            if cursor < lo {
                writable.push((cursor, lo));
            }
            cursor = hi;
        }
        if cursor < end {
            writable.push((cursor, end));
        }
        Some(writable)
    }
}

static RANGES: OnceLock<RwLock<ReadOnlyRanges>> = OnceLock::new();

fn check_requested() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK
        .get_or_init(|| std::env::var_os("SCARLETT_GPU_RO_CHECK").is_some_and(|value| value == "1"))
}

pub(crate) fn skip() -> bool {
    static SKIP: OnceLock<bool> = OnceLock::new();
    *SKIP.get_or_init(|| {
        !check_requested()
            && std::env::var_os("SCARLETT_GPU_RO_SKIP").is_some_and(|value| value == "1")
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) fn check() -> bool {
    check_requested()
}

pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    if !(skip() || cfg!(feature = "diagnostics") && check_requested()) || len == 0 {
        return;
    }
    let Some(end) = at.checked_add(len) else {
        return;
    };
    let ranges = RANGES.get_or_init(RwLock::default);
    ranges
        .write()
        .unwrap_or_else(|error| error.into_inner())
        .insert(at as u64, end as u64);
}

pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if let Some(ranges) = RANGES.get().filter(|_| len != 0) {
        ranges
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .remove(at as u64, at.saturating_add(len) as u64);
    }
}

/// If Windows cannot resolve the extent of a release, discard the evidence
/// rather than let a stale read-only range suppress writes at reused addresses.
pub(crate) fn forget_all() {
    if let Some(ranges) = RANGES.get() {
        ranges
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .0
            .clear();
    }
}

pub(crate) fn writable(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.checked_add(len).filter(|end| *end > start)?;
    RANGES
        .get()?
        .read()
        .unwrap_or_else(|error| error.into_inner())
        .writable(start, end)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn overlaps(start: u64, len: u64) -> bool {
    RANGES.get().is_some_and(|ranges| {
        let (first, last) = ranges
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .overlaps(start, start.saturating_add(len));
        len != 0 && first < last
    })
}

#[cfg(feature = "diagnostics")]
pub(crate) static CLIPPED_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(crate) fn count_clipped(len: u64, writable: &[(u64, u64)]) {
    let kept: u64 = writable.iter().map(|&(lo, hi)| hi - lo).sum();
    CLIPPED_BYTES.fetch_add(len - kept, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::ReadOnlyRanges;

    #[test]
    fn clips_read_only_prefix_of_mixed_uav() {
        let mib = 1024 * 1024;
        let start = 256 * mib;
        let mut ranges = ReadOnlyRanges::default();
        ranges.insert(start, start + 27 * mib);
        assert_eq!(
            ranges.writable(start, start + 174 * mib),
            Some(vec![(start + 27 * mib, start + 174 * mib)])
        );
        assert_eq!(ranges.writable(start + 27 * mib, start + 174 * mib), None);
        assert_eq!(ranges.writable(start, start + 27 * mib), Some(vec![]));
    }

    #[test]
    fn merges_adjacent_ranges_and_reclassifies_the_middle() {
        let mut ranges = ReadOnlyRanges::default();
        ranges.insert(30, 50);
        ranges.insert(10, 30);
        ranges.insert(40, 60);
        ranges.remove(20, 40);
        assert_eq!(
            ranges.writable(0, 70),
            Some(vec![(0, 10), (20, 40), (60, 70)])
        );
        assert_eq!(ranges.writable(20, 40), None);
    }

    #[test]
    fn release_preserves_neighbouring_protections() {
        let mut ranges = ReadOnlyRanges::default();
        ranges.insert(10, 60);
        ranges.remove(20, 50);
        assert_eq!(ranges.0, [(10, 20), (50, 60)]);
        ranges.remove(0, 60);
        assert_eq!(ranges.writable(10, 60), None);
    }
}
