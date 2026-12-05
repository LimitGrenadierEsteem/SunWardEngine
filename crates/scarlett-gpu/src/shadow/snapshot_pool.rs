//! CPU snapshot ownership, recycling and retention policy.
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<SnapshotPool> = Mutex::new(SnapshotPool::new());
static SNAPSHOT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(crate) fn snapshot_stats() -> [u64; 5] {
    crate::atomic_stats::read(&SNAPSHOT_STATS)
}
fn snapshot_acquired(capacity: usize, reused: bool) {
    SNAPSHOT_STATS[usize::from(reused)].fetch_add(1, Ordering::Relaxed);
    SNAPSHOT_STATS[2].fetch_add(capacity as u64, Ordering::Relaxed);
    let live = SNAPSHOT_STATS[3].fetch_add(capacity as u64, Ordering::Relaxed) + capacity as u64;
    SNAPSHOT_STATS[4].fetch_max(live, Ordering::Relaxed);
}
fn snapshot_released(capacity: usize) {
    SNAPSHOT_STATS[3].fetch_sub(capacity as u64, Ordering::Relaxed);
}

static SNAPSHOT_RECYCLED: AtomicU64 = AtomicU64::new(0);
pub(crate) fn snapshot_recycled() -> u64 {
    SNAPSHOT_RECYCLED.load(Ordering::Relaxed)
}
fn recycle_snapshots() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SNAPSHOT_RECYCLE_DROP").is_some_and(|v| v == "1"))
}

// On a budget contraction, discard an oversized buffer without also
// discarding all smaller buffers that still fit. Preserve descending order.
fn evict_snapshot_pool(pool: &mut Vec<Vec<u8>>, budget: usize, count: usize) -> Vec<Vec<u8>> {
    let (mut bytes, mut kept) = (0usize, 0usize);
    pool.extract_if(.., |v| {
        if budget == 0 || kept >= count || v.capacity() > budget.saturating_sub(bytes) {
            true
        } else {
            bytes += v.capacity();
            kept += 1;
            false
        }
    })
    .collect()
}

fn snapshot_fit(pool: &[Vec<u8>], n: usize) -> Option<usize> {
    let most = n.saturating_mul(4).max(1 << 20);
    // Descending capacity, smallest suitable buffer at the end of the prefix.
    let end = pool.partition_point(|v| v.capacity() >= n);
    end.checked_sub(1).filter(|&i| pool[i].capacity() <= most)
}

/// Capacity-sorted idle buffers; all metadata is protected by POOL's lock.
/// In-flight buffers are never counted here.
struct SnapshotPool {
    idle: Vec<Vec<u8>>,
    bytes: usize,
}
impl SnapshotPool {
    const fn new() -> Self {
        Self {
            idle: Vec::new(),
            bytes: 0,
        }
    }
    fn take(&mut self, n: usize) -> Option<Vec<u8>> {
        let i = snapshot_fit(&self.idle, n)?;
        let v = self.idle.remove(i);
        self.bytes -= v.capacity();
        Some(v)
    }
    fn insert(&mut self, v: Vec<u8>) {
        let at = self
            .idle
            .partition_point(|old| old.capacity() >= v.capacity());
        // All of these live allocations fit in the process address space.
        self.bytes += v.capacity();
        self.idle.insert(at, v);
    }
    fn trim(&mut self, budget: usize, count: usize, recycle: bool) -> Vec<Vec<u8>> {
        if self.bytes <= budget && self.idle.len() <= count && !(recycle && budget == 0) {
            return Vec::new();
        }
        let gone = retain_idle(&mut self.idle, budget, count, recycle);
        self.bytes -= gone.iter().map(Vec::capacity).sum::<usize>();
        gone
    }
}

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
pub(super) fn pooled(n: usize) -> Vec<u8> {
    let cached = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.take(n)
    };
    let reused = cached.is_some();
    // Potentially expensive allocation happens outside the shared pool lock.
    let mut v = cached.unwrap_or_else(|| Vec::with_capacity(n));
    snapshot_acquired(v.capacity(), reused);
    v.clear();
    v
}

/// How many snapshot buffers are kept (`SCARLETT_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("SCARLETT_SNAPSHOT_POOL")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1024)
    })
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn snapshot_budget(pressure: bool, commit: bool) -> usize {
    if commit {
        0
    } else if pressure {
        64 << 20
    } else {
        512 << 20
    }
}

fn snapshot_keep_limit() -> usize {
    snapshot_budget(
        crate::residency::pressured() || crate::residency::shared_tight(),
        crate::residency::commit_tight(),
    )
}

/// Apply the same retention algorithm in trim and return paths.
/// Legacy trim historically ignores the count limit; preserve that policy.
fn retain_idle(
    pool: &mut Vec<Vec<u8>>,
    budget: usize,
    count: usize,
    recycle: bool,
) -> Vec<Vec<u8>> {
    if recycle {
        return evict_snapshot_pool(pool, budget, count);
    }
    let mut total = 0usize;
    let kept = pool
        .iter()
        .take(count)
        .take_while(|v| {
            total = total.saturating_add(v.capacity());
            total <= budget
        })
        .count();
    pool.split_off(kept)
}

/// Only idle CPU snapshots are in POOL; active snapshots cannot be reclaimed.
pub(crate) fn trim_snapshot_pool() {
    let budget = snapshot_keep_limit();
    let recycle = recycle_snapshots();
    let count = if recycle {
        snapshots_kept()
    } else {
        usize::MAX
    };
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.trim(budget, count, recycle)
    };
    drop(gone);
}
pub(crate) fn snapshot_pool_bytes() -> u64 {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).bytes as u64
}

pub(super) fn give_back(v: Vec<u8>) {
    snapshot_released(v.capacity());
    let kept_limit = snapshot_keep_limit();
    if kept_limit == 0 || v.capacity() > kept_limit {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.insert(v);
    let gone = pool.trim(kept_limit, snapshots_kept(), recycle_snapshots());
    drop(pool);
    drop(gone);
}

#[cfg(test)]
#[test]
fn snapshot_cache_budget_respects_pressure() {
    assert_eq!(snapshot_budget(false, false), 512 << 20);
    assert_eq!(snapshot_budget(true, false), 64 << 20);
    assert_eq!(snapshot_budget(true, true), 0);
    assert_eq!(snapshot_budget(false, true), 0);
}

#[cfg(test)]
#[test]
fn snapshot_budget_keeps_smaller_buffers_after_oversized_entries() {
    let mut pool = [128, 64, 32, 16, 8]
        .into_iter()
        .map(Vec::with_capacity)
        .collect::<Vec<Vec<u8>>>();
    let gone = evict_snapshot_pool(&mut pool, 55, 8);
    assert_eq!(
        pool.iter().map(Vec::capacity).collect::<Vec<_>>(),
        vec![32, 16]
    );
    assert_eq!(
        gone.iter().map(Vec::capacity).collect::<Vec<_>>(),
        vec![128, 64, 8]
    );
    assert_eq!(evict_snapshot_pool(&mut pool, 55, 1).len(), 1);
    assert_eq!(evict_snapshot_pool(&mut pool, 0, 8).len(), 1);
    assert!(pool.is_empty());
}

#[cfg(test)]
#[test]
fn snapshot_fit_preserves_order_after_removal() {
    let mut pool = [4096, 2048, 1024, 512]
        .into_iter()
        .map(Vec::with_capacity)
        .collect::<Vec<Vec<u8>>>();
    assert_eq!(snapshot_fit(&pool, 900), Some(2));
    pool.remove(2);
    assert_eq!(snapshot_fit(&pool, 900), Some(1));
    assert_eq!(snapshot_fit(&pool, 4097), None);
    assert!(pool.windows(2).all(|w| w[0].capacity() >= w[1].capacity()));
}

pub(super) fn release_on_shadow_drop(v: Vec<u8>) {
    if recycle_snapshots() {
        SNAPSHOT_RECYCLED.fetch_add(1, Ordering::Relaxed);
        give_back(v);
    } else {
        snapshot_released(v.capacity());
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn pool_usage() -> (u64, u64) {
    let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    (pool.idle.len() as u64, pool.bytes as u64)
}
#[cfg(test)]
#[test]
fn shared_retention_preserves_legacy_prefix_and_recycle_policy() {
    fn sample() -> Vec<Vec<u8>> {
        [128, 64, 32, 16, 8]
            .into_iter()
            .map(Vec::with_capacity)
            .collect()
    }
    let mut pool = sample();
    assert_eq!(retain_idle(&mut pool, 55, 8, false).len(), 5);
    assert!(pool.is_empty());
    let mut pool = sample();
    assert_eq!(retain_idle(&mut pool, 55, 8, true).len(), 3);
    assert_eq!(
        pool.iter().map(Vec::capacity).collect::<Vec<_>>(),
        vec![32, 16]
    );
    let mut pool = sample();
    assert_eq!(retain_idle(&mut pool, 512, 2, false).len(), 3);
    assert_eq!(
        pool.iter().map(Vec::capacity).collect::<Vec<_>>(),
        vec![128, 64]
    );
}

#[cfg(test)]
#[test]
fn cached_snapshot_capacity_matches_reference_across_policy_changes() {
    let mut pool = SnapshotPool::new();
    let mut reference = Vec::<Vec<u8>>::new();
    let mut seed = 71u64;
    let caps = |v: &[Vec<u8>]| v.iter().map(Vec::capacity).collect::<Vec<_>>();
    for i in 0..8192 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let n = (seed >> 32) as usize % 2048;
        if seed % 3 == 0 {
            let expected = snapshot_fit(&reference, n).map(|i| reference.remove(i));
            let actual = pool.take(n);
            assert_eq!(
                expected.as_ref().map(Vec::capacity),
                actual.as_ref().map(Vec::capacity)
            );
        } else {
            let a = Vec::with_capacity(n);
            let b = Vec::with_capacity(n);
            let at = reference.partition_point(|old| old.capacity() >= b.capacity());
            reference.insert(at, b);
            pool.insert(a);
        }
        let budget = if i % 17 == 0 {
            0
        } else {
            (seed >> 40) as usize % 32768
        };
        let count = (seed >> 48) as usize % 64;
        let recycle = seed & 1 == 0;
        let expected = retain_idle(&mut reference, budget, count, recycle);
        let actual = pool.trim(budget, count, recycle);
        assert_eq!(caps(&actual), caps(&expected));
        assert_eq!(caps(&pool.idle), caps(&reference));
        assert_eq!(
            pool.bytes,
            reference.iter().map(Vec::capacity).sum::<usize>()
        );
    }
}
