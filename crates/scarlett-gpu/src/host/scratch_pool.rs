//! scratch pool.
use super::*;

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
pub(super) struct Counted {
    /// Not reset since it was made.
    pub(super) fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    pub(super) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    pub(super) fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping.
pub(super) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    pub(super) gpu: u64,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

pub(super) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
pub(super) const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
pub(super) const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `SCARLETT_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
pub(super) fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

pub(super) use crate::idle_pool::Spare;
type ScratchSpare = Spare<Chunk>;
static SPARE: Mutex<ScratchSpare> = Mutex::new(ScratchSpare::new());

// Only buffers from successfully reset lists, whose submissions have
// completed and whose close restored COMMON, may enter this pool.
static BATCH_SPARE: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());
const BATCH_SPARE_LIMIT: u64 = 4 << 20;
pub(super) fn batch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_INDIRECT_SCRATCH_POOL").is_some_and(|v| v == "1"))
}
pub(super) fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    if !batch_pool() || crate::residency::pressured() {
        return None;
    }
    BATCH_SPARE.try_lock().ok()?.take(size)
}
pub(super) fn give_batch_buffers(buffers: Vec<ID3D12Resource>, size: u64) {
    if buffers.is_empty() || !batch_pool() || crate::residency::pressured() {
        return;
    }
    let mut excess = Vec::new();
    if let Ok(mut spare) = BATCH_SPARE.try_lock() {
        for b in buffers {
            if let Some(b) = spare.give(b, size, BATCH_SPARE_LIMIT) {
                excess.push(b);
            }
        }
    }
    drop(excess);
}
fn trim_batch_spare() -> u64 {
    let freed = match BATCH_SPARE.try_lock() {
        Ok(mut spare) => spare.drain(),
        Err(_) => return 0,
    };
    let bytes = freed.iter().map(|(_, n)| *n).sum();
    drop(freed);
    bytes
}

// Only virgin budget buffers enter this cache. Ownership transfers to one
// HostList permanently, preserving its existing zero/readback lifecycle.
const BUDGET_IDLE_MAX: usize = 8;
const BUDGET_ALLOCATION_ESTIMATE: u64 = 64 << 10;
static MAPPED_BUDGETS: Mutex<Vec<(ID3D12Resource, usize)>> = Mutex::new(Vec::new());
static CARD_BUDGETS: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());
static BUDGET_MISSES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static BUDGET_HITS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static BUDGET_FALLBACKS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(super) fn budget_pool_line() {
    if !budget_prewarm() {
        return;
    }
    let hits = BUDGET_HITS.each_ref().map(|n| n.load(Ordering::Relaxed));
    let fallbacks = BUDGET_FALLBACKS
        .each_ref()
        .map(|n| n.load(Ordering::Relaxed));
    let mapped_idle = MAPPED_BUDGETS.try_lock().ok().map(|p| p.len());
    let card_idle = CARD_BUDGETS.try_lock().ok().map(|p| p.len());
    tracing::info!(
        ?hits,
        ?fallbacks,
        ?mapped_idle,
        ?card_idle,
        "indirect budget pool totals (mapped,card)"
    );
}
fn budget_prewarm() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_BUDGET_PREWARM").is_some_and(|v| v == "1"))
}
pub(super) fn take_mapped_budget(host: &Host) -> Option<(ID3D12Resource, usize)> {
    if budget_prewarm() {
        if let Some(b) = MAPPED_BUDGETS.try_lock().ok().and_then(|mut p| p.pop()) {
            BUDGET_HITS[0].fetch_add(1, Ordering::Relaxed);
            return Some(b);
        }
        BUDGET_MISSES[0].fetch_add(1, Ordering::Relaxed);
        BUDGET_FALLBACKS[0].fetch_add(1, Ordering::Relaxed);
    }
    host.shared_buffer(256).map(|(b, p)| (b, p as usize))
}
pub(super) fn take_card_budget(host: &Host) -> Option<ID3D12Resource> {
    if budget_prewarm() {
        if let Some(b) = CARD_BUDGETS.try_lock().ok().and_then(|mut p| p.pop()) {
            BUDGET_HITS[1].fetch_add(1, Ordering::Relaxed);
            return Some(b);
        }
        BUDGET_MISSES[1].fetch_add(1, Ordering::Relaxed);
        BUDGET_FALLBACKS[1].fetch_add(1, Ordering::Relaxed);
    }
    host.uav_buffer(256)
}
fn trim_budget_spare() -> u64 {
    let mapped = MAPPED_BUDGETS
        .try_lock()
        .ok()
        .map(|mut p| std::mem::take(&mut *p))
        .unwrap_or_default();
    let card = CARD_BUDGETS
        .try_lock()
        .ok()
        .map(|mut p| std::mem::take(&mut *p))
        .unwrap_or_default();
    // Return logical payload bytes, matching the existing scratch trim convention.
    (mapped.len() + card.len()) as u64 * 256
}
fn budget_target(misses: u64) -> usize {
    misses.min(BUDGET_IDLE_MAX as u64) as usize
}
fn warm_budget<T>(
    pool: &Mutex<Vec<T>>,
    target: usize,
    epoch: u64,
    mut create: impl FnMut() -> Option<T>,
) {
    for _ in 0..target {
        crate::residency::sample_scratch_prewarm_headroom();
        if warm_pressure(BUDGET_ALLOCATION_ESTIMATE) || WARM_EPOCH.load(Ordering::Acquire) != epoch
        {
            return;
        }
        if pool.lock().unwrap_or_else(|e| e.into_inner()).len() >= target {
            return;
        }
        let Some(resource) = create() else {
            return;
        };
        crate::residency::sample_scratch_prewarm_headroom();
        let pressure = warm_pressure(0);
        let mut resource = Some(resource);
        {
            let mut idle = pool.lock().unwrap_or_else(|e| e.into_inner());
            if !pressure && WARM_EPOCH.load(Ordering::Acquire) == epoch && idle.len() < target {
                idle.push(resource.take().unwrap());
            }
        }
        // Driver releases outside the pool lock.
        drop(resource);
    }
}
fn warm_budgets(host: &Host, targets: [usize; 2], epoch: u64) {
    warm_budget(&MAPPED_BUDGETS, targets[0], epoch, || {
        host.shared_buffer(256).map(|(b, p)| (b, p as usize))
    });
    warm_budget(&CARD_BUDGETS, targets[1], epoch, || host.uav_buffer(256));
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
pub(super) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        crate::prep_profile::add(crate::prep_profile::Counter::ScratchPoolHits, 1);
        return Some(chunk);
    }
    if scratch_pool() {
        if prewarm_enabled() {
            if let Some(i) = WARM_CLASSES.iter().position(|&v| v == size) {
                WARM_MISSES[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        crate::prep_profile::add(crate::prep_profile::Counter::ScratchPoolMisses, 1);
    }
    create_chunk(host, size)
}

fn create_chunk(host: &Host, size: u64) -> Option<Chunk> {
    let (buffer, data) = host.upload_buffer_owned(
        size,
        crate::allocation_registry::Class::Scratch,
        std::panic::Location::caller(),
    )?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    // SAFETY: the upload buffer is live and its GPU address is stable.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
pub(super) fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let enabled = scratch_pool();
        for (chunk, size) in chunks {
            let back = if enabled {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Drops spare scratch chunks kept idle when host memory is pressured.
pub(super) fn trim_spare_chunks() {
    let freed = drain_spare(&mut SPARE.lock().unwrap_or_else(|e| e.into_inner()));
    release_spare(freed);
    trim_batch_spare();
    trim_budget_spare();
    super::scratch_allocator::retired::trim();
}

/// Allocation failure can occur while holding other allocator locks.
/// Never wait for the spare pool from that path.
pub(super) fn try_trim_spare_chunks() -> u64 {
    let freed = match SPARE.try_lock() {
        Ok(mut spare) => drain_spare(&mut spare),
        Err(std::sync::TryLockError::Poisoned(e)) => drain_spare(&mut e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => return 0,
    };
    release_spare(freed)
        + trim_batch_spare()
        + trim_budget_spare()
        + super::scratch_allocator::retired::trim()
}
fn drain_spare(spare: &mut ScratchSpare) -> Vec<(Chunk, u64)> {
    WARM_EPOCH.fetch_add(1, Ordering::AcqRel);
    spare.drain()
}
static WARM_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const WARM_CLASSES: [u64; 5] = [256 << 10, 512 << 10, 1 << 20, 2 << 20, 4 << 20];
const WARM_BYTES: u64 = 4 << 20;
const WARM_JOBS: usize = 8;
static WARM_MISSES: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static WARM_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn prewarm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SCRATCH_PREWARM").is_some_and(|v| v == "1"))
}
fn warm_pressure(bytes: u64) -> bool {
    !crate::residency::scratch_prewarm_room(bytes)
}

fn discard_warm_misses() {
    for misses in &WARM_MISSES {
        misses.swap(0, Ordering::Relaxed);
    }
}

// Bounded targets derived from misses since the previous sweep.
fn warm_plan(misses: [u64; 5], idle: [usize; 5]) -> Vec<(u64, usize)> {
    let mut budget = WARM_BYTES;
    let mut jobs = WARM_JOBS;
    let mut plan = Vec::new();
    for (i, size) in WARM_CLASSES.into_iter().enumerate() {
        let target = misses[i].min(WARM_JOBS as u64) as usize;
        let count = target
            .saturating_sub(idle[i])
            .min(jobs)
            .min((budget / size) as usize);
        if count != 0 {
            plan.push((size, idle[i] + count));
            budget -= size * count as u64;
            jobs -= count;
        }
    }
    plan
}

struct WarmRun;
impl Drop for WarmRun {
    fn drop(&mut self) {
        WARM_RUNNING.store(false, Ordering::Release);
    }
}

/// Called by the existing once-per-second resource sweep. Only one worker
/// can run. No resource creation or driver call is done on the sweep thread.
pub(super) fn scratch_prewarm_tick() {
    let scratch = prewarm_enabled() && scratch_pool();
    let budgets = budget_prewarm();
    if !scratch && !budgets {
        return;
    }
    crate::residency::sample_scratch_prewarm_headroom();
    if warm_pressure(WARM_BYTES) {
        discard_warm_misses();
        for misses in &BUDGET_MISSES {
            misses.swap(0, Ordering::Relaxed);
        }
        crate::prep_profile::add(crate::prep_profile::Counter::ScratchPrewarmPressureSkips, 1);
        return;
    }
    let Some(host) = made_host() else {
        return;
    };
    if WARM_RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let (idle, epoch) = {
        let pool = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        (
            WARM_CLASSES.map(|size| pool.count(size)),
            WARM_EPOCH.load(Ordering::Acquire),
        )
    };
    let misses = std::array::from_fn(|i| WARM_MISSES[i].swap(0, Ordering::Relaxed));
    let plan = if scratch {
        warm_plan(misses, idle)
    } else {
        Vec::new()
    };
    let targets = if budgets {
        BUDGET_MISSES
            .each_ref()
            .map(|m| budget_target(m.swap(0, Ordering::Relaxed)))
    } else {
        [0; 2]
    };
    if plan.is_empty() && targets == [0; 2] {
        WARM_RUNNING.store(false, Ordering::Release);
        return;
    }
    let result = std::thread::Builder::new()
        .name("scratch-prewarm".into())
        .spawn(move || {
            let _running = WarmRun;
            warm_execute(host, &plan, epoch);
            warm_budgets(host, targets, epoch);
        });
    if result.is_err() {
        WARM_RUNNING.store(false, Ordering::Release);
    }
}

fn warm_execute(host: &Host, plan: &[(u64, usize)], epoch: u64) {
    use crate::prep_profile::Counter as PC;
    let profile = crate::prep_profile::counters();
    let mut budget = WARM_BYTES;
    let mut jobs = WARM_JOBS;
    for &(size, target) in plan {
        while jobs != 0 && budget >= size {
            crate::residency::sample_scratch_prewarm_headroom();
            if warm_pressure(size) {
                profile.add(PC::ScratchPrewarmPressureSkips, 1);
                return;
            }
            if WARM_EPOCH.load(Ordering::Acquire) != epoch {
                return;
            }
            {
                let pool = SPARE.lock().unwrap_or_else(|e| e.into_inner());
                if pool.count(size) >= target || pool.bytes().saturating_add(size) > SPARE_MOST {
                    break;
                }
            }
            // Never call the driver with the pool locked: upload recovery
            // itself may attempt to trim idle scratch.
            jobs -= 1;
            budget -= size;
            let Some(chunk) = create_chunk(host, size) else {
                return;
            };
            crate::residency::sample_scratch_prewarm_headroom();
            let rejected = {
                let mut pool = SPARE.lock().unwrap_or_else(|e| e.into_inner());
                if warm_pressure(0)
                    || WARM_EPOCH.load(Ordering::Acquire) != epoch
                    || pool.count(size) >= target
                {
                    Some(chunk)
                } else {
                    let rejected = pool.give(chunk, size, SPARE_MOST);
                    if rejected.is_none() {
                        ALIVE[3].fetch_add(1, Ordering::Relaxed);
                        ALIVE[4].fetch_add(size, Ordering::Relaxed);
                        profile.add(PC::ScratchPrewarmCreated, 1);
                        profile.add(PC::ScratchPrewarmBytes, size);
                    }
                    rejected
                }
            };
            if let Some(chunk) = rejected {
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                profile.add(PC::ScratchPrewarmRejected, 1);
                drop(chunk);
                break;
            }
        }
    }
}

#[cfg(test)]
mod warm_tests {
    use super::*;
    #[test]
    fn budget_warm_target_is_bounded() {
        assert_eq!(budget_target(0), 0);
        assert_eq!(budget_target(3), 3);
        assert_eq!(budget_target(u64::MAX), BUDGET_IDLE_MAX);
    }
    #[test]
    fn scratch_warm_plan_is_bounded_and_subtracts_idle() {
        assert!(warm_plan([0; 5], [0; 5]).is_empty());
        assert!(warm_plan([1; 5], [1; 5]).is_empty());
        assert_eq!(
            warm_plan([0, 4, 0, 0, 0], [0, 2, 0, 0, 0]),
            vec![(512 << 10, 4)]
        );
        let plan = warm_plan([100; 5], [0; 5]);
        assert!(plan.iter().map(|(s, n)| s * *n as u64).sum::<u64>() <= WARM_BYTES);
        assert!(plan.iter().map(|(_, n)| *n).sum::<usize>() <= WARM_JOBS);
    }
}
#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "fresh D3D12 process with SCARLETT_SCRATCH_PREWARM=1"]
fn scratch_prewarm_reuses_resources_and_respects_epoch() {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(made_host().is_none());
    assert!(scratch_pool() && prewarm_enabled());
    let host = host().expect("D3D12 host");
    let size = 512 << 10;
    let old = take_chunk(host, size).expect("cold allocation");
    assert_eq!(SPARE.lock().unwrap().count(size), 0);
    scratch_prewarm_tick();
    let start = std::time::Instant::now();
    while WARM_RUNNING.load(Ordering::Acquire) {
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let gpu = {
        let pool = SPARE.lock().unwrap();
        assert_eq!(pool.count(size), 1);
        pool.peek(size).expect("warm resource").gpu
    };
    let reused = take_chunk(host, size).expect("warm allocation");
    assert_eq!(reused.gpu, gpu);
    assert_ne!(old.gpu, reused.gpu);
    let epoch = WARM_EPOCH.load(Ordering::Acquire);
    give_chunks(vec![(old, size), (reused, size)]);
    trim_spare_chunks();
    assert_ne!(WARM_EPOCH.load(Ordering::Acquire), epoch);
    warm_execute(host, &[(size, 1)], epoch);
    assert_eq!(SPARE.lock().unwrap().count(size), 0);
}

fn release_spare(freed: Vec<(Chunk, u64)>) -> u64 {
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
    bytes
}
