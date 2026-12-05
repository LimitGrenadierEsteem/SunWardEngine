//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `SCARLETT_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
mod attribution;
mod fence_returns;
pub(crate) use attribution::StagingFencePhase;
mod block_size;
mod fragmentation;
mod global_index;
mod growth_controller;
mod lifetime;
mod ranges;
mod returns;
mod reuse_policy;
use fence_returns::FenceReturns;
pub(crate) use fragmentation::staging_fragmentation;
pub(crate) use lifetime::log_lifetimes;
use ranges::Ranges;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// The local pool must not keep speculative empty heaps when the
/// discrete adapter has less than a small reserve of its own DXGI budget.
/// Unknown budgets are handled by the admission gate, not treated as OOM.
/// Hysteresis avoids repeatedly allocating and freeing blocks near the limit.
fn local_trim_needed(was: bool, memory: Option<[u64; 4]>, discrete: bool) -> bool {
    if !discrete { return false; }
    let Some([budget, used, ..]) = memory else { return was; };
    if budget == 0 { return was; }
    let reserve = (budget / 16).clamp(64 << 20, 512 << 20).min(budget / 4);
    let threshold = if was { reserve.saturating_mul(2) } else { reserve };
    budget.saturating_sub(used) <= threshold
}

static LOCAL_TRIM_PRESSURE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The sampled local pressure also governs native shadow cache retention.
pub(crate) fn local_pressure() -> bool {
    LOCAL_TRIM_PRESSURE.load(Ordering::Relaxed)
}

// Do not retain four GiB of empty texture blocks on a discrete PC just
// because host RAM is plentiful. This only bounds empty completed blocks;
// allocated slices and quarantine/fence ownership remain untouched.
fn local_spare_limit(normal: usize, discrete: bool, tight: bool) -> usize {
    if tight { 0 } else if discrete { normal.min(4) } else { normal }
}

#[test]
fn native_empty_texture_heaps_do_not_consume_the_world_reserve() {
    assert_eq!(local_spare_limit(64,true,false),4);
    assert_eq!(local_spare_limit(2,true,false),2);
    assert_eq!(local_spare_limit(64,true,true),0);
    assert_eq!(local_spare_limit(64,false,false),64);
}

/// Sets the idle pool limits from the actual DXGI budget, once a second.
/// This is periodic maintenance, not eviction of a live resource.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured() || crate::residency::shared_tight();
    let discrete = crate::resource::pc_native_profile::unified_memory() == Some(false);
    let projected = memory.map(|mut m| {
        if let Some(used) = crate::resource::native_texture_pressure_usage(m[0],m[1]) {
            m[1]=used;
        }
        m
    });
    let local_tight = local_trim_needed(LOCAL_TRIM_PRESSURE.load(Ordering::Relaxed), projected, discrete);
    LOCAL_TRIM_PRESSURE.store(local_tight, Ordering::Relaxed);
    let normal_limit = spares(memory, crate::host::keep_freed() && !pressure);
    let limit = local_spare_limit(normal_limit, discrete, local_tight);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    // Only completed/free ranges may be returned by reclaim. The lock is
    // dropped before entering the tile allocator; there is no GPU wait.
    let mut local_released = 0u64;
    if let Ok(mut pool) = TEXTURES.try_lock() {
        let before = pool.capacity();
        // Clear an emergency trim override: the periodic local policy is
        // authoritative again once the budget recovers.
        pool.idle_override = None;
        pool.reclaim(tick, limit, true);
        local_released = before.saturating_sub(pool.capacity());
    }
    if local_tight {
        local_released = local_released.saturating_add(crate::tiles::trim_idle_local());
        if local_released != 0 {
            tracing::info!(released_bytes = local_released, "native local idle heap reclamation");
        }
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure || crate::residency::commit_tight() {
            // Staging is system memory; do not use the local VRAM limit here.
            1
        } else {
            normal_limit.min(STAGING_KEPT)
        };
        pool.idle_override = Some(staging_limit);
        pool.reclaim(tick, staging_limit, true);
    }
}

/// Release fully unused native texture blocks and idle tile heaps.
/// Active resources and ranges waiting on fences remain with their owners.
/// Neither pool lock is held when entering the other allocator.
pub(crate) fn trim_local_for_allocation() -> u64 {
    // When every request hits the same exhausted budget, an empty trim
    // cannot create capacity. Coalesce only no-progress attempts. Successful
    // trims remain immediately useful; no active allocation or fence is cut.
    static GATE: Mutex<()> = Mutex::new(());
    static EMPTY_AT: AtomicU64 = AtomicU64::new(0);
    let Ok(_gate) = GATE.try_lock() else { return 0; };
    let stamp = crate::host::coarse_ms().saturating_add(1);
    let empty = EMPTY_AT.load(Ordering::Relaxed);
    if empty != 0 && stamp.saturating_sub(empty) < 50 {
        return 0;
    }
    let textures = match TEXTURES.try_lock() {
        Ok(mut pool) => {
            // The one-shot OOM trim must not permanently replace the
            // texture pool's normal spare policy.
            let previous = pool.idle_override;
            let released = pool.trim_empty(now());
            pool.idle_override = previous;
            released
        }
        Err(_) => 0,
    };
    let released = textures.saturating_add(crate::tiles::trim_idle_local());
    EMPTY_AT.store(if released == 0 { stamp } else { 0 }, Ordering::Relaxed);
    released
}

#[cfg(test)]
#[test]
fn local_budget_trim_uses_discrete_headroom_and_hysteresis() {
    const MIB: u64 = 1 << 20;
    let budget = 8192 * MIB;
    let sample = |free: u64| Some([budget, budget - free * MIB, 0, 0]);
    assert!(!local_trim_needed(false, sample(1024), true));
    assert!(!local_trim_needed(false, sample(513), true));
    assert!(local_trim_needed(false, sample(512), true));
    assert!(local_trim_needed(false, sample(0), true));
    assert!(local_trim_needed(true, sample(768), true));
    assert!(!local_trim_needed(true, sample(1025), true));
    assert!(!local_trim_needed(false, sample(0), false));
    assert!(!local_trim_needed(false, None, true));
    assert!(local_trim_needed(true, None, true));
    assert!(!local_trim_needed(false, Some([0, 0, 0, 0]), true));
    assert!(local_trim_needed(false, Some([budget, budget + 1, 0, 0]), true));
}

/// Safe on an allocation failure path: never wait for a pool lock,
/// never wait on a GPU fence, never shorten quarantine.
pub(crate) fn trim_staging_for_shared() -> u64 {
    match STAGING.try_lock() {
        Ok(mut pool) => pool.trim_empty(now()),
        Err(_) => 0,
    }
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => {
            SPARE_KEPT
        }
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`SCARLETT_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| {
        std::env::var("SCARLETT_RIPE_BLOCKS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(12)
    })
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe {
        started: 0,
        finished: 0,
        ahead: 0,
    };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe {
            started,
            finished,
            ahead: ahead().min(SPARES.load(Ordering::Relaxed)),
        }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    generation: u64,
    allocation: u64,
    start: u64,
    len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReturnState {
    Held,
    Timed,
    Fenced,
}

#[derive(Clone, Copy, Debug)]
struct RangeOwner {
    piece: Piece,
    state: ReturnState,
    gpu_va: Option<u64>,
}

struct Block<B> {
    memory: B,
    capacity: u64,
    generation: u64,
    free: Ranges,
    affinity: Option<lifetime::Class>,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    capacity_bytes: u64,
    active_blocks: usize,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Option<u64>, Piece)>,
    fenced: FenceReturns,
    next_generation: u64,
    // Staging only: unique within the lifetime of this pool, independent of
    // block reuse. Entries survive quarantine until actual reclamation.
    next_allocation: u64,
    ownership: Option<BTreeMap<u64, RangeOwner>>,
    retired: VecDeque<attribution::Retired>,
    ownership_queued: u64,
    ownership_rejected: u64,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    /// Keep a native allocation failure distinct from an unavailable pool during backoff.
    growth_error: Option<HRESULT>,
    idle_override: Option<usize>,
    growth_controller: growth_controller::GrowthController,
    affinity: Option<lifetime::Class>,
    global_index: Option<global_index::GlobalIndex>,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Self::new_with_ownership(most, true)
    }

    const fn new_with_ownership(most: usize, tracked: bool) -> Self {
        Pool {
            blocks: Vec::new(),
            capacity_bytes: 0,
            active_blocks: 0,
            resting: VecDeque::new(),
            fenced: FenceReturns::new(),
            next_generation: 0,
            next_allocation: 0,
            ownership: if tracked { Some(BTreeMap::new()) } else { None },
            retired: VecDeque::new(),
            ownership_queued: 0,
            ownership_rejected: 0,
            spare: 0,
            most,
            retry_growth_at: 0,
            growth_error: None,
            idle_override: None,
            growth_controller: growth_controller::GrowthController::new(),
            affinity: None,
            global_index: None,
        }
    }

    const fn new_texture_pool(most: usize) -> Self {
        Self::new_with_ownership(most, true)
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// Like `take`, but an allocation error must not permit a standalone retry.
    /// Keep that error while growth is paused; already allocated ranges remain usable.
    #[cfg(test)]
    fn take_fallible(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        make: impl FnMut() -> windows::core::Result<Option<B>>,
    ) -> windows::core::Result<Option<(Piece, B, bool)>> {
        self.take_fallible_sized(len, align, now, BLOCK, make)
    }

    fn take_fallible_sized(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        capacity: u64,
        mut make: impl FnMut() -> windows::core::Result<Option<B>>,
    ) -> windows::core::Result<Option<(Piece, B, bool)>> {
        // Match take's Ripe::ALL size limit. These requests never use the pool.
        if len == 0 || len > BLOCK / 2 {
            return Ok(None);
        }
        let mut growth_error = self.growth_error;
        let allocation = self.take_staging_sized(
            len,
            align,
            now,
            reuse_policy::reuse_before_trim(),
            capacity,
            || {
                // Only a real growth attempt can clear an earlier failure.
                growth_error = None;
                match make() {
                    Ok(memory) => memory,
                    Err(error) => {
                        growth_error = Some(error.code());
                        None
                    }
                }
            },
        );
        self.growth_error = growth_error;
        match allocation {
            Some(allocation) => Ok(Some(allocation)),
            None => match growth_error {
                Some(code) => Err(windows::core::Error::from_hresult(code)),
                None => Ok(None),
            },
        }
    }

    /// Charge a reuse-only pass only for allocations that actually succeed.
    /// A failed fragmented request must leave quota for a smaller fitting one.
    #[cfg(test)]
    fn take_staging(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        make: impl FnMut() -> windows::core::Result<Option<B>>,
    ) -> windows::core::Result<Option<(Piece, B, bool)>> {
        self.take_staging_with_capacity(len, align, now, BLOCK, make)
    }

    fn take_staging_with_capacity(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        capacity: u64,
        make: impl FnMut() -> windows::core::Result<Option<B>>,
    ) -> windows::core::Result<Option<(Piece, B, bool)>> {
        if !crate::residency::claim_staging_reuse(len) {
            return Ok(None);
        }
        let allocation = self.take_fallible_sized(len, align, now, capacity, make);
        if !matches!(&allocation, Ok(Some(_))) {
            crate::residency::refund_staging_reuse(len);
        }
        allocation
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return None;
        }
        self.rested(now);
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // Pick the oldest fitting unripe block without allocating or sorting.
            // Ripe blocks were already tried above under the same pool lock.
            found = self.take_oldest_unripe(len, align, ripe);
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!(
                        "textures cut from blocks made while lists ran that still run: {n}"
                    );
                }
            }
            if !self.has_empty_blocks(ripe.ahead)
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        self.finish_piece(i, start, len)
    }

    fn finish_piece(&mut self, i: usize, start: u64, len: u64) -> Option<(Piece, B, bool)> {
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        let allocation = if self.ownership.is_some() {
            self.next_allocation = self
                .next_allocation
                .checked_add(1)
                .expect("pool allocation generation exhausted");
            self.next_allocation
        } else {
            0
        };
        let piece = Piece {
            block: i,
            generation: block.generation,
            allocation,
            start,
            len,
        };
        let memory = block.memory.clone();
        if let Some(owners) = &mut self.ownership {
            assert!(
                owners
                    .insert(
                        allocation,
                        RangeOwner {
                            piece,
                            state: ReturnState::Held,
                            gpu_va: None
                        }
                    )
                    .is_none()
            );
        }
        // Indexed placement classifies before publishing the range delta.
        if self.global_index.is_none() {
            self.mark_affinity(i, len);
        }
        Some((piece, memory, again))
    }

    fn take_oldest_unripe(&mut self, len: u64, align: u64, ripe: Ripe) -> Option<(usize, u64)> {
        let mut best: Option<((u64, usize), (u64, u64, u64))> = None;
        for (i, b) in self.blocks.iter().enumerate() {
            let Some(b) = b else { continue };
            let order = (b.made, i);
            if ripe.is(b) || best.as_ref().is_some_and(|(key, _)| *key <= order) {
                continue;
            }
            if let Some(fit) = b.free.fit(len, align) {
                best = Some((order, fit));
            }
        }
        let ((_, i), (start, size, at)) = best?;
        Some((i, self.blocks[i].as_mut()?.free.cut(start, size, at, len)))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.retry_growth_at = now.saturating_add(500);
        }
        block
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        self.add_sized(memory, made, BLOCK)
    }

    fn add_sized(&mut self, memory: B, made: u64, capacity: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("pool generation overflow");
        self.capacity_bytes += capacity;
        self.active_blocks += 1;
        self.blocks[i] = Some(Block {
            memory,
            capacity,
            generation: self.next_generation,
            free: Ranges::new(capacity),
            affinity: None,
            used_to: 0,
            made,
            since: crate::host::now_ms(),
        });
        self.sync_global(i);
        i
    }

    // Prewarming needs a threshold, not a census of every resident block.
    fn has_empty_blocks(&self, needed: usize) -> bool {
        self.blocks
            .iter()
            .flatten()
            .filter(|b| b.free.whole(b.capacity))
            .take(needed)
            .count()
            == needed
    }

    fn capacity(&self) -> u64 {
        self.capacity_bytes
    }

    fn blocks(&self) -> usize {
        self.active_blocks
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(
    ID3D12Resource,
    *mut u8,
    Option<std::sync::Arc<crate::native_memory::Owner>>,
    u64,
);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_texture_pool(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);
static NATIVE_REUSED: AtomicU64 = AtomicU64::new(0);
pub(crate) fn native_reused() -> u64 {
    NATIVE_REUSED.load(Ordering::Relaxed)
}

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    let pool = lock(&TEXTURES);
    if crate::resource::pc_native_profile::enabled() {
        // Cooling/fenced pieces are not available capacity. Do not subtract
        // them from DXGI usage when deciding whether to admit more textures.
        pool.blocks.iter().flatten().map(|b| b.free.bytes()).sum()
    } else {
        pool.capacity().saturating_sub(HELD.load(Ordering::Relaxed))
    }
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [
        lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20),
        (lock(&STAGING).capacity() >> 20),
    ]
}

/// Actual pooled capacity, partitioned into free, cooling and held bytes.
pub(crate) fn staging_capacity() -> [u64; 6] {
    let pool = lock(&STAGING);
    let capacity = pool.capacity();
    let free: u64 = pool.blocks.iter().flatten().map(|b| b.free.bytes()).sum();
    let timed: u64 = pool.resting.iter().map(|(_, _, p)| p.len).sum();
    let fenced = pool.fenced.bytes();
    let cooling = timed + fenced;
    [
        capacity,
        free,
        cooling,
        capacity.saturating_sub(free).saturating_sub(cooling),
        timed,
        fenced,
    ]
}

mod staging_piece;
pub(crate) use staging_piece::{
    StagingPiece, ahead_fence_reuse_enabled, ahead_fenced_returns, exact_staging_returns,
    exact_staging_reuse_enabled, fence_reuse_enabled, graphics_fenced_returns,
    mixed_staging_reuse_enabled, staging_attribution_stats, staging_fault_context,
    staging_ownership_stats, staging_ownership_validation, staging_return_bytes, staging_returns,
    staging_timed_bits,
};

// The cap only constrains speculative growth; mandatory allocations and
// large standalone textures retain their original admission rules.
static SPEC_POOL_DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SPEC_POOL_TRIMMED: AtomicU64 = AtomicU64::new(0);
static SOFT_TRIM_LAST: AtomicU64 = AtomicU64::new(0);
static SOFT_TRIM_SWEEPS: AtomicU64 = AtomicU64::new(0);
fn trim_due(last: u64, now: u64, interval: u64) -> bool {
    last == 0 || now.saturating_sub(last) >= interval
}
fn soft_trim_interval() -> u64 {
    static INTERVAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *INTERVAL.get_or_init(|| {
        std::env::var("SCARLETT_STAGING_TRIM_INTERVAL_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
            .min(10000)
    })
}
pub(crate) fn staging_trim_sweeps() -> u64 {
    SOFT_TRIM_SWEEPS.load(Ordering::Relaxed)
}
#[test]
fn soft_trim_interval_preserves_first_sweep() {
    assert!(trim_due(0, 1, 500));
    assert!(!trim_due(100, 599, 500));
    assert!(trim_due(100, 600, 500));
    assert!(trim_due(100, 100, 0));
}
static SPEC_POOL_GROWN: AtomicU64 = AtomicU64::new(0);
static REQUIRED_POOL_GROWN: AtomicU64 = AtomicU64::new(0);
pub(crate) fn staging_growth() -> [u64; 3] {
    [
        SPEC_POOL_GROWN.load(Ordering::Relaxed),
        REQUIRED_POOL_GROWN.load(Ordering::Relaxed),
        SPEC_POOL_TRIMMED.load(Ordering::Relaxed),
    ]
}
fn speculative_pool_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("SCARLETT_SPEC_STAGING_POOL_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .and_then(|m| m.checked_mul(1 << 20))
            .filter(|&b| b >= BLOCK)
    })
}
#[cfg(test)]
fn speculative_pool_growth_fits(blocks: u64, limit: u64) -> bool {
    blocks
        .checked_mul(BLOCK)
        .is_some_and(|capacity| block_size::growth_fits(capacity, BLOCK, limit))
}
#[cfg(test)]
#[test]
fn soft_trim_keeps_occupied_blocks() {
    let mut pool = Pool::<u64>::new(8);
    let used = pool.add(1, 0);
    pool.blocks[used]
        .as_mut()
        .unwrap()
        .free
        .take(512, 512)
        .unwrap();
    pool.add(2, 0);
    pool.add(3, 0);
    assert_eq!(pool.trim_above_capacity(BLOCK), 2 * BLOCK);
    assert_eq!(pool.blocks(), 1);
    assert_eq!(pool.blocks[used].as_ref().unwrap().memory, 1);
    assert_eq!(pool.trim_above_capacity(0), 0);
}
#[cfg(test)]
#[test]
fn speculative_pool_cap_bounds_new_blocks() {
    assert!(speculative_pool_growth_fits(7, 512 << 20));
    assert!(!speculative_pool_growth_fits(8, 512 << 20));
    assert!(!speculative_pool_growth_fits(u64::MAX, u64::MAX));
    assert!(!speculative_pool_growth_fits(0, BLOCK - 1));
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `Ok(None)`: not pooled; an error defers the upload.
pub(crate) fn staging(
    host: &crate::host::Host,
    bytes: u64,
) -> windows::core::Result<Option<(StagingPiece, ID3D12Resource, u64, *mut u8)>> {
    let _profile = crate::slow_profile::scope("staging", "pool::staging", bytes, "bytes");
    if !on() {
        return Ok(None);
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    // A reuse-funded pass cannot let one large texture exceed its slice.
    // Failure leaves the texture due; the scoped fresh-allocation gates also
    // prevent the caller's standalone path from growing memory.
    let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
    let limit = speculative_pool_limit();
    let mut pool = {
        let _wait = crate::slow_profile::scope("lock_wait", "STAGING::lock", bytes, "bytes");
        lock(&STAGING)
    };
    let hold = crate::slow_profile::scope("lock_hold", "STAGING::lock", bytes, "bytes");
    let tick = now();
    static TRIM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let trim = limit.is_some()
        && *TRIM.get_or_init(|| {
            std::env::var_os("SCARLETT_STAGING_SOFT_TRIM").is_some_and(|v| v == "1")
        });
    if trim && !reuse_policy::reuse_before_trim() {
        pool.rested(tick);
    }
    let workload = growth_controller::enabled() && reuse_policy::reuse_before_trim();
    let capacity = pool.capacity();
    let growth = if workload {
        let pressure = crate::residency::pressured()
            || crate::residency::commit_tight()
            || crate::residency::shared_tight();
        pool.growth_controller.choose(
            bytes,
            tick,
            pressure,
            if speculative {
                limit.map(|n| n.saturating_sub(capacity))
            } else {
                None
            },
        )
    } else {
        block_size::growth_size(
            bytes,
            block_size::adaptive_enabled() && reuse_policy::reuse_before_trim(),
        )
    };
    let mut created = false;
    let at_cap =
        speculative && limit.is_some_and(|limit| !block_size::growth_fits(capacity, growth, limit));
    let saved_growth = (pool.retry_growth_at, pool.growth_error);
    pool.affinity = (lifetime::enabled() && reuse_policy::reuse_before_trim())
        .then(|| lifetime::Class::from_speculative(speculative));
    let allocation = pool.take_staging_with_capacity(bytes, 512, tick, growth, || {
        if at_cap {
            return Ok(None);
        }
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        if speculative && !crate::residency::allow_speculative_allocation(growth) {
            return Ok(None);
        }
        let Some(_credit) = crate::residency::reserve_fresh_staging(host, growth, speculative)
        else {
            return Ok(None);
        };
        let _growth =
            crate::slow_profile::scope("staging", "staging::create_upload_block", growth, "bytes");
        let (buffer, data, owner) = match crate::native_memory::create(&host.device, growth) {
            Some(Ok((buffer, data, owner))) => {
                crate::host::MADE[0].fetch_add(1, Ordering::Relaxed);
                crate::host::MADE[1].fetch_add(growth, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::book::made(&buffer, || "native upload block".into());
                (buffer, data, Some(owner))
            }
            Some(Err(e)) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, "NativeGpuMemory staging allocation failed");
                return Err(e);
            }
            None => {
                let Some((buffer, data)) = host.upload_buffer(growth) else {
                    return Ok(None);
                };
                (buffer, data, None)
            }
        };
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        if speculative {
            SPEC_POOL_GROWN.fetch_add(growth, Ordering::Relaxed);
        } else {
            REQUIRED_POOL_GROWN.fetch_add(growth, Ordering::Relaxed);
        }
        created = true;
        // Cache once per block, before any device-loss diagnostic.
        let gpu_va = if attribution::enabled() {
            unsafe { buffer.GetGPUVirtualAddress() }
        } else {
            0
        };
        Ok(Some(Upload(buffer, data, owner, gpu_va)))
    });
    if let Ok(Some((piece, memory, _))) = &allocation
        && attribution::enabled()
        && !memory
            .3
            .checked_add(piece.start)
            .is_some_and(|base| memory.3 != 0 && pool.bind_gpu_va(*piece, base))
    {
        tracing::error!(
            ?piece,
            block_va = memory.3,
            "staging GPU VA registration rejected"
        );
    }
    pool.affinity = None;
    if workload && created {
        pool.growth_controller.grew(tick, growth);
    }
    if at_cap {
        (pool.retry_growth_at, pool.growth_error) = saved_growth;
    }
    // Reuse first; trim only remaining fully free blocks. Optional
    // cadence avoids repeatedly destroying blocks during a burst.
    if trim
        && pool.capacity() > limit.unwrap()
        && trim_due(
            SOFT_TRIM_LAST.load(Ordering::Relaxed),
            tick,
            soft_trim_interval(),
        )
    {
        SOFT_TRIM_LAST.store(tick.max(1), Ordering::Relaxed);
        SOFT_TRIM_SWEEPS.fetch_add(1, Ordering::Relaxed);
        let released = pool.trim_above_capacity(limit.unwrap());
        SPEC_POOL_TRIMMED.fetch_add(released, Ordering::Relaxed);
    }
    drop(pool);
    drop(hold);
    let Some((piece, memory, again)) = allocation? else {
        // Do not bypass the speculative pool cap by creating a standalone
        // buffer for an otherwise pool-eligible texture.
        if at_cap && bytes != 0 && bytes <= BLOCK / 2 {
            let n = SPEC_POOL_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(target:"scarlett_gpu::texture_profile",deferrals=n,bytes,
                    "speculative staging pool capacity deferred");
            }
            return Err(windows::core::Error::from_hresult(HRESULT(
                0x8000000a_u32 as i32,
            )));
        }
        return Ok(None);
    };
    let owned = StagingPiece::new(piece, memory.2.clone(), speculative);
    if again && memory.2.is_some() {
        NATIVE_REUSED.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again || memory.2.is_some() {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Ok(Some((owned, memory.0, piece.start, data)))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([
    query as *const (),
    add_ref as *const (),
    release as *const (),
]);

unsafe extern "system" fn query(
    this: *mut c_void,
    iid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe {
        (*this.cast::<Reclaim>())
            .references
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>())
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            // The final COM release is necessary but not a time-based proof
            // of GPU completion. Keep the existing cooldown in addition to
            // the completed submission frontier. Known direct/compute/copy
            // owners are independently retained by their actual fences.
            let frontier = crate::resource::pc_native_profile::enabled()
                .then(|| crate::host::submissions().0);
            lock(&TEXTURES).give_after(gone.piece, now(), frontier);
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .rev()
        .take_while(|r| r.1 >= since)
        .any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    while recent.front().is_some_and(|r| r.1 + 1000 < now) {
        recent.pop_front();
    }
    recent.push_back((texture.as_raw() as usize, now));
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most): 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    // The legacy pool has no render-target lifetime/activation proofs.
    if crate::rt_alias::reject_legacy_pool(d.Flags.0 as u32) {
        return None;
    }
    d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = lock(&TEXTURES).take_ripe(
        info.SizeInBytes,
        info.Alignment.max(1),
        now(),
        Ripe::now(),
        || {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, "no block of texture memory");
            }
            if let Some(h) = &heap
                && let Err(e) =
                    crate::host::resident_local(device, h).and_then(|()| crate::host::mapped(device))
            {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, "a block of texture memory is not resident");
                return None;
            }
            heap
        },
    )?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result =
        unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    match (result, made) {
        (Ok(()), Some(made)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::book::made(&made, || "a texture in a block".into());
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES)
                        .blocks
                        .get(piece.block)
                        .and_then(Option::as_ref)
                        .map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some(made)
        }
        _ => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests;
