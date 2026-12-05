//! Immutable guest mappings and copy-on-write native descriptor publication.
use super::*;
use std::collections::BTreeSet;
use std::sync::Arc;
mod dirty;
use dirty::DirtyNodes;
mod arena;
mod snapshot;
use arena::*;

pub(super) struct GuestResidency {
    slots: virtual_slots::VirtualSlots,
    cached: Option<Arc<GuestMapping>>,
    /// Guest descriptors that could not be materialized. Their current
    /// mapping is invalidated to null while retry remains pending.
    failed: BTreeSet<u32>,
    /// Invalidation failed, so no new GPU mapping may expose this heap.
    blocked: BTreeSet<u32>,
    allocation_failures: u64,
    retry_gate: RetryGate,
    budget: Arc<SnapshotBudget>,
    arena: Option<Arc<MappingArena>>,
    null_page: Option<Arc<MappingPage>>,
    null_middle: Option<Arc<MappingMiddle>>,
    pages: Vec<Option<Arc<MappingPage>>>,
    middles: Vec<Option<Arc<MappingMiddle>>>,
    dirty_pages: DirtyNodes,
    dirty_middles: DirtyNodes,
}

/// A permanently unrepresentable record used to trigger a full failed-set
/// traversal on every bind (including all padded mesh-indirect tiles).
/// Fresh records are still attempted immediately by mirror. Coalesce only
/// repeat repair passes; never publish an invalid map or block retirement.
#[derive(Default)]
struct RetryGate {
    active: bool,
    completed: Option<std::time::Instant>,
    failed: usize,
    free: u32,
}
impl RetryGate {
    fn begin(&mut self, now: std::time::Instant, failed: usize, blocked: bool, free: u32) -> bool {
        if self.active || failed == 0 || (!blocked && free == 0) { return false; }
        let capacity_recovered = self.free == 0 && free != 0;
        if !capacity_recovered && failed == self.failed
            && self.completed.is_some_and(|last| now.saturating_duration_since(last) < std::time::Duration::from_millis(16))
        { return false; }
        self.active = true;
        true
    }
    fn finish(&mut self, now: std::time::Instant, failed: usize, free: u32) {
        self.active=false; self.completed=Some(now); self.failed=failed; self.free=free;
    }
}

pub(super) struct RetryRound<'a>(&'a Mutex<GuestResidency>);
impl Drop for RetryRound<'_> {
    fn drop(&mut self) {
        let mut state=self.0.lock().unwrap_or_else(|e|e.into_inner());
        let failed=state.failed.len();
        let free=state.slots.free_count();
        state.retry_gate.finish(std::time::Instant::now(),failed,free);
    }
}

#[cfg(test)]
#[test]
fn retry_gate_coalesces_repeated_binds_without_losing_capacity_recovery() {
    use std::time::{Instant,Duration};
    let now=Instant::now();
    let mut gate=RetryGate::default();
    assert!(gate.begin(now,772,false,100));
    assert!(!gate.begin(now,772,false,100));
    gate.finish(now,772,100);
    for _ in 0..65536 { assert!(!gate.begin(now,772,false,100)); }
    assert!(gate.begin(now+Duration::from_millis(16),772,false,100));
    gate.finish(now,772,0);
    assert!(!gate.begin(now,772,false,0));
    assert!(gate.begin(now,772,false,1));
    gate.finish(now,772,1);
    assert!(gate.begin(now,773,false,1));
    gate.finish(now,0,1);
    assert!(!gate.begin(now,0,false,1));
}

impl GuestResidency {
    pub(super) fn new(count: u32, capacity: u32, null: u32) -> Option<Self> {
        match virtual_slots::VirtualSlots::new(count, capacity, null) {
            Ok(slots) => Some(Self {
                slots,
                cached: None,
                failed: BTreeSet::new(),
                blocked: BTreeSet::new(),
                allocation_failures: 0,
                retry_gate: RetryGate::default(),
                budget: Arc::new(SnapshotBudget::default()),
                arena: None,
                null_page: None,
                null_middle: None,
                pages: vec![None; (count / PAGE_WORDS + 1) as usize],
                middles: vec![None; (count / (PAGE_WORDS * MIDDLE_WORDS) + 1) as usize],
                dirty_pages: DirtyNodes::all((count / PAGE_WORDS + 1) as usize),
                dirty_middles: DirtyNodes::all((count / (PAGE_WORDS * MIDDLE_WORDS) + 1) as usize),
            }),
            Err(error) => {
                tracing::warn!(%error, "invalid virtual descriptor layout");
                None
            }
        }
    }
}

/// Held by every recording that binds this exact immutable version, until
/// reset after GPU completion. Replayed command lists retain the same map.
/// The heap cache also retains the latest version for unchanged draws.
pub(crate) struct GuestMapping {
    pub(crate) gpu: u64,
    pub(crate) heap_id: u64,
    pub(crate) epoch: u64,
    _directory: ArenaBlock,
    _heap: ID3D12DescriptorHeap,
    _strides: Option<ID3D12Resource>,
    _middles: Vec<Arc<MappingMiddle>>,
    _budget: SnapshotBytes,
}

impl HostHeap {
    /// Retire the resident slot keeper before the allocator exposes that
    /// physical index again. The closure has a weak reference to the keeper
    /// array, never a cycle to HostHeap or to its immutable mapping cache.
    /// Existing conservative native-resource retirement remains in force.
    pub(super) fn install_resident_retirement(&mut self) -> bool {
        let Some(state) = self.residency.as_mut() else {
            return false;
        };
        let state = state.get_mut().unwrap_or_else(|e| e.into_inner());
        let keepers = Arc::downgrade(&self.kept);
        let heap_id = self.id;
        state.slots.install_retirement(move |index| {
            let Some(keepers) = keepers.upgrade() else {
                return;
            };
            let Some(slot) = keepers.get(index as usize) else {
                return;
            };
            // No publication may reuse this index until this callback ends.
            let previous = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(previous) = previous {
                crate::rt_alias::generations::publish(heap_id, index, None, None, false);
                crate::rt_alias::runtime::descriptor_slot(heap_id, index, None);
                // Keep the existing safety lag/queue coverage for other
                // consumers. Clearing the resident keeper is not a claim
                // that the COM object is immediately destroyed.
                crate::host::retire_resource(previous);
            }
        })
    }

    pub(crate) fn is_virtualized(&self) -> bool {
        self.residency.is_some()
    }

    /// Write only into a fresh native slot, and publish its guest mapping
    /// after the descriptor, resource owner and stride word are complete.
    /// Guest callers serialize a given index under its `Made` lock.
    pub(super) fn publish_guest(
        &self,
        index: u32,
        stride: u32,
        write: impl FnOnce(u32) -> Option<Option<ID3D12Resource>>,
    ) -> bool {
        if index >= self.count {
            return false;
        }
        let lease = if let Some(residency) = &self.residency {
            let mut state = residency.lock().unwrap_or_else(|e| e.into_inner());
            let Some(lease) = state.slots.reserve() else {
                let mapped_before = state.slots.mapped_count();
                let first = mark_guest_failed(&mut state, index);
                if first {
                    state.allocation_failures = state.allocation_failures.saturating_add(1);
                }
                if first && state.allocation_failures.is_power_of_two() {
                    let capacity = state.slots.capacity();
                    let free = state.slots.free_count();
                    let leased = capacity.saturating_sub(free);
                    tracing::warn!(
                        guest = index,
                        allocation_failures = state.allocation_failures,
                        capacity,
                        mapped = state.slots.mapped_count(),
                        mapped_before,
                        free,
                        leased,
                        retired_pins = leased.saturating_sub(state.slots.mapped_count()),
                        failed = state.failed.len(),
                        blocked = state.blocked.len(),
                        "guest descriptor residency exhausted; descriptor mapped to null pending retry"
                    );
                }
                return false;
            };
            Some(lease)
        } else {
            None
        };
        let physical = lease.as_ref().map_or(index, |lease| lease.index());
        // This is a fresh physical slot, unreachable by all old snapshots.
        self.write_extent(physical, [0; 2]);
        let Some(resource) = write(physical) else {
            if let Some(residency) = &self.residency {
                let mut state = residency.lock().unwrap_or_else(|e| e.into_inner());
                mark_guest_failed(&mut state, index);
            }
            return false;
        };
        self.write_stride(physical, stride);
        self.keep(physical, resource);
        if let (Some(residency), Some(lease)) = (&self.residency, lease) {
            let mut state = residency.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(error) = state.slots.publish(index, lease) {
                mark_guest_failed(&mut state, index);
                tracing::warn!(
                    %error,
                    guest = index,
                    "guest descriptor publication refused; mapping invalidated"
                );
                return false;
            }
            invalidate_cached_guest(&mut state, index);
            state.failed.remove(&index);
            state.blocked.remove(&index);
        }
        true
    }

    /// Invalidating a virtual descriptor changes only future maps. Never
    /// overwrite a descriptor that an older GPU snapshot may still read.
    pub(super) fn clear_guest(&self, index: u32) {
        if index >= self.count {
            return;
        }
        if let Some(residency) = &self.residency {
            let mut state = residency.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.slots.epoch();
            match state.slots.invalidate(index) {
                Ok(()) => {
                    if state.slots.epoch() != before {
                        invalidate_cached_guest(&mut state, index);
                    }
                    state.failed.remove(&index);
                    state.blocked.remove(&index);
                }
                Err(error) => {
                    state.failed.insert(index);
                    state.blocked.insert(index);
                    tracing::warn!(%error, guest = index, "guest descriptor invalidation refused");
                }
            }
        } else {
            self.make_null(index);
        }
    }

    pub(super) fn kept_guest(&self, index: u32) -> Option<ID3D12Resource> {
        if index >= self.count {
            return None;
        }
        if let Some(residency) = &self.residency {
            let lease = residency
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .slots
                .current(index)?;
            // The lease pins the slot through this resource-owner lookup.
            self.kept_in(lease.index())
        } else {
            self.kept_in(index)
        }
    }

    /// Every allocation failure already invalidated its current mapping. Retrying
    /// that whole set cannot publish anything until at least one lease retires.
    /// A blocked invalidation still gets a chance to clear its guest record.
    pub(super) fn begin_guest_retry(&self) -> Option<RetryRound<'_>> {
        let residency=self.residency.as_ref()?;
        let mut state=residency.lock().unwrap_or_else(|e|e.into_inner());
        let failed=state.failed.len();
        let blocked=!state.blocked.is_empty();
        let free=state.slots.free_count();
        if !state.retry_gate.begin(std::time::Instant::now(),failed,blocked,free) { return None; }
        drop(state);
        Some(RetryRound(residency))
    }

    pub(super) fn guest_retry_ready(&self) -> bool {
        self.residency.as_ref().is_some_and(|residency| {
            let state = residency.lock().unwrap_or_else(|e| e.into_inner());
            !state.failed.is_empty() && (!state.blocked.is_empty() || state.slots.free_count() != 0)
        })
    }

    pub(crate) fn failed_guest_indices(&self) -> Vec<u32> {
        self.residency
            .as_ref()
            .map(|residency| {
                residency
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .failed
                    .iter()
                    .copied()
                    .collect()
            })
            .unwrap_or_default()
    }

    pub(super) fn guest_failed(&self, index: u32) -> bool {
        self.residency.as_ref().is_some_and(|residency| {
            residency
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .failed
                .contains(&index)
        })
    }
}

const PAGE_WORDS: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_PAGE_ENTRIES;
const PAGE_BYTES: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_PAGE_BYTES;
const MIDDLE_WORDS: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_MIDDLE_ENTRIES;
const BLOCK_BYTES: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_MIDDLE_BYTES;
const ROOT_BYTES: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_ROOT_BYTES;
const ROOT_HEADER_WORDS: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS;
const ARENA_BYTES: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_ARENA_BYTES;
const DIRECTORY_END: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_DIRECTORY_BYTES;
const RELATIVE_LIMIT: u32 = scarlett_shader::emit::GUEST_VIEW_MAPPING_DATA_END;

fn invalidate_cached_guest(state: &mut GuestResidency, index: u32) {
    state.cached = None;
    let page = (index / PAGE_WORDS) as usize;
    let middle = (index / (PAGE_WORDS * MIDDLE_WORDS)) as usize;
    if let Some(entry) = state.pages.get_mut(page) {
        *entry = None;
        state.dirty_pages.mark(page);
    }
    if let Some(entry) = state.middles.get_mut(middle) {
        *entry = None;
        state.dirty_middles.mark(middle);
    }
}

/// Keep old snapshots immutable, but make new snapshots resolve a failed
/// guest to the null slot. If even invalidation cannot advance the map epoch,
/// block the heap rather than expose the stale descriptor.
fn mark_guest_failed(state: &mut GuestResidency, index: u32) -> bool {
    let first = state.failed.insert(index);
    let before = state.slots.epoch();
    match state.slots.invalidate(index) {
        Ok(()) => {
            if state.slots.epoch() != before {
                invalidate_cached_guest(state, index);
            }
            state.blocked.remove(&index);
        }
        Err(error) => {
            state.blocked.insert(index);
            tracing::warn!(
                %error,
                guest = index,
                "failed guest descriptor could not be invalidated; bindless heap remains blocked"
            );
        }
    }
    first
}

fn warn_snapshot_pressure(heap_id: u64, state: &GuestResidency, reason: &'static str) {
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if refused.is_power_of_two() {
        let (root_live, root_capacity, mapping_blocks_live, mapping_blocks_capacity) = state
            .arena
            .as_ref()
            .map_or((0, 0, 0, 0), |arena| arena.occupancy());
        tracing::warn!(
            heap_id,
            refused,
            reason,
            root_live,
            root_capacity,
            mapping_blocks_live,
            mapping_blocks_capacity,
            snapshot_bytes = state.budget.used.load(Ordering::Acquire),
            snapshot_limit = state.budget.limit,
            mapped_guests = state.slots.mapped_count(),
            resident_leases = state.slots.capacity() - state.slots.free_count(),
            "guest mapping arena exhausted; binding refused until recordings retire"
        );
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn invalidation_requeues_only_the_affected_nodes() {
        let mut state = GuestResidency::new(1_245_184, 8, 9).unwrap();
        while let Some(i) = state.dirty_pages.first() {
            state.dirty_pages.clear(i);
        }
        while let Some(i) = state.dirty_middles.first() {
            state.dirty_middles.clear(i);
        }
        let index = 1_245_183;
        for _ in 0..5 {
            invalidate_cached_guest(&mut state, index);
        }
        let page = (index / PAGE_WORDS) as usize;
        let middle = (index / (PAGE_WORDS * MIDDLE_WORDS)) as usize;
        assert_eq!(state.dirty_pages.first(), Some(page));
        assert_eq!(state.dirty_middles.first(), Some(middle));
        state.dirty_pages.clear(page);
        state.dirty_middles.clear(middle);
        assert_eq!(state.dirty_pages.first(), None);
        assert_eq!(state.dirty_middles.first(), None);
        invalidate_cached_guest(&mut state, 0);
        assert_eq!(state.dirty_pages.first(), Some(0));
        assert_eq!(state.dirty_middles.first(), Some(0));
    }

    #[test]
    fn failed_guest_descriptor_maps_to_null_while_old_snapshots_keep_their_leases() {
        let mut state = GuestResidency::new(3, 2, 9).unwrap();
        let lease_a = state.slots.reserve().unwrap();
        let physical_a = lease_a.index();
        state.slots.publish(0, lease_a).unwrap();
        let lease_b = state.slots.reserve().unwrap();
        let physical_b = lease_b.index();
        state.slots.publish(1, lease_b).unwrap();

        let old = state.slots.snapshot();
        assert_eq!(old.resolve(0), physical_a);
        assert_eq!(old.resolve(1), physical_b);
        assert!(
            state.slots.reserve().is_none(),
            "both current descriptors fill the resident pool"
        );
        assert!(mark_guest_failed(&mut state, 0));
        assert!(state.slots.current(0).is_none());
        assert!(state.blocked.is_empty());
        assert_eq!(state.failed.iter().copied().collect::<Vec<_>>(), vec![0]);

        let degraded = state.slots.snapshot();
        assert_eq!(degraded.resolve(0), 9, "new maps must use the null slot");
        assert_eq!(degraded.resolve(1), physical_b);
        assert_eq!(old.resolve(0), physical_a, "old snapshots stay immutable");
        assert!(
            state.slots.reserve().is_none(),
            "old snapshot pins failed lease"
        );

        drop(old);
        assert_eq!(state.slots.free_count(), 1);
        let retry = state.slots.reserve().unwrap();
        let retry_slot = retry.index();
        state.slots.publish(0, retry).unwrap();
        state.failed.remove(&0);
        state.blocked.remove(&0);
        let recovered = state.slots.snapshot();
        assert_eq!(recovered.resolve(0), retry_slot);
        assert_eq!(recovered.resolve(1), physical_b);
    }

    #[test]
    fn arena_pools_never_overlap_or_cross_the_checked_shader_range() {
        for count in [1, 1_245_184, virtual_slots::MAX_GUEST_DESCRIPTORS] {
            let size = ROOT_BYTES;
            let words = count / (PAGE_WORDS * MIDDLE_WORDS) + 1 + ROOT_HEADER_WORDS;
            assert!(words * 4 <= size);
            let mut directories = BlockPool::new(0, DIRECTORY_END, size).unwrap();
            let mut pages = BlockPool::new(DIRECTORY_END, RELATIVE_LIMIT, BLOCK_BYTES).unwrap();
            assert_eq!(directories.capacity(), 16_384);
            let mut last_directory = 0;
            while let Some(offset) = directories.take() {
                assert!(offset + size <= DIRECTORY_END);
                last_directory = offset;
            }
            assert!(directories.take().is_none());
            assert_eq!(directories.live(), directories.capacity());
            while let Some(offset) = pages.take() {
                assert!(offset >= DIRECTORY_END && offset + BLOCK_BYTES <= RELATIVE_LIMIT);
                let relative = offset - last_directory;
                assert!(relative <= RELATIVE_LIMIT - BLOCK_BYTES);
                assert!(last_directory + RELATIVE_LIMIT <= ARENA_BYTES);
                assert!(relative.is_multiple_of(4));
            }
            assert!(pages.take().is_none());
            assert_eq!(pages.live(), pages.capacity());
            directories.release(last_directory);
            assert_eq!(directories.live(), directories.capacity() - 1);
            assert_eq!(directories.take(), Some(last_directory));
            assert!(directories.take().is_none());
        }
        assert!(BlockPool::new(0, 4096, 0).is_none());
        assert!(BlockPool::new(u32::MAX - 3, u32::MAX, 4).is_none());
    }

    #[test]
    fn mapping_trees_retain_8192_draw_versions_and_release_them_on_reset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(heap) = HostHeap::new(false, 1_245_184) else {
            panic!("native view heap")
        };
        if !heap.is_virtualized() {
            return;
        }
        let host = host().expect("native host");
        let list = host.new_list().expect("recording owner");
        let mut snapshots = Vec::new();
        let mut physical = Vec::new();
        let changed_page = 1_245_183 / PAGE_WORDS;
        let changed_middle = (changed_page / MIDDLE_WORDS) as usize;
        for _ in 0..8192 {
            assert!(heap.publish_guest(1_245_183, 0, |physical| {
                heap.make_null(physical);
                Some(None)
            }));
            let snapshot = heap
                .guest_mapping()
                .expect("thousands of retained draws must fit the same fixed arena");
            let state = heap
                .residency
                .as_ref()
                .unwrap()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            physical.push(state.slots.current(1_245_183).unwrap().index());
            drop(state);
            if let Some(old) = snapshots.last() {
                let old: &std::sync::Weak<GuestMapping> = old;
                let old = old.upgrade().expect("recording pins every draw version");
                assert!(Arc::ptr_eq(&old._middles[0], &snapshot._middles[0]));
                assert!(!Arc::ptr_eq(
                    &old._middles[changed_middle],
                    &snapshot._middles[changed_middle]
                ));
                // A new middle shares every unchanged leaf, including
                // null leaves, without retaining its predecessor root.
                assert!(Arc::ptr_eq(
                    &old._middles[changed_middle]._pages[0],
                    &snapshot._middles[changed_middle]._pages[0]
                ));
            }
            list.keep_guest_mapping(&snapshot);
            snapshots.push(Arc::downgrade(&snapshot));
        }
        let state = heap
            .residency
            .as_ref()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert!(state.budget.used.load(Ordering::Acquire) < 90 << 20);
        assert_eq!(state.slots.free_count(), state.slots.capacity() - 8192);
        assert_eq!(
            state.arena.as_ref().unwrap().occupancy(),
            (8192, 16_384, 16_386, 57_344)
        );
        drop(state);

        // Inspect the actual immutable GPU words at widely separated old
        // roots, including the first one that ABI2 could no longer create.
        let resolve = |map: &GuestMapping, guest: u32| {
            let arena = &map._directory.arena;
            let word = |offset: u32| {
                assert!(offset < ARENA_BYTES && offset.is_multiple_of(4));
                // SAFETY: all roots remain held by the unreset recording.
                unsafe { *((arena.data + offset as usize) as *const u32) }
            };
            let root = map._directory.offset;
            let count = word(root);
            assert_eq!(word(root + 4), root);
            let index = guest.min(count);
            let middle = word(root + (ROOT_HEADER_WORDS + index / (PAGE_WORDS * MIDDLE_WORDS)) * 4);
            let page = word(middle + (index / PAGE_WORDS % MIDDLE_WORDS) * 4);
            word(page + (index % PAGE_WORDS) * 4)
        };
        for index in [0, 818, 819, 4095, 8191] {
            let snapshot = snapshots[index].upgrade().unwrap();
            assert_eq!(resolve(&snapshot, 1_245_183), physical[index]);
            assert_eq!(resolve(&snapshot, 1_245_184), heap.null_slot);
            assert_eq!(resolve(&snapshot, u32::MAX), heap.null_slot);
        }
        // No GPU commands were submitted. Close/reset uses the production
        // ownership path; the current cache alone survives that retirement.
        list.close();
        list.reset();
        assert!(
            snapshots[..8191]
                .iter()
                .all(|snapshot| snapshot.upgrade().is_none())
        );
        assert!(snapshots[8191].upgrade().is_some());
        let state = heap
            .residency
            .as_ref()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert_eq!(state.slots.free_count(), state.slots.capacity() - 1);
        assert_eq!(
            state.arena.as_ref().unwrap().occupancy(),
            (1, 16_384, 4, 57_344)
        );
        assert!(state.budget.used.load(Ordering::Acquire) < 65 << 20);
    }

    #[test]
    fn snapshot_budget_is_bounded_and_recovers_only_after_retirement() {
        let budget = Arc::new(SnapshotBudget {
            used: AtomicU64::new(0),
            limit: 100,
        });
        let a = budget.reserve(60).unwrap();
        let b = budget.reserve(40).unwrap();
        assert!(budget.reserve(1).is_none());
        assert!(budget.reserve(u64::MAX).is_none());
        assert_eq!(budget.used.load(Ordering::Acquire), 100);
        drop(a);
        let c = budget.reserve(60).unwrap();
        assert!(budget.reserve(1).is_none());
        drop(b);
        drop(c);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
        assert!(budget.reserve(101).is_none());
        assert!(budget.reserve(100).is_some());
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_resident_retirement_probe() -> Result<(), String> {
    use windows::core::Interface;
    let host = host().ok_or("native device")?;
    let mut heap = HostHeap::new(false, 3).ok_or("native view heap")?;
    // Use two resident slots so an old map demonstrably blocks reuse.
    heap.residency = Some(Mutex::new(
        GuestResidency::new(3, 2, heap.null_slot).ok_or("bounded resident pool")?,
    ));
    if !heap.install_resident_retirement() {
        return Err("resident retirement registration".into());
    }
    let (a, ap) = host.upload_buffer(4096).ok_or("first native resource")?;
    let (b, bp) = host
        .upload_buffer(4096)
        .ok_or("replacement native resource")?;
    const A: u32 = 0x1357_9bdf;
    const B: u32 = 0x2468_ace0;
    if ap.is_null() || bp.is_null() {
        return Err("resident upload mapping".into());
    }
    unsafe {
        ap.write_bytes(0, 4096);
        bp.write_bytes(0, 4096);
        ap.cast::<u32>().write(A);
        bp.cast::<u32>().write(B);
    }
    let publish = |guest, buffer: &ID3D12Resource| {
        heap.publish_guest(guest, 0, |slot| {
            heap.raw_at(slot, buffer, 0, 16)
                .then(|| Some(buffer.clone()))
        })
    };
    let current = |guest| {
        heap.residency
            .as_ref()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .current(guest)
            .map(|lease| lease.index())
    };
    let free = || {
        heap.residency
            .as_ref()
            .unwrap()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .free_count()
    };
    let owns = |slot, buffer: &ID3D12Resource| {
        heap.kept_in(slot)
            .is_some_and(|r| r.as_raw() == buffer.as_raw())
    };
    if !publish(0, &a) {
        return Err("initial resident publication".into());
    }
    let first = current(0).ok_or("initial resident slot")?;
    let old = heap.guest_mapping().ok_or("first immutable GPU map")?;
    let replay = old.clone();
    if !publish(0, &b) {
        return Err("replacement resident publication".into());
    }
    let second = current(0).ok_or("replacement resident slot")?;
    let new = heap.guest_mapping().ok_or("second immutable GPU map")?;
    if first == second
        || !owns(first, &a)
        || !owns(second, &b)
        || free() != 0
        || old.epoch >= new.epoch
    {
        return Err("old native keeper was replaced before map retirement".into());
    }
    // The production HostList owner pins the exact immutable mapping.
    // This diagnostic uses a private native queue to read the old and new
    // descriptors, and explicitly observes its fence before releasing it.
    // It does not claim coverage of arbitrary translated guest shaders.
    let mut recording = host.new_list().map_err(|e| e.to_string())?;
    recording.keep_guest_mapping(&old);
    drop(old);
    drop(replay);
    if free() != 0 || !owns(first, &a) {
        return Err("recording lost native keeper".into());
    }
    let device = &host.device;
    let code = crate::host::compile(
        r#"
ByteAddressBuffer old_view : register(t0);
ByteAddressBuffer new_view : register(t1);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), UAV(u0)")]
[numthreads(1,1,1)]
void main() { result.Store(0,old_view.Load(0)); result.Store(4,new_view.Load(0)); }
"#,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .map_err(|e| e.to_string())?;
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, &code) }.map_err(|e| e.to_string())?;
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState = {
        let p = unsafe { device.CreateComputePipelineState(&desc) };
        unsafe {
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
        }
        p.map_err(|e: windows::core::Error| e.to_string())?
    };
    let result = host.uav_buffer(256).ok_or("resident shader result")?;
    let readback = host.read_back_buffer(8).ok_or("resident readback")?;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .map_err(|e| e.to_string())?;
    let alloc: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &alloc, None) }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence =
        unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let first_handle = heap.gpu_handle(first).ok_or("old native handle")?;
    let second_handle = heap.gpu_handle(second).ok_or("new native handle")?;
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.ResourceBarrier(&[crate::host::transition(
            &result,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootDescriptorTable(0, first_handle);
        list.SetComputeRootDescriptorTable(1, second_handle);
        list.SetComputeRootUnorderedAccessView(2, result.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &result,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &result, 0, 8);
        list.Close().map_err(|e| e.to_string())?;
        let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() {
            std::process::abort();
        }
    }
    let began = std::time::Instant::now();
    loop {
        let v = unsafe { fence.GetCompletedValue() };
        if v == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        if v >= 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let observed = unsafe {
        readback
            .Map(0, None, Some(&mut ptr))
            .map_err(|e| e.to_string())?;
        if ptr.is_null() {
            return Err("null resident readback".into());
        }
        let words = [
            ptr.cast::<u32>().read_unaligned(),
            ptr.cast::<u32>().add(1).read_unaligned(),
        ];
        readback.Unmap(0, None);
        words
    };
    if observed != [A, B] {
        return Err(format!("native resident descriptor readback: {observed:?}"));
    }
    recording.close();
    recording.release_completed_guest_mappings();
    if free() != 1 || heap.kept_in(first).is_some() || !owns(second, &b) {
        return Err("completed mapping did not retire the exact native keeper".into());
    }
    if !publish(1, &a) || current(1) != Some(first) || !owns(first, &a) {
        return Err("retired resident slot not safely recycled".into());
    }
    heap.clear_guest(0);
    if !owns(second, &b) {
        return Err("current snapshot lost old keeper".into());
    }
    drop(new);
    if heap.kept_in(second).is_some() {
        return Err("invalidated map still retains native keeper".into());
    }
    println!(
        "PC_BINDLESS_RETIREMENT_PROBE PASS: old/new native descriptor GPU readback, fence, keeper cleared before reuse"
    );
    Ok(())
}
