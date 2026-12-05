//! Bounded mapping arena and snapshot ownership.
use super::*;
/// The final 4 MiB is a guard: even a corrupted block offset, clamped to
/// RELATIVE_LIMIT-BLOCK_BYTES, stays in this allocation from every root base.
pub(super) struct MappingArena {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    directory: std::sync::Mutex<BlockPool>,
    pages: std::sync::Mutex<BlockPool>,
    _budget: SnapshotBytes,
}
impl MappingArena {
    pub(super) fn new(null: u32, budget: &Arc<SnapshotBudget>) -> Option<Arc<Self>> {
        // Both pointer levels use the same block pool, and the complete
        // largest guest namespace (including its sentinel) fits one root.
        if PAGE_BYTES != BLOCK_BYTES
            || (virtual_slots::MAX_GUEST_DESCRIPTORS / (PAGE_WORDS * MIDDLE_WORDS)
                + 1
                + ROOT_HEADER_WORDS)
                * 4
                > ROOT_BYTES
        {
            return None;
        }
        let charge = budget.reserve(u64::from(ARENA_BYTES))?;
        let (buffer, data) = host()?.upload_buffer(u64::from(ARENA_BYTES))?;
        // Unused directory bytes and the guard area also have defined
        // contents if a corrupted header/offset reaches them.
        unsafe {
            std::slice::from_raw_parts_mut(data.cast::<u32>(), (ARENA_BYTES / 4) as usize)
                .fill(null)
        };
        Some(Arc::new(Self {
            buffer,
            data: data as usize,
            directory: std::sync::Mutex::new(BlockPool::new(0, DIRECTORY_END, ROOT_BYTES)?),
            pages: std::sync::Mutex::new(BlockPool::new(
                DIRECTORY_END,
                RELATIVE_LIMIT,
                BLOCK_BYTES,
            )?),
            _budget: charge,
        }))
    }
    pub(super) fn allocate(self: &Arc<Self>, directory: bool) -> Option<ArenaBlock> {
        let mut pool = if directory {
            &self.directory
        } else {
            &self.pages
        }
        .lock()
        .unwrap_or_else(|e| e.into_inner());
        let offset = pool.take()?;
        Some(ArenaBlock {
            arena: Arc::clone(self),
            offset,
            size: pool.unit,
            directory,
        })
    }
    pub(super) fn occupancy(&self) -> (u32, u32, u32, u32) {
        let directory = self.directory.lock().unwrap_or_else(|e| e.into_inner());
        let pages = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        (
            directory.live(),
            directory.capacity(),
            pages.live(),
            pages.capacity(),
        )
    }
}
pub(super) struct BlockPool {
    start: u32,
    end: u32,
    unit: u32,
    next: u32,
    returned: Vec<u32>,
}
impl BlockPool {
    pub(super) fn new(start: u32, end: u32, unit: u32) -> Option<Self> {
        if unit == 0 || !unit.is_multiple_of(4) || start.checked_add(unit)? > end {
            return None;
        }
        Some(Self {
            start,
            end,
            unit,
            next: start,
            returned: Vec::new(),
        })
    }
    pub(super) fn take(&mut self) -> Option<u32> {
        if let Some(offset) = self.returned.pop() {
            return Some(offset);
        }
        let end = self.next.checked_add(self.unit)?;
        if end > self.end {
            return None;
        }
        let offset = self.next;
        self.next = end;
        Some(offset)
    }
    pub(super) fn release(&mut self, offset: u32) {
        assert!(
            offset >= self.start
                && offset < self.next
                && (offset - self.start).is_multiple_of(self.unit)
        );
        self.returned.push(offset);
    }
    pub(super) fn capacity(&self) -> u32 {
        (self.end - self.start) / self.unit
    }
    pub(super) fn live(&self) -> u32 {
        (self.next - self.start) / self.unit - self.returned.len() as u32
    }
}
pub(super) struct ArenaBlock {
    pub(super) arena: Arc<MappingArena>,
    pub(super) offset: u32,
    size: u32,
    directory: bool,
}
impl ArenaBlock {
    /// A block is initialized exactly once before its Arc is published.
    pub(super) fn write(&mut self, words: &[u32]) -> Option<()> {
        let len = words.len().checked_mul(4)?;
        if len > self.size as usize
            || (self.offset as usize).checked_add(len)? > ARENA_BYTES as usize
        {
            return None;
        }
        // SAFETY: this exclusive block is inside the mapped arena and no
        // published directory/page aliases it until its final owner drops.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr(),
                (self.arena.data + self.offset as usize) as *mut u32,
                words.len(),
            )
        };
        Some(())
    }
}
impl Drop for ArenaBlock {
    fn drop(&mut self) {
        let pool = if self.directory {
            &self.arena.directory
        } else {
            &self.arena.pages
        };
        pool.lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(self.offset);
    }
}
pub(super) struct MappingPage {
    pub(super) block: ArenaBlock,
    pub(super) _leases: Vec<Arc<virtual_slots::Lease>>,
    pub(super) _resources: Vec<ID3D12Resource>,
    pub(super) _budget: SnapshotBytes,
}
pub(super) struct MappingMiddle {
    pub(super) block: ArenaBlock,
    pub(super) _pages: Vec<Arc<MappingPage>>,
    pub(super) _budget: SnapshotBytes,
}

/// Bound retained CPU/GPU mapping memory even if a title keeps recordings
/// alive indefinitely. Exhaustion never mutates an older GPU-visible map.
pub(super) struct SnapshotBudget {
    pub(super) used: AtomicU64,
    pub(super) limit: u64,
}
impl Default for SnapshotBudget {
    fn default() -> Self {
        Self {
            used: AtomicU64::new(0),
            limit: 128 << 20,
        }
    }
}
impl SnapshotBudget {
    pub(super) fn reserve(self: &Arc<Self>, bytes: u64) -> Option<SnapshotBytes> {
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&next| next <= self.limit)
            })
            .ok()?;
        Some(SnapshotBytes {
            budget: Arc::clone(self),
            bytes,
        })
    }
}
pub(super) struct SnapshotBytes {
    budget: Arc<SnapshotBudget>,
    bytes: u64,
}
impl Drop for SnapshotBytes {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
