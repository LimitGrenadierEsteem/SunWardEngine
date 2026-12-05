//! Immutable mapping tree construction. Only dirty paths are rebuilt.
use super::*;

// A legacy snapshot may encode an unavailable slot as null. In the native
// PC path no new draw may consume a known failed publication as real data.
fn mapping_ready(native: bool, failed: bool, blocked: bool) -> bool {
    !blocked && (!native || !failed)
}

#[cfg(test)]
#[test]
fn native_mapping_waits_for_real_publication() {
    assert!(mapping_ready(true, false, false));
    assert!(!mapping_ready(true, true, false));
    assert!(!mapping_ready(true, false, true));
    assert!(mapping_ready(false, true, false));
    assert!(!mapping_ready(false, true, true));
}

impl HostHeap {
    /// Each version owns a 256-byte root, with two levels of shared 1 KiB
    /// blocks below it. A changed leaf copies only its path. The earlier
    /// flat 5 KiB directory exhausted its 4 MiB region after just 819 live
    /// draw versions of this title's heap, before a long recording could
    /// close/reset. Retain every version without enlarging either budget.
    pub(crate) fn guest_mapping(&self) -> Option<Arc<GuestMapping>> {
        let mut state = self
            .residency
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !mapping_ready(
            crate::resource::pc_native_profile::enabled(),
            !state.failed.is_empty(),
            !state.blocked.is_empty(),
        ) {
            // Old in-flight maps retain their resources. Retry occurs before
            // the next capture; never expose a known missing native view.
            static REFUSED: AtomicU64 = AtomicU64::new(0);
            let refused=REFUSED.fetch_add(1,Ordering::Relaxed)+1;
            if refused.is_power_of_two() {
                tracing::warn!(heap_id=self.id, refused, failed=state.failed.len(),
                    blocked=state.blocked.len(), free=state.slots.free_count(),
                    first_failed=?state.failed.iter().take(8).collect::<Vec<_>>(),
                    "guest descriptor mapping blocked by failed publication");
            }
            return None;
        }
        if let Some(cached) = &state.cached {
            return Some(Arc::clone(cached));
        }
        if state.arena.is_none() {
            let Some(arena) = MappingArena::new(self.null_slot, &state.budget) else {
                warn_snapshot_pressure(self.id, &state, "arena_allocation");
                return None;
            };
            let Some(mut block) = arena.allocate(false) else {
                warn_snapshot_pressure(self.id, &state, "leaf_blocks");
                return None;
            };
            let words = [self.null_slot; PAGE_WORDS as usize];
            block.write(&words)?;
            let budget = state.budget.reserve(128)?;
            let null_page = Arc::new(MappingPage {
                block,
                _leases: Vec::new(),
                _resources: Vec::new(),
                _budget: budget,
            });
            let mut block = arena.allocate(false)?;
            block.write(&[null_page.block.offset; MIDDLE_WORDS as usize])?;
            let null_middle = Arc::new(MappingMiddle {
                block,
                _pages: vec![Arc::clone(&null_page)],
                _budget: state.budget.reserve(136)?,
            });
            state.null_page = Some(null_page);
            state.null_middle = Some(null_middle);
            state.arena = Some(arena);
        }
        let arena = Arc::clone(state.arena.as_ref()?);
        while let Some(page) = state.dirty_pages.first() {
            debug_assert!(state.pages[page].is_none());
            let mapping = {
                let entries = state.slots.page_entries(page as u32, PAGE_WORDS);
                let count = entries.clone().count();
                if count == 0 {
                    Arc::clone(state.null_page.as_ref()?)
                } else {
                    let charge = (count as u64).checked_mul(16)?.checked_add(128)?;
                    let Some(budget) = state.budget.reserve(charge) else {
                        warn_snapshot_pressure(self.id, &state, "snapshot_budget");
                        return None;
                    };
                    let Some(mut block) = arena.allocate(false) else {
                        warn_snapshot_pressure(self.id, &state, "leaf_blocks");
                        return None;
                    };
                    let mut words = [self.null_slot; PAGE_WORDS as usize];
                    let mut leases = Vec::with_capacity(count);
                    let mut resources = Vec::with_capacity(count);
                    for (offset, lease) in entries {
                        words[offset as usize] = lease.index();
                        if let Some(resource) = self.kept_in(lease.index()) {
                            resources.push(resource);
                        }
                        leases.push(Arc::clone(lease));
                    }
                    block.write(&words)?;
                    Arc::new(MappingPage {
                        block,
                        _leases: leases,
                        _resources: resources,
                        _budget: budget,
                    })
                }
            };
            state.pages[page] = Some(mapping);
            // Mark clean only after the block is complete. A budget/arena
            // refusal leaves this index pending for the next attempt.
            state.dirty_pages.clear(page);
        }
        while let Some(middle) = state.dirty_middles.first() {
            debug_assert!(state.middles[middle].is_none());
            let first = middle * MIDDLE_WORDS as usize;
            let end = (first + MIDDLE_WORDS as usize).min(state.pages.len());
            let null_page = state.null_page.as_ref()?;
            let null_only = state.pages[first..end]
                .iter()
                .all(|page| Arc::ptr_eq(page.as_ref().unwrap(), null_page));
            let mapping = if null_only {
                Arc::clone(state.null_middle.as_ref()?)
            } else {
                let charge = ((end - first) as u64).checked_mul(8)?.checked_add(128)?;
                let Some(budget) = state.budget.reserve(charge) else {
                    warn_snapshot_pressure(self.id, &state, "snapshot_budget");
                    return None;
                };
                let Some(mut block) = arena.allocate(false) else {
                    warn_snapshot_pressure(self.id, &state, "middle_blocks");
                    return None;
                };
                // Absolute arena offsets make a middle block shareable by
                // roots at different addresses. Unused entries stay null.
                let mut words = [null_page.block.offset; MIDDLE_WORDS as usize];
                let pages: Vec<_> = state.pages[first..end]
                    .iter()
                    .map(|page| Arc::clone(page.as_ref().unwrap()))
                    .collect();
                for (word, page) in words.iter_mut().zip(&pages) {
                    *word = page.block.offset;
                }
                block.write(&words)?;
                Arc::new(MappingMiddle {
                    block,
                    _pages: pages,
                    _budget: budget,
                })
            };
            state.middles[middle] = Some(mapping);
            state.dirty_middles.clear(middle);
        }
        let charge = (state.middles.len() as u64)
            .checked_mul(8)?
            .checked_add(256)?;
        let budget = match state.budget.reserve(charge) {
            Some(budget) => budget,
            None => {
                warn_snapshot_pressure(self.id, &state, "snapshot_budget");
                return None;
            }
        };
        let mut directory = match arena.allocate(true) {
            Some(directory) => directory,
            None => {
                warn_snapshot_pressure(self.id, &state, "root_blocks");
                return None;
            }
        };
        let middles: Vec<_> = state
            .middles
            .iter()
            .map(|middle| Arc::clone(middle.as_ref().unwrap()))
            .collect();
        let mut words = [0u32; (ROOT_BYTES / 4) as usize];
        let len = middles.len().checked_add(ROOT_HEADER_WORDS as usize)?;
        let words = words.get_mut(..len)?;
        words[0] = state.slots.guest_count();
        words[1] = directory.offset;
        for (word, middle) in words[ROOT_HEADER_WORDS as usize..].iter_mut().zip(&middles) {
            // Blocks follow all roots. The shader subtracts the root's
            // absolute offset and bounds every subsequent relative load.
            let relative = middle.block.offset.checked_sub(directory.offset)?;
            if relative > RELATIVE_LIMIT - BLOCK_BYTES {
                return None;
            }
            *word = middle.block.offset;
        }
        directory.write(words)?;
        let gpu = unsafe { arena.buffer.GetGPUVirtualAddress() }
            .checked_add(u64::from(directory.offset))?;
        let mapping = Arc::new(GuestMapping {
            gpu,
            heap_id: self.id,
            epoch: state.slots.epoch(),
            _directory: directory,
            _heap: self.heap.clone(),
            _strides: self.strides_buffer().cloned(),
            _middles: middles,
            _budget: budget,
        });
        state.cached = Some(Arc::clone(&mapping));
        Some(mapping)
    }
}
