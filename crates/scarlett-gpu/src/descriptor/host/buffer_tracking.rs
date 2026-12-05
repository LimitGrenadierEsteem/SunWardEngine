//! buffer tracking for HostHeap.
use super::*;

#[inline]
fn should_invalidate_buffer_snapshot(virtualized: bool, seen: bool, buffer_slot_changed: bool) -> bool {
    // The stride table and heap sweep contain buffer/CBV slots only. A
    // texture-only descriptor write cannot invalidate that snapshot.
    virtualized && !seen && buffer_slot_changed
}

#[cfg(test)]
mod buffer_snapshot_tests {
    use super::should_invalidate_buffer_snapshot;

    #[test]
    fn texture_only_writes_do_not_restart_the_bindless_buffer_sweep() {
        assert!(!should_invalidate_buffer_snapshot(true, false, false));
    }

    #[test]
    fn buffer_writes_and_buffer_removals_restart_virtualized_snapshots() {
        assert!(should_invalidate_buffer_snapshot(true, false, true));
    }

    #[test]
    fn sweep_observations_and_nonvirtual_heaps_keep_their_existing_policy() {
        assert!(!should_invalidate_buffer_snapshot(true, true, true));
        assert!(!should_invalidate_buffer_snapshot(false, false, true));
    }
}

impl HostHeap {
    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.part(part, parts)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    pub(super) fn note_buffer(
        &self,
        index: u32,
        view: Option<&View>,
        seen: bool,
    ) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, desc)) if resource[0] != 1 && (desc[10] != 0 || desc[11] != 0) => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _))
                if *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && (desc[10] != 0 || desc[11] != 0) && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held =
                    crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((
                    resource,
                    at,
                    desc[4],
                    held.map_or(u64::MAX, |held| at.saturating_add(held)),
                ))
            }
            _ => None,
        };
        let stale = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((
                    start,
                    start.saturating_add(placed.bytes(resource)?),
                    first,
                    held,
                ))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale
                        .into_iter()
                        .map(|slot| (slot, self.made.get(slot).unwrap_or(0)))
                        .collect()
                }
                None => {
                    placed.forget(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                textures.remove(slot);
            }
        }
        let found = view.map_or((None, 0), view_stride_and_kind);
        let stride = found.0;
        // Virtual guest indices are never physical stride-table indices.
        // publish_guest writes the matching stride only after its fresh
        // physical descriptor is complete, before publishing the mapping.
        if !self.is_virtualized() {
            self.write_stride(index, view.map_or(0, |view| stride_word(view, found)));
        }
        // CBVs are buffers too: a bindless shader can load them without any
        // descriptor table ever allocating their per-draw scratch copy.
        let was = if view.is_some_and(|v| empty_placed_view(v).is_none())
            && (stride.is_some() || matches!(view, Some(View::Constant(..)))) {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        if should_invalidate_buffer_snapshot(self.is_virtualized(), seen, was) {
            // A buffer/CBV write or removal after this frame's first pass
            // must be prepared again before a later immutable snapshot,
            // including a second draw in the same command list. Texture-only
            // writes do not affect the stride table or the buffer sweep.
            self.buffer_frame.store(u64::MAX, std::sync::atomic::Ordering::Release);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`scarlett_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    pub(super) fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < scarlett_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Metadata is written before a fresh physical descriptor is exposed.
    /// The matching virtual lease or dynamic recording retains both.
    pub(super) fn write_extent(&self, index: u32, extent: [u32; 2]) {
        use scarlett_shader::emit::{SLOT_EXTENT_BASE, SLOT_EXTENT_BYTES};
        if index >= self.extent_slots { return; }
        if let Some((_, _, data)) = &self.strides {
            let at = SLOT_EXTENT_BASE as usize + index as usize * SLOT_EXTENT_BYTES as usize;
            unsafe { ((*data + at) as *mut [u32; 2]).write_volatile(extent); }
        }
    }

    pub(in crate::descriptor) fn title_high_water(&self) -> u32 {
        self.title_high_water
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn observe_title_slot(&self, index: u32) {
        if index < self.count
            && crate::descriptor::pressure_on()
            && !self.sampler
            && index >= self.title_high_water()
        {
            self.title_high_water
                .fetch_max(index + 1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    pub(in crate::descriptor) fn pressure_line(&self, title_slots: u32) {
        let used_peak = self.dynamic_peak.load(std::sync::atomic::Ordering::Relaxed);
        let title_max = self.title_high_water().checked_sub(1);
        tracing::info!(
            frame = crate::frame::current(),
            heap_id = self.id,
            title_slots,
            title_slots_mirrored = self.count,
            title_max = ?title_max,
            dynamic_capacity = self.dynamic,
            dynamic_used_peak = used_peak,
            "descriptor heap pressure"
        );
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}
