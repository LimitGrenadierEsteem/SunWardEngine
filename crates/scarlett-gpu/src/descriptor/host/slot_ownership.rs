//! slot ownership for HostHeap.
use super::*;

impl HostHeap {
    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        if n == 0 || at.checked_add(n).is_none_or(|end| end > self.dynamic) {
            return;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let given = guard.give(at, n);
        if given != 0 {
            self.free
                .fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long
                .store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) -> bool {
        let Some(at) = self.at(index) else { return false };
        let mut extent = [0; 2];
        let kept = make_twinned_extent(view, at, self.twin(index), &mut extent);
        if kept.is_none() {
            null_for(view, at);
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.write_stride(
            index,
            if kept.is_some() {
                view_stride_word(view)
            } else {
                0
            },
        );
        self.write_extent(index, if kept.is_some() { extent } else { [0; 2] });
        let ready = kept.is_some();
        self.keep(index, kept.flatten());
        ready
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(
        &self,
        recording: u64,
        words: [u32; 3],
        index: u32,
    ) -> Option<Listed> {
        if !self.writable(index) || self.sampler || crate::descriptor::is_constant_record(words) {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.recording = recording;
                views.made.clear();
            }
            let twins = self.twins.get(index as usize).is_some();
            use std::collections::hash_map::Entry;
            // Descriptor heap addressing is immutable for this recording.
            // Copy these scalars before borrowing the map entry.
            let (start, step) = (views.start, views.step);
            debug_assert!(!windows::core::Interface::as_raw(&views.heap).is_null());
            let source_slot = |i: u32| {
                debug_assert!(i < ListViews::SLOTS);
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: start + i as usize * step,
                }
            };
            let next = 2 * views.made.len() as u32;
            let made = match views.made.entry(words) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let view = super::view_at(words[1], words[2])?;
                    // Constants still require a fresh fill on every draw.
                    if next >= ListViews::SLOTS || matches!(view, View::Constant(..)) {
                        return None;
                    }
                    let twin = twinned(&view);
                    let mut extent = [0; 2];
                    let raw_twin = if scarlett_shader::emit::native_view_extents() && !twins {
                        None
                    } else { Some(source_slot(next + 1)) };
                    let kept = make_twinned_extent(&view, source_slot(next), raw_twin, &mut extent)?;
                    let stride_word = view_stride_word(&view);
                    let listed = Listed {
                        kind: crate::draw::view_kind(&view),
                        texture: is_texture_view(&view),
                        ready: (0, 0, false),
                        tabled: None,
                    };
                    let source_generation = crate::rt_alias::generations::source_generation();
                    entry.insert(ListView {
                        view,
                        at: next,
                        twin,
                        stride_word,
                        extent,
                        kept,
                        listed,
                        source_generation,
                    })
                }
            };
            // The dynamic destination is exclusively reserved by this recording.
            // Serialize its staged descriptor copies and keeper replacement
            // under the same slot lock. This does not synchronize GPU reads.
            self.publish_slot(index, made.kept.clone(), made.source_generation, || {
                self.copy_from(index, source_slot(made.at));
                if made.twin && twins {
                    self.copy_from(self.raw + index, source_slot(made.at + 1));
                    self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.clear_twin(index);
                }
                self.write_stride(index, made.stride_word);
                self.write_extent(index, made.extent);
            });
            Some(made.listed)
        })
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    pub(super) fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if !self.writable(to) {
            return;
        }
        let Some(destination) = self.cpu(to) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(
                crate::host::coarse_ms() as u32,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe {
            host.device.CopyDescriptorsSimple(
                1,
                destination,
                from,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            )
        };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        let Some(at) = self.at(index) else { return };
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(at);
            self.put(index);
            self.write_stride(index, 0);
            self.write_extent(index, [0; 2]);
        }
        self.clear_twin(index);
        self.keep(index, None);
    }

    /// Where the raw twin of slot `index` is made.
    pub(super) fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if index >= self.twins.len() as u32 {
            return None;
        }
        let twin = self.raw.checked_add(index)?;
        if !self.writable(twin) {
            return None;
        }
        staged(self.sampler, 1).or_else(|| self.cpu(twin))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    pub(super) fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    pub(super) fn clear_twin(&self, index: u32) {
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            let Some(twin) = self.raw.checked_add(index) else {
                return;
            };
            let Some(at) = self.at(twin) else { return };
            null_buffer_view(at);
            self.put(twin);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    pub(super) fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        self.keep_with_origin(index, resource, None);
    }
    pub(super) fn keep_with_origin(
        &self,
        index: u32,
        resource: Option<ID3D12Resource>,
        source: Option<u64>,
    ) {
        self.publish_slot(index, resource, source, || {});
    }
    // Both the previous keeper and the new native reference survive the
    // write. Only callers with exclusive destination ownership may write
    // here; a CPU lock is not permission to overwrite an in-flight slot.
    pub(super) fn publish_slot(
        &self,
        index: u32,
        resource: Option<ID3D12Resource>,
        source: Option<u64>,
        write: impl FnOnce(),
    ) {
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let old = {
            use windows::core::Interface;
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            write();
            crate::rt_alias::generations::publish(
                self.id,
                index,
                resource.as_ref(),
                source,
                index >= self.dynamic_base,
            );
            // The same again: nothing to retire.
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            crate::rt_alias::runtime::descriptor_slot(self.id, index, resource.as_ref());
            std::mem::replace(&mut *slot, resource)
        };
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old {
            crate::host::retire_resource(old);
        }
    }

    /// What slot `index` views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn native_slot_owns(&self, index: u32, resource: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        self.kept_in(index)
            .is_some_and(|kept| kept.as_raw() == resource.as_raw())
    }

    /// The published physical slot's retained backing. Consumers must already
    /// own the recording/slot lifetime; this never creates a new resource.
    pub(crate) fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept
            .get(index as usize)?
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}
