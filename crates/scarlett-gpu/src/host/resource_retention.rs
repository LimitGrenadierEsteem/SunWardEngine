//! resource retention for HostList.
use super::*;

mod audit;
pub(super) use audit::audit_main_submission;

impl HostList {
    pub(crate) fn keep_native_buffer(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        self.deferred()
            .native_buffer_owners
            .entry(shadow.id())
            .or_insert_with(|| shadow.clone());
    }

    /// Keeps this exact texture copy and its backing memory until reset.
    /// Repeated uses in one recording keep one reference.
    pub(crate) fn keep_texture(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        self.deferred()
            .texture_copies
            .entry(std::sync::Arc::as_ptr(copy) as usize)
            .or_insert_with(|| copy.clone());
    }

    pub(crate) fn keep_memory_epoch(&self, pin: std::sync::Arc<crate::memory::PageEpoch>) {
        let mut d = self.deferred();
        if d.memory_epoch
            .as_ref()
            .is_none_or(|old| old.generation > pin.generation)
        {
            d.memory_epoch = Some(pin);
        }
    }

    pub(crate) fn keep_guest_mapping(
        &self,
        mapping: &std::sync::Arc<crate::descriptor::host::GuestMapping>,
    ) {
        self.deferred()
            .guest_mappings
            .entry((mapping.heap_id, mapping.epoch))
            .or_insert_with(|| mapping.clone());
    }

    /// A detached recording is consumed by its last submission. Release the
    /// snapshots after its GPU fence, outside the list's bookkeeping lock.
    pub(crate) fn release_completed_guest_mappings(&mut self) {
        let mappings = std::mem::take(&mut self.deferred().guest_mappings);
        drop(mappings);
    }

    pub(crate) fn keep_descriptor_heap(
        &self,
        heap: &std::sync::Arc<crate::descriptor::host::HostHeap>,
    ) {
        let mut d = self.deferred();
        if crate::rt_alias::generations::enabled()
            && !d.descriptor_generations.contains_key(&heap.id())
        {
            if let Some(record) = crate::rt_alias::generations::Recording::new(heap.id()) {
                d.descriptor_generations.insert(heap.id(), record);
            }
        }
        d.descriptor_owners
            .entry(heap.id())
            .or_insert_with(|| heap.clone());
    }

    /// Keeps `object` alive until the list is reset. Deduplicates canonical
    /// IUnknown identities within the current recording, never across resets.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let Ok(identity) = object.cast::<windows::core::IUnknown>() else {
            return;
        };
        let key = identity.as_raw() as usize;
        {
            let deferred = self.deferred();
            if deferred.kept_ids.contains(&key) {
                LIST_KEEP_STATS[1].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        // Only a new identity needs the typed D3D12 query. The canonical
        // IUnknown stays live across both lock acquisitions. A competing
        // recorder may insert it meanwhile, so check again on insertion.
        let Ok(owned) = identity.cast::<ID3D12Object>() else {
            return;
        };
        let duplicate = {
            let mut deferred = self.deferred();
            if deferred.kept_ids.insert(key) {
                deferred.kept.push(owned);
                LIST_KEEP_STATS[0].fetch_add(1, Ordering::Relaxed);
                None
            } else {
                LIST_KEEP_STATS[1].fetch_add(1, Ordering::Relaxed);
                Some(owned)
            }
        };
        // Do not call COM Release under the deferred mutex.
        drop(duplicate);
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    /// The shader writes declared in this recording so far: a later
    /// [`HostList::shader_written_since`] with it tells writes after now.
    pub(crate) fn shader_write_mark(&self) -> u64 {
        self.deferred().shader_marks
    }

    /// Whether shaders of this recording were declared to write any of the
    /// title memory `[address, address + len)` (through any host copy)
    /// after `mark`.
    pub(crate) fn shader_written_since(&self, address: u64, len: u64, mark: u64) -> bool {
        let deferred = self.deferred();
        if deferred.shader_marks <= mark {
            return false;
        }
        deferred
            .shader_spans
            .since((address as usize, (address + len) as usize), mark)
    }

    /// Check the oldest active indirect snapshot and diagnostic history
    /// under one deferred-state lock.
    pub(crate) fn indirect_shader_write_status(
        &self,
        address: u64,
        len: u64,
        oldest: u64,
    ) -> (bool, bool) {
        let deferred = self.deferred();
        if deferred.shader_marks == 0 {
            return (false, false);
        }
        let span = (address as usize, (address + len) as usize);
        deferred
            .shader_spans
            .indirect_status(span, oldest, deferred.shader_marks)
    }

    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(
        &self,
        from: usize,
        len: usize,
        work: impl Fn() + Send + 'static,
    ) {
        self.deferred()
            .copies
            .push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn retain_staging_recording(
        &self,
        staging: &std::sync::Arc<crate::texture::Staging>,
    ) {
        let key = std::sync::Arc::as_ptr(staging) as usize;
        let mut d = self.deferred();
        if let std::collections::hash_map::Entry::Vacant(slot) = d.staging_recordings.entry(key) {
            if let Some(record) = crate::texture::StagingRecording::new(staging) {
                slot.insert(std::sync::Arc::new(record));
            }
        }
    }

    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        crate::texture::prepared::enqueue_at_recording(&staging);
        self.deferred().copies.push(Step::Texture(staging, None));
    }

    /// The previously-clean texture may need a fresh copy at submission.
    /// The exact native backing, not a guest pointer, survives recording.
    pub(crate) fn defer_texture_prelude(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        copy: std::sync::Arc<crate::resource::HostTexture>,
    ) {
        crate::texture::prepared::enqueue_at_recording(&staging);
        self.deferred()
            .copies
            .push(Step::Texture(staging, Some(copy)));
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred
            .copies
            .push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }
}
