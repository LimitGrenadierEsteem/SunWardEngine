//! list recording for HostList.
use super::*;

impl HostList {
    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps()
                && at < STAMPS - 1
            {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list
                    .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(
                crate::copystat::C::NoteNs,
                started.elapsed().as_nanos() as u64,
            );
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        if self.native_recorded.load(Ordering::Acquire) {
            return false;
        }
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
            && self
                .twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(
        &self,
        pipeline: usize,
        name: &str,
        kind: u32,
        count: u32,
        user: &[u32],
        arguments: impl FnOnce() -> Option<indirects::Arguments>,
    ) {
        if dred_on() || dred_light() {
            let arguments = arguments();
            self.indirects
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .note(pipeline, name, kind, count, user, arguments);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(
        &self,
        name: &str,
        pso: &ID3D12PipelineState,
        root: &ID3D12RootSignature,
    ) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    pub(super) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(
        &self,
        dst: *mut u8,
        src: *const u8,
        len: usize,
        slot: (usize, u32),
    ) {
        self.deferred().copies.push(Step::Fill(
            dst as usize,
            src as usize,
            len,
            Some(card_steps::FillTo::Slot(slot.0, slot.1)),
        ));
    }

    /// Discard fills belonging to a fresh table that failed preparation.
    /// The caller still exclusively owns its slots; no root table or draw
    /// was recorded for them. Other resource work is deliberately retained.
    pub(crate) fn cancel_unbound_table_fills(&self, heap: usize, first: u32, n: u32) -> usize {
        let mut deferred = self.deferred();
        let before = deferred.copies.len();
        deferred.copies.retain(|step| !matches!(step,
            Step::Fill(_, _, _, Some(card_steps::FillTo::Slot(h, index)))
                if *h == heap && index.checked_sub(first).is_some_and(|offset| offset < n)));
        before - deferred.copies.len()
    }

    /// Reuse is allowed only at the exact same deferred fill frontier.
    pub(crate) fn last_constant_fill(&self, src: u64, len: u32, slot: (usize, u32)) -> bool {
        matches!(self.deferred().copies.last(),Some(Step::Fill(_,address,bytes,Some(card_steps::FillTo::Slot(heap,index))))
            if *address==src as usize && *bytes==len as usize && (*heap,*index)==slot)
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(
        &self,
        buffer: &ID3D12Resource,
        dst: *mut u8,
        src: *const u8,
        len: usize,
    ) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `SCARLETT_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        deferred.shader_marks += 1;
        let mark = deferred.shader_marks;
        deferred.shader_spans.note((address, address + len), mark);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred
                .copies
                .push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(
        &self,
        buffer: ID3D12Resource,
        dst: *mut u8,
        [row, rows, pitch]: [usize; 3],
    ) {
        self.deferred()
            .backs
            .push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Observe resource preparation across two tiles of one mesh call.
    pub(crate) fn mesh_preparation_stamp(&self) -> [u64;12] {
        let d=self.deferred();
        [self.epoch(),d.copies.len() as u64,d.shader_marks,
            d.writes.len() as u64,d.uploads.len() as u64,
            d.guest_mappings.len() as u64,d.kept.len() as u64,
            d.texture_copies.len() as u64,d.native_buffer_owners.len() as u64,
            d.backs.len() as u64,d.back_wanted.len() as u64,d.texture_backs.len() as u64]
    }

    /// Explicit signals, not timestamp queries, are submission boundaries.
    pub(crate) fn has_deferred_value_write(&self) -> bool {
        self.deferred().writes.iter().any(|(_,w,_)| matches!(w,crate::queue::Written::Value(_)))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn trace_value_writes(&self,stage:&'static str,queue:usize){
        if !crate::list::value_trace::enabled(){return;}
        for &(at,w,n) in &self.deferred().writes{
            if let crate::queue::Written::Value(v)=w{
                crate::list::value_trace::record(stage,at,v,n,self.recording_id() as usize,queue);
            }
        }
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
        #[cfg(feature = "diagnostics")]
        if let crate::queue::Written::Value(v)=what{
            crate::list::value_trace::record("record",dst as usize,v,bytes,self.recording_id() as usize,0);
        }
    }
}
