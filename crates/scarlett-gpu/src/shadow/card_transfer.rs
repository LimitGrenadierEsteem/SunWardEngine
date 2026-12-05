//! card transfer for Shadow.
use super::*;
mod backing;
pub(crate) use backing::cpu_reference_stats;
pub(super) use backing::{CpuSnapshot, HashBacking};
mod directory;
pub(super) use directory::Directory;
mod arena;
pub(super) use arena::Arena;
mod dirty;
mod geometry;

impl Shadow {
    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The runtime's private address directory is not title memory.
    pub(crate) fn is_directory(&self) -> bool {
        matches!(self.card.as_ref().map(|c| &c.source), Some(CardSource::Directory(_)))
    }

    pub(crate) fn directory_entry(&self, page: usize) -> Option<[u32; 2]> {
        let CardSource::Directory(d) = &self.card.as_ref()?.source else { return None; };
        d.lock().unwrap_or_else(|e| e.into_inner()).entry(page)
    }

    pub(crate) fn directory_set(&self, page: usize, words: [u32; 2]) -> Option<bool> {
        let CardSource::Directory(d) = &self.card.as_ref()?.source else { return None; };
        d.lock().unwrap_or_else(|e| e.into_inner()).set(page, words)
    }

    /// Private address arenas have GPU-owned contents and one sparse CPU
    /// input journal. They never enter the title-pointer merge protocol.
    pub(crate) fn is_arena(&self) -> bool {
        matches!(self.card.as_ref().map(|c| &c.source), Some(CardSource::Arena(_)))
    }

    pub(crate) fn is_private_upload(&self) -> bool {
        self.is_directory() || self.is_arena()
    }

    pub(crate) fn arena_insert(&self, at: usize, input: Vec<u8>) -> Option<()> {
        let CardSource::Arena(a) = &self.card.as_ref()?.source else { return None; };
        a.lock().unwrap_or_else(|e| e.into_inner()).insert(at, input)
    }

    pub(crate) fn arena_update(&self, at: usize, input: &[u8], force: bool) -> Option<usize> {
        let CardSource::Arena(a) = &self.card.as_ref()?.source else { return None; };
        a.lock().unwrap_or_else(|e| e.into_inner()).update(at, input, force)
    }

    pub(crate) fn arena_release(&self, at: usize) -> Option<()> {
        let CardSource::Arena(a) = &self.card.as_ref()?.source else { return None; };
        a.lock().unwrap_or_else(|e| e.into_inner()).release(at)
    }

    /// The deferred submission frontier captures only published input.
    /// Later recording writes do not mutate this submission's payload.
    pub(crate) fn capture_private_upload(&self) {
        let ranges = match self.card.as_ref().map(|c| &c.source) {
            Some(CardSource::Directory(d)) => d.lock().unwrap_or_else(|e| e.into_inner()).capture(),
            Some(CardSource::Arena(a)) => a.lock().unwrap_or_else(|e| e.into_inner()).capture(),
            _ => return,
        };
        self.card_changed_runs(ranges.into_iter());
    }

    pub(crate) fn private_upload_bytes(&self, at: usize, dst: &mut [u8]) -> Option<()> {
        match &self.card.as_ref()?.source {
            CardSource::Directory(d) => d.lock().unwrap_or_else(|e| e.into_inner()).copy(at, dst),
            CardSource::Arena(a) => a.lock().unwrap_or_else(|e| e.into_inner()).copy(at, dst),
            _ => None,
        }
    }

    pub(crate) fn private_upload_word(&self, at: usize) -> Option<u32> {
        match &self.card.as_ref()?.source {
            CardSource::Directory(d) => d.lock().unwrap_or_else(|e| e.into_inner()).word(at),
            CardSource::Arena(a) => a.lock().unwrap_or_else(|e| e.into_inner()).word(at),
            _ => None,
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn drain_private_upload_probe(&self) -> Vec<(usize, usize)> {
        assert!(self.is_private_upload());
        self.take_card_dirty(0, 0, false)
    }

    pub(crate) fn finish_private_upload(&self) {
        match self.card.as_ref().map(|c| &c.source) {
            Some(CardSource::Directory(d)) => d.lock().unwrap_or_else(|e| e.into_inner()).finish(),
            Some(CardSource::Arena(a)) => a.lock().unwrap_or_else(|e| e.into_inner()).finish(),
            _ => {},
        }
    }

    /// Reuse a successful proof of immutable device-local backing
    /// properties. Failed checks are not cached; the conservative
    /// DIRECT fallback remains available on every attempt.
    pub(crate) fn prove_ordered_copy(&self, check: impl FnOnce(&ID3D12Resource) -> bool) -> bool {
        let Some(card) = self.card.as_ref() else {
            return false;
        };
        if card.ordered_copy_proven.load(Ordering::Acquire) {
            return true;
        }
        if !check(&self.buffer) {
            return false;
        }
        card.ordered_copy_proven.store(true, Ordering::Release);
        true
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // The lock keeps the landing out. Commit only the referenced
            // span before touching its CPU preimage.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.reference_data(from, bytes.len()), bytes.len())
            };
        } else if let Some(snapshot) = self
            .before
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    snapshot.as_mut_ptr().add(from),
                    bytes.len(),
                )
            };
        }
        self.changed(from, to);
    }

    /// Resolve a CPU reference range, committing only touched blocks in
    /// the native profile. Failure is explicit: never use stale/zero data
    /// as a substitute for an unallocated reference.
    pub(in crate::shadow) fn reference_data(&self, at: usize, len: usize) -> *mut u8 {
        if let Some(Card { source: CardSource::Snapshot { _bytes }, .. }) = &self.card {
            return _bytes.range(at, len).unwrap_or_else(|| {
                crate::host::fail(format_args!(
                    "CPU reference commit failed for native resource {} at {}+{}", self.id, at, len
                ))
            });
        }
        if self.is_private_upload() {
            crate::host::fail(format_args!("private GPU allocation cannot be used as title reference memory"));
        }
        self.data.wrapping_add(at)
    }

    /// The exact source span of a submission's owned upload.
    pub(crate) fn card_data(&self, at: usize, len: usize) -> *const u8 {
        self.reference_data(at, len)
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = at.saturating_add(len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.reference_data(at, to - at).cast_const(), to - at) }.to_vec()
    }

    /// Native local resource, optional legacy staging, and immutable hash
    /// backing. The CPU reference allocation is never exposed to D3D12.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<&ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let staging = match &card.source {
            CardSource::Legacy(buffer) => Some(buffer),
            CardSource::Snapshot { .. } | CardSource::Directory(_) | CardSource::Arena(_) => None,
        };
        Some((staging, card.before.get(), card.size))
    }

    pub(crate) fn card_has_before(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|card| card.before.get().is_some())
    }

    /// The first successful allocation publishes one immutable backing.
    /// The caller still records its initial hashes in queue order. A
    /// failed allocation leaves the old full-readback fallback available
    /// and may be retried on the next submission.
    pub(crate) fn card_make_before(
        &self,
        make: impl FnOnce(u64) -> Option<ID3D12Resource>,
    ) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if self.is_private_upload() { return false; }
        card.before.make(|| {
            let before = make(card.size)?;
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
            Some(before)
        })
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> =
            Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| {
                    format!(
                        "{at:#x}+{:#x}: {} pieces, {} fetched, {} written",
                        v.0, v.1, v.2, v.3
                    )
                })
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }
}
