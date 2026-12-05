//! setup for the native memory manager.
use super::*;

impl Memory {
    pub(super) fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Native discrete PCs have one local directory with sparse
        // host metadata. The legacy path retains its watched mapping.
        let (reservation, directory) = if crate::resource::pc_native_profile::unified_memory() == Some(false) {
            (None, crate::shadow::native_directory(bytes)?)
        } else {
            let reservation = crate::upload::PendingReserve::new(bytes as usize)?;
            let directory = crate::shadow::by_address_unpublished(reservation.address() as u64, bytes)?;
            (Some(reservation), directory)
        };
        crate::host::name(&directory.buffer, || {
            "title memory by address: directory".into()
        });
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 4)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 4) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        let entries = reservation.map_or(0, |r| r.publish());
        crate::shadow::publish_address_copy(&directory);
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            copies: Vec::new(),
            views: Vec::new(),
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            page_epochs: Default::default(),
            registered_pages: Default::default(),
            open: Default::default(),
            faulted: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// Read the authoritative CPU directory entry (not GPU readback).
    pub(super) fn entry_words_at(&self, page: u64) -> [u32; 2] {
        assert!(page < u64::from(MEMORY_PAGES));
        if self.directory.1.is_directory() {
            return self.directory.1.directory_entry(page as usize).expect("native directory range");
        }
        let entry = unsafe { self.directory.0.add(page as usize * 2) };
        unsafe { [entry.read(), entry.add(1).read()] }
    }

    /// The native entry records its own dirty range. The legacy entry
    /// keeps the original selector/offset ordering and write watch.
    pub(super) fn set_entry(&self, page: u64, words: [u32; 2]) {
        assert!(page < u64::from(MEMORY_PAGES) - 1);
        if self.directory.1.is_directory() {
            self.directory.1.directory_set(page as usize, words).expect("native directory range");
            return;
        }
        let entry = unsafe { self.directory.0.add(page as usize * 2) };
        if self.entry_words_at(page) != words {
            if words == [0; 2] {
                unsafe { entry.write_volatile(0); entry.add(1).write_volatile(0); }
            } else {
                super::packed_metadata::write_entry(entry, words);
            }
            crate::watch::wrote(entry as usize, 8);
        }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    pub(super) fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        ((self.entry_words_at(page)[0] & !MEMORY_READ_ONLY) as usize)
            .checked_sub(1)
            .filter(|&n| n < self.copies.len())
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    pub(super) fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a number, if one is left.
    pub(super) fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = shadow.id();
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    COPIES,
                    "title memory by address: no number left for another copy; its pages read zeros"
                )
            });
            return None;
        }
        let view = native_views::PageView::from_shadow(&shadow)?;
        self.views.push(view);
        self.copies.push(shadow);
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }
}
