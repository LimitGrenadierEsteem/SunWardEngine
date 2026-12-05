//! page tracking for the native memory manager.
use super::*;

impl Memory {
    pub(super) fn reclaim_pages(&mut self) {
        let before = self.free.len();
        self.page_epochs.collect(&mut self.free);
        for &(copy, at) in &self.free[before..] {
            let shadow = &self.copies[copy];
            if shadow.is_arena() {
                shadow.arena_release(at).expect("retired private arena page");
            }
        }
    }
    pub(super) fn clear_page(&self, page: u64) {
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return;
        }
        self.set_entry(page, [0; 2]);
    }

    /// The physical slot has passed its recording and GPU retirement
    /// gates. Populate its complete CPU input before publishing the entry.
    pub(super) fn hold(&mut self, page: u64, at: usize, copy: usize) -> bool {
        if self.copy_of(page).is_some() || self.page_words(copy, at as u64, true).is_none() {
            self.free.push((copy, at));
            return false;
        }
        let shadow = &self.copies[copy];
        let mut taken = 0;
        if shadow.is_arena() {
            let start = (page * PAGE) as usize;
            let stamp = crate::watch::writes(start, start + PAGE as usize, true)
                .map_or(1, |(now, _)| now.max(1));
            let mut input = vec![0u8; PAGE as usize];
            if !crate::host::read_into(start as *const u8, &mut input)
                || shadow.arena_insert(at, input).is_none()
            {
                self.free.push((copy, at));
                return false;
            }
            taken = stamp;
        }
        if !self.publish_page(page, copy, at as u64, true) {
            if shadow.is_arena() {
                shadow.arena_release(at).expect("unpublished private page");
            }
            self.free.push((copy, at));
            return false;
        }
        self.pages.insert(
            page,
            Held {
                at,
                copy,
                taken,
                looked: u64::MAX,
                born: self.frame,
                owners: 0,
                theirs: false,
            },
        );
        self.order.push(page);
        true
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    pub(super) fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else {
            return;
        };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            held.owners = held.owners.saturating_sub(1);
            if held.owners == 0 && held.theirs {
                let (copy, at) = (held.copy, held.at);
                self.pages.remove(&page);
                self.clear_page(page);
                self.page_epochs.retire(copy, at);
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    pub(super) fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed
                .get(&address)
                .is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    pub(super) fn look_again(&mut self) {
        for _ in 0..self.order.len().div_ceil(SWEEP) {
            self.sweep = (self.sweep + 1) % self.order.len();
            let page = self.order[self.sweep];
            if self.pages.contains_key(&page) {
                self.bring(page, page + 1);
            } else {
                self.order.swap_remove(self.sweep);
                if self.order.is_empty() {
                    break;
                }
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    pub(super) fn opens(&mut self, address: u64) {
        let Some(n) = self
            .map(address / PAGE)
            .then(|| self.copy_of(address / PAGE))
            .flatten()
        else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                self.publish_page(page, n, page * PAGE, true);
            }
        }
    }
}
