//! copy back for the native memory manager.
use super::*;

impl Memory {
    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    pub(super) fn land(&mut self, address: u64) {
        self.sync_registered_aliases();
        self.reclaim_pages();
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self
                    .pages
                    .get(&page)
                    .is_some_and(|h| h.born + YOUNG >= self.frame)
                {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.gone(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(
                address,
                Packed {
                    frame: self.frame,
                    len,
                    header,
                },
            );
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    pub(super) fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        self.reclaim_pages();
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        if !self.hold(page, at, copy) {
            return false;
        }
        // hold() publishes and marks the directory entry.
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    pub(super) fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get(&page) else {
            return;
        };
        let shadow = &self.copies[held.copy];
        if shadow.is_arena() {
            // Capture the complete requested input, never a partial read
            // filled with zeros. Explicit repopulation still sends the
            // original packed structure even if its CPU bytes match.
            let mut input = vec![0u8; to - from];
            let source = (page * PAGE) as usize + from;
            if !crate::host::read_into(source as *const u8, &mut input)
                || shadow.arena_update(held.at + from, &input, whole).is_none()
            {
                crate::host::fail(format_args!("private arena input unavailable at {source:#x}+{}", input.len()));
            }
            return;
        }
        let base = held.at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(
                title.as_mut_ptr(),
                (page as usize * PAGE as usize + at) as *const u8,
                n,
                false,
            );
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held.at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::wrote(held.at + at, n);
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
    }
}
