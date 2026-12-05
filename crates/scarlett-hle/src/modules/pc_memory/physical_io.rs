//! Physical-page views, storage transfers and alias notifications.
use super::*;

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
pub(super) struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    pub(super) fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        slice.section.note_committed(slice.index..slice.index + n);
        Some(view)
    }

    pub(super) fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// Resolve the same checked byte range for every physical-page consumer.
fn touched_pages(pages: &[usize], offset: usize, len: usize) -> Option<(&[usize], usize)> {
    let end = offset.checked_add(len)?;
    // An empty transfer touches no page, even at a nonzero offset.
    if len == 0 {
        return Some((&pages[..0], end));
    }
    Some((pages.get(offset / PAGE..end.div_ceil(PAGE))?, end))
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
pub(super) fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let (pages, _) = touched_pages(pages, offset, len)?;
    if pages.is_empty() {
        return Some(Vec::new());
    }
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(
                page,
                offset,
                len,
                "a physical page the title does not own (any more)"
            );
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    scarlett_core::profile_scope!("pages_known", len);
    let Some((pages, _)) = touched_pages(pages, offset, len) else {
        return false;
    };
    if pages.is_empty() {
        return true;
    }
    let table = page_table();
    pages.iter().all(|page| table.pages.contains_key(page))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    scarlett_core::profile_scope!("pages_shown", len);
    let Some((numbers, _)) = touched_pages(pages, offset, len) else {
        return Vec::new();
    };
    if numbers.is_empty() {
        return Vec::new();
    }
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers
            .iter()
            .filter_map(|n| table.pages.get(n))
            .cloned()
            .collect()
    };
    let mut at = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for slice in &slices {
            shown.visit(slice, |address| at.push((address, PAGE)));
        }
    }
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    scarlett_core::profile_scope!("write_physical", data.len());
    if data.is_empty() {
        return true;
    }
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe {
                std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k)
            };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        // The actual backing is retained by runs even if the title remaps
        // or frees the guest page number during the transfer.
        scarlett_gpu::physical_storage_written(
            slice.section.handle as usize,
            (slice.index * PAGE + within) as u64,
            k,
        );
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    backing: Arc<Section>,
    backing_offset: u64,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, retained by PageWindow::backing.
    Kept(usize),
    Own(View),
}

impl PageWindow {
    /// Called after a fill attempt: an error can still have modified bytes.
    pub(crate) fn note_written(&self) {
        scarlett_gpu::physical_storage_written(
            self.backing.handle as usize,
            self.backing_offset,
            self.len,
        );
    }

    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at) => unsafe {
                std::slice::from_raw_parts_mut((*at + within) as *mut u8, len)
            },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// Resolve a single run without allocating a temporary run list.
fn consecutive_run(pages: &[usize], offset: usize, len: usize) -> Option<(Slice, usize)> {
    scarlett_core::profile_scope!("consecutive_run", len);
    let (touched, _) = touched_pages(pages, offset, len)?;
    let first_page = touched.first()?;
    let table = page_table();
    let first = table.pages.get(first_page)?;
    for (i, page) in touched.iter().enumerate().skip(1) {
        let slice = table.pages.get(page)?;
        if !Arc::ptr_eq(&slice.section, &first.section) || slice.index != first.index + i {
            return None;
        }
    }
    Some((first.clone(), touched.len()))
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    scarlett_core::profile_scope!("page_window", len);
    let (slice, n) = consecutive_run(pages, offset, len)?;
    let view = match slice.section.window(slice.index, n) {
        Some(at) => Window::Kept(at),
        None => Window::Own(View::map(&slice, n)?),
    };
    Some(PageWindow {
        view,
        backing_offset: (slice.index * PAGE + offset % PAGE) as u64,
        backing: slice.section,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    scarlett_core::profile_scope!("shown_at", len);
    let Some((touched, end)) = touched_pages(pages, offset, len) else {
        return Vec::new();
    };
    if touched.is_empty() {
        return Vec::new();
    }
    let first = offset / PAGE;
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched
            .iter()
            .map(|page| table.pages.get(page).cloned())
            .collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            shown.visit(slice, |at| pieces.push((at + lo, hi - lo)));
        }
    }
    merge_adjacent(&mut pieces);
    pieces
}

/// Compact sorted adjacent ranges in place. Overlapping aliases stay distinct.
fn merge_adjacent(pieces: &mut Vec<(usize, usize)>) {
    pieces.sort_unstable();
    let mut written = 0;
    for read in 0..pieces.len() {
        let (at, bytes) = pieces[read];
        if written > 0 && pieces[written - 1].0 + pieces[written - 1].1 == at {
            pieces[written - 1].1 += bytes;
        } else {
            pieces[written] = (at, bytes);
            written += 1;
        }
    }
    pieces.truncate(written);
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `SCARLETT_STREAM_NOTICE=0`: not told; what is then done is
/// `SCARLETT_PAGE_WRITES`' to say (`scarlett_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    scarlett_core::profile_scope!("pages_written", len);
    if len == 0 {
        return;
    }
    let ranges = shown_at(pages, offset, len);
    scarlett_core::profile_scope!("publish_alias_ranges", ranges.len());
    if stream_notice() {
        scarlett_gpu::kernel_will_write_ranges(&ranges);
    } else {
        for (at, bytes) in ranges {
            scarlett_gpu::title_memory_written(at, bytes, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touched_pages_checks_overflow_and_bounds() {
        let pages = [16, 32, 48];
        assert_eq!(
            touched_pages(&pages, PAGE - 1, 2),
            Some((&pages[..2], PAGE + 1))
        );
        assert_eq!(touched_pages(&pages, 0, 0), Some((&pages[..0], 0)));
        assert_eq!(touched_pages(&pages, PAGE - 1, 0), Some((&pages[..0], PAGE - 1)));
        assert_eq!(touched_pages(&[], 7, 0), Some((&[][..], 7)));
        assert!(touched_pages(&pages, 0, 3 * PAGE + 1).is_none());
        assert!(touched_pages(&pages, usize::MAX, 2).is_none());
        assert!(pages_shown(&pages, usize::MAX, 2).is_empty());
        assert!(shown_at(&pages, usize::MAX, 2).is_empty());
    }

    #[test]
    fn empty_transfers_never_require_a_physical_page() {
        let pages = [0usize];
        for offset in [0, 1, PAGE - 1, PAGE, usize::MAX] {
            assert!(pages_known(&[], offset, 0));
            assert!(runs(&pages, offset, 0).unwrap().is_empty());
            assert!(pages_shown(&pages, offset, 0).is_empty());
            assert!(shown_at(&pages, offset, 0).is_empty());
            assert!(write_physical(&[], offset, &[]));
            assert!(page_window(&[], offset, 0).is_none());
        }
    }

    #[test]
    fn merge_adjacent_reuses_buffer_without_merging_overlaps() {
        let mut pieces = vec![(30, 2), (10, 5), (15, 5), (40, 4), (42, 4)];
        let ptr = pieces.as_ptr();
        merge_adjacent(&mut pieces);
        assert_eq!(pieces, [(10, 10), (30, 2), (40, 4), (42, 4)]);
        assert_eq!(pieces.as_ptr(), ptr);
        let mut empty = Vec::new();
        merge_adjacent(&mut empty);
        assert!(empty.is_empty());
    }
}
