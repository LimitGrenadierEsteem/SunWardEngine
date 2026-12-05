//! arena mapping for the native memory manager.
use super::*;

impl Memory {
    /// Gives `page` a place, if it has none and the memory is the title's;
    /// whether it has one then.
    pub(super) fn map(&mut self, page: u64) -> bool {
        if self.copy_of(page).is_some() {
            if !self.registered_pages.contains_key(&page) || self.recheck_registered_page(page) {
                return true;
            }
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&shadow.id());
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, _) = shadow.span();
                let Some(mut at) = first.checked_next_multiple_of(PAGE) else {
                    return false;
                };
                let Some(end) = at.checked_add(self.views[n].len) else {
                    return false;
                };
                while at < end && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    if self.entry_words_at(at / PAGE)[0] == 0 {
                        self.publish_registered_page(at / PAGE, n, at, false);
                    }
                    at += PAGE;
                }
            }
            if self.entry_words_at(page)[0] == 0 {
                return self.publish_registered_page(page, n, start, false);
            }
            return self.copy_of(page).is_some();
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                if self.publish_page(page, n, start, true) {
                    self.windows += 1;
                    return true;
                }
            }
            return false;
        }
        self.reclaim_pages();
        if self.pages.len() + self.page_epochs.pending() >= MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    MOST,
                    "title memory by address: no more pages are taken; others read zeros"
                )
            });
            return false;
        }
        if let Some((copy, at)) = self.free.pop() {
            return self.hold(page, at, copy);
        }
        if !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy)
    }

    /// Another arena's pages.
    pub(super) fn another(&mut self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let adaptive = adaptive_arenas();
        let size = arena_size(
            adaptive,
            adaptive && arena_pressure(),
            crate::residency::shared_headroom(),
        );
        if size < ARENA {
            ARENA_STATS[0].fetch_add(1, Relaxed);
        }
        let (reservation, shadow) = if crate::resource::pc_native_profile::unified_memory() == Some(false) {
            let Some(shadow) = crate::shadow::native_arena(size) else { return false; };
            (None, shadow)
        } else {
            let Some(reservation) = crate::upload::PendingReserve::new(size as usize) else {
                return false;
            };
            let Some(shadow) =
                crate::shadow::by_address_unpublished(reservation.address() as u64, size)
            else {
                return false;
            };
            (Some(reservation), shadow)
        };
        let Some(n) = self.number(shadow.clone()) else {
            return false;
        };
        // Private arenas use byte offsets, not fabricated title pointers.
        let at = reservation.map_or(0, |r| r.publish());
        crate::shadow::publish_address_copy(&shadow);
        self.arenas.push((n, at));
        // The lowest first.
        self.free.extend(
            (0..(size / PAGE) as usize)
                .rev()
                .map(|i| (n, at + i * PAGE as usize)),
        );
        ARENA_STATS[1].fetch_add(size, Relaxed);
        true
    }
}
