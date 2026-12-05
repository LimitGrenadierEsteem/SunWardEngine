//! Reconcile registered buffer aliases at directory publication boundaries.
use super::*;
use std::collections::BTreeSet;

const MAX_DIRTY: usize = 4096;
#[derive(Default)]
struct Dirty {
    active: bool,
    all: bool,
    ranges: Vec<(u64, u64)>,
}
static DIRTY: Mutex<Dirty> = Mutex::new(Dirty {
    active: false,
    all: false,
    ranges: Vec::new(),
});

impl Dirty {
    fn note(&mut self, start: u64, end: u64) {
        if end <= start || !self.active || self.all {
            return;
        }
        if self.ranges.len() >= MAX_DIRTY {
            self.all = true;
            self.ranges.clear();
        } else {
            self.ranges.push((start / PAGE, (end - 1) / PAGE));
        }
    }
}

pub(crate) fn note_registry_change(start: u64, end: u64) {
    if end <= start {
        return;
    }
    DIRTY.lock().unwrap_or_else(|e| e.into_inner()).note(start, end);
}

#[cfg(test)]
mod dirty_tests {
    use super::*;

    #[test]
    fn exact_half_open_range_covers_all_intersecting_pages() {
        let mut dirty = Dirty { active: true, ..Default::default() };
        dirty.note(PAGE - 1, PAGE + 1);
        dirty.note(2 * PAGE, 3 * PAGE);
        assert_eq!(dirty.ranges, [(0, 1), (2, 2)]);
    }

    #[test]
    fn inactive_and_empty_changes_do_not_enqueue() {
        let mut dirty = Dirty::default();
        dirty.note(0, PAGE);
        dirty.active = true;
        dirty.note(PAGE, PAGE);
        dirty.note(PAGE, 0);
        assert!(dirty.ranges.is_empty());
        assert!(!dirty.all);
    }

    #[test]
    fn overflow_requires_full_reconciliation() {
        let mut dirty = Dirty { active: true, ..Default::default() };
        for _ in 0..MAX_DIRTY {
            dirty.note(0, PAGE);
        }
        dirty.note(PAGE, PAGE + 1);
        assert!(dirty.all);
        assert!(dirty.ranges.is_empty());
        dirty.note(0, PAGE);
        assert!(dirty.ranges.is_empty());
    }
}

impl Memory {
    pub(super) fn sync_registered_aliases(&mut self) {
        let (all, ranges) = {
            let mut dirty = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
            dirty.active = true;
            (
                std::mem::take(&mut dirty.all),
                std::mem::take(&mut dirty.ranges),
            )
        };
        let mut affected = BTreeSet::new();
        if all {
            affected.extend(self.registered_pages.keys().copied());
        } else {
            for (first, last) in ranges {
                affected.extend(
                    self.registered_pages
                        .range(first..=last)
                        .map(|(&page, _)| page),
                );
            }
        }
        for page in affected {
            self.recheck_registered_page(page);
        }
    }

    pub(super) fn recheck_registered_page(&mut self, page: u64) -> bool {
        let Some(&copy) = self.registered_pages.get(&page) else {
            return false;
        };
        let same = self.copies.get(copy).is_some_and(|backing| {
            crate::shadow::peek(page * PAGE, PAGE).is_some_and(|now| now.id() == backing.id())
        });
        if same && self.copy_of(page) == Some(copy) {
            return true;
        }
        self.registered_pages.remove(&page);
        if self.copy_of(page) == Some(copy) {
            self.clear_page(page);
        }
        false
    }

    pub(super) fn publish_registered_page(
        &mut self,
        page: u64,
        copy: usize,
        address: u64,
        writable: bool,
    ) -> bool {
        // A wider shadow may cover an independently registered sub-buffer.
        // Publish only the exact currently selected backing for this page.
        if !self.copies.get(copy).is_some_and(|backing| {
            crate::shadow::peek(page * PAGE, PAGE).is_some_and(|now| now.id() == backing.id())
        }) || !self.publish_page(page, copy, address, writable)
        {
            return false;
        }
        self.registered_pages.insert(page, copy);
        true
    }
}
