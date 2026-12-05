//! Kernel reservation registry, independent of global GUARDS on release.
//! Insertions still require exclusive GUARDS to synchronize with protection
//! and mapping changes. All readers take GUARDS before the registry.
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
type Range = (usize, usize);
const INLINE: usize = 64;
struct Registry {
    slots: [Option<Range>; INLINE],
    overflow: Vec<Range>,
}
impl Registry {
    const fn new() -> Self {
        Self {
            slots: [None; INLINE],
            overflow: Vec::new(),
        }
    }
    fn insert(&mut self, r: Range) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.is_none()) {
            *slot = Some(r);
        } else {
            self.overflow.push(r);
        }
    }
    fn remove(&mut self, r: Range) -> bool {
        if let Some(slot) = self.slots.iter_mut().find(|s| **s == Some(r)) {
            *slot = None;
            true
        } else if let Some(i) = self.overflow.iter().position(|&x| x == r) {
            self.overflow.swap_remove(i);
            true
        } else {
            false
        }
    }
    fn contains(&self, block: usize) -> bool {
        self.slots
            .iter()
            .flatten()
            .chain(&self.overflow)
            .any(|&(first, last)| first <= block && block < last)
    }
}
static ACTIVE: Mutex<Registry> = Mutex::new(Registry::new());
static COUNT: AtomicUsize = AtomicUsize::new(0);
pub(super) fn insert(first: usize, last: usize) {
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    active.insert((first, last));
    COUNT.fetch_add(1, Ordering::Release);
}
pub(super) fn remove(first: usize, last: usize) {
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if active.remove((first, last)) {
        COUNT.fetch_sub(1, Ordering::Release);
    }
}
pub(super) fn contains(block: usize) -> bool {
    // Insertions hold exclusive GUARDS; a concurrent release only removes restrictions.
    COUNT.load(Ordering::Acquire) != 0
        && ACTIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(block)
}
#[cfg(test)]
#[test]
fn duplicates_overlap_and_overflow_remain_reserved() {
    let mut r = Registry::new();
    for _ in 0..INLINE + 2 {
        r.insert((10, 12));
    }
    r.insert((11, 13));
    for _ in 0..INLINE + 2 {
        assert!(r.contains(10));
        r.remove((10, 12));
    }
    assert!(!r.contains(10));
    assert!(r.contains(11) && r.contains(12));
    r.remove((11, 13));
    assert!(!r.contains(11));
}
