//! Title buffer registry and generation-checked lookup cache.
use super::Shadow;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) struct Entry {
    pub(super) end: u64,
    pub(super) shadow: Option<Arc<Shadow>>,
    // The guest heap is retained by every live placed resource. Never
    // infer this identity from a CPU address alone.
    pub(super) placement: Option<(usize, u64)>,
}

/// A live enclosing registration can provide the native allocation for
/// a subview only when the heap identity and the byte coordinates agree.
pub(super) fn placed_contains(parent_start: u64, parent: &Entry, child_start: u64, child: &Entry) -> bool {
    let (Some((a, ao)), Some((b, bo))) = (parent.placement, child.placement) else { return false; };
    a == b && parent_start <= child_start && child_start < child.end
        && child.end <= parent.end
        && ao.checked_add(child_start - parent_start) == Some(bo)
        && bo.checked_add(child.end - child_start).is_some()
}

/// An existing owner must cover the whole requested logical extent.
/// Never silently rebind a published, different overlapping allocation.
pub(super) fn placed_parent(
    map: &BTreeMap<(u64, usize), Entry>, start: u64, entry: &Entry,
) -> Option<((u64, usize), Option<Arc<Shadow>>)> {
    entry.placement?;
    let lower = entry.end.saturating_sub(MAX_REGISTERED_SPAN.load(Ordering::Relaxed));
    if lower > start { return None; }
    let mut candidates: Vec<_> = map.range((lower, 0)..=(start, usize::MAX))
        .filter(|(k, p)| placed_contains(k.0, p, start, entry))
        .collect();
    // Prefer a live backing, then the widest enclosing registration. A
    // previously allocated nested resource is never migrated here.
    candidates.sort_unstable_by_key(|(k, p)| (p.shadow.is_none(), std::cmp::Reverse(p.end - k.0)));
    for (key, parent) in candidates {
        let conflicting = map.range(registered_candidates(key.0, parent.end))
            .any(|(k, p)| {
                k.0 < parent.end && key.0 < p.end
                    && p.placement.is_some_and(|(heap, _)| Some(heap) == parent.placement.map(|(h, _)| h))
                    && p.shadow.as_ref().is_some_and(|s| parent.shadow.as_ref().is_none_or(|old| !Arc::ptr_eq(s, old)))
            });
        if !conflicting {
            return Some((*key, parent.shadow.clone()));
        }
    }
    None
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> =
    std::sync::RwLock::new(BTreeMap::new());

pub(super) fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

// A conservative upper bound on the length of any registered buffer.
// Updated under the registry write lock before publication; never reduced
// while an older entry could still be present. This bounds containment
// lookup by geometry, not an arbitrary number of neighboring objects.
static MAX_REGISTERED_SPAN: AtomicU64 = AtomicU64::new(0);

fn containing_in<V>(
    map: &BTreeMap<(u64, usize), V>,
    address: u64,
    end: u64,
    max_span: u64,
    end_of: impl Fn(&V) -> u64,
) -> Option<(&(u64, usize), &V)> {
    if end < address {
        return None;
    }
    let lower = end.saturating_sub(max_span);
    if lower > address {
        return None;
    }
    map.range((lower, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, entry)| end_of(entry) >= end)
}

/// Preserve the innermost registration, even when many shorter aliases
/// precede it. Caller holds the registry read or write lock.
pub(super) fn containing(
    map: &BTreeMap<(u64, usize), Entry>,
    address: u64,
    end: u64,
) -> Option<(&(u64, usize), &Entry)> {
    containing_in(map, address, end, MAX_REGISTERED_SPAN.load(Ordering::Relaxed), |e| e.end)
}

/// Bounds are derived from registered extents, not a limit on the
/// number of neighbors. An allocation starting much earlier may overlap.
pub(super) fn registered_candidates(
    start: u64, end: u64,
) -> std::ops::Range<(u64, usize)> {
    let lower = start.saturating_sub(MAX_REGISTERED_SPAN.load(Ordering::Relaxed));
    (lower.min(end), 0)..(end, 0)
}

#[cfg(test)]
mod containment_tests {
    use super::*;
    #[test]
    fn placed_subview_requires_same_heap_and_exact_physical_coordinates() {
        let entry = |end, heap, offset| Entry { end, placement: Some((heap, offset)), shadow: None };
        let parent = entry(0x9000, 7, 0x2000);
        let child = entry(0x5000, 7, 0x4000);
        assert!(placed_contains(0x1000, &parent, 0x3000, &child));
        assert!(placed_contains(0x1000, &parent, 0x1000, &parent));
        assert!(!placed_contains(0x1000, &parent, 0x3000, &entry(0x5000, 8, 0x4000)));
        assert!(!placed_contains(0x1000, &parent, 0x3000, &entry(0x5000, 7, 0x4001)));
        assert!(!placed_contains(0x1000, &parent, 0x3000, &entry(0xa000, 7, 0x4000)));
        assert!(!placed_contains(0x1000, &parent, 0x3000, &entry(0x3000, 7, 0x4000)));
        assert!(!placed_contains(0x1000, &entry(0x9000, 7, u64::MAX), 0x3000, &child));
    }

    #[test]
    fn longer_live_owner_is_not_hidden_by_many_short_aliases() {
        let mut map = BTreeMap::new();
        map.insert((0x1000, 1usize), 0x9000u64);
        for i in 0..256usize {
            map.insert((0x2000 + i as u64 * 8, i + 2), 0x3000);
        }
        let found = containing_in(&map, 0x2800, 0x3800, 0x8000, |e| *e).unwrap();
        assert_eq!(*found.0, (0x1000, 1));
        assert_eq!(containing_in(&map, 0x2800, 0x2810, 0x8000, |e| *e).unwrap().0.0, 0x27f8);
        assert!(containing_in(&map, 0x2800, 0xa000, 0x8000, |e| *e).is_none());
        assert!(containing_in(&map, 0x2800, 0x2801, 0, |e| *e).is_none());
        assert!(containing_in(&map, 0x2800, 0x2700, 0x8000, |e| *e).is_none());
    }
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`SCARLETT_QUICK_FIND=0`: not).
pub(super) fn quick_find() -> bool {
    crate::toggled!("SCARLETT_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
pub(super) fn found(address: u64, len: u64) -> Option<(Arc<Shadow>, u64)> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, logical_end, shadow) = f.get(found_at(address, len))?;
        if (*a, *n, *at) != (address, len, changed) { return None; }
        Some((shadow.upgrade()?, *logical_end))
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
pub(super) fn remember(address: u64, len: u64, changed: u64, logical_end: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, logical_end, Arc::downgrade(shadow));
    });
}

pub(super) fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    register_impl(resource, start, len, None);
}

/// Nested or equal extents of a retained heap allocation can share the
/// native backing without changing any registered logical resource bounds.
pub(crate) fn register_placed(resource: usize, start: u64, len: u64, heap: usize, offset: u64) {
    register_impl(resource, start, len, Some((heap, offset)));
}

fn register_impl(resource: usize, start: u64, len: u64, placement: Option<(usize, u64)>) {
    let Some(end) = start.checked_add(len) else {
        return;
    };
    let mut map = buffers();
    // Re-registering the same live logical owner and extent is idempotent.
    // In particular, do not discard its already published D3D12 resource.
    if map.get(&(start, resource)).is_some_and(|entry|
        entry.end == end && entry.placement == placement) {
        return;
    }
    MAX_REGISTERED_SPAN.fetch_max(len, Ordering::Relaxed);
    let mut entry = Entry { end, shadow: None, placement };
    if crate::resource::pc_native_profile::unified_memory() == Some(false)
        && placement.is_some()
    {
        entry.shadow = placed_parent(&map, start, &entry).and_then(|(_, shadow)| shadow);
    }
    let replaced = map.insert((start, resource), entry);
    // Notify under the registry write lock. The alias reconciler drains
    // notifications before taking a registry read lock, never while holding
    // the notification mutex.
    let affected_end = replaced.as_ref().map_or(end, |old| old.end.max(end));
    crate::memory::note_registry_change(start, affected_end);
    drop(map);
    drop(replaced);
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    let removed = map.remove(&(start, resource));
    if let Some(entry) = &removed {
        crate::memory::note_registry_change(start, entry.end);
    }
    drop(map);
    drop(removed);
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    containing(&buffers_read(), address, address.checked_add(1)?)
        .map(|(k, e)| (k.0, e.end - k.0))
}

pub(super) fn registry_generation() -> u64 {
    BUFFERS_CHANGED.load(Ordering::SeqCst)
}
