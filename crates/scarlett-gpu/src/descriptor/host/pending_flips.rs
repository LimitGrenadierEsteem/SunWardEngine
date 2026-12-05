//! Deferred descriptor publication and indexed pending-list tracking.
use std::sync::Mutex;

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
pub(super) struct Flip {
    /// The submission to wait for.
    pub(super) after: u64,
    /// The heap (its unique incarnation ID), the slot, where its record is and which
    /// record it was.
    pub(super) heap: u64,
    pub(super) index: u32,
    pub(super) handle: u64,
    pub(super) key: u64,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    pub(super) late: Option<u64>,
}

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    pub(super) id: u64,
    pub(crate) origin: (usize, u64),
    pub(super) flip: Flip,
}

impl PendingListFlip {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }
}

pub(super) static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);
pub(super) static PENDING_LIST_FLIPS: Mutex<PendingFlips> = Mutex::new(PendingFlips::new());
pub(super) static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(super) fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = pending.take(id)?;
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

pub(super) fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

/// Small lists keep the cheap linear scan. Large lists keep an ID-to-position
/// index until empty. Every mutation remains under the existing mutex.
const INDEX_AT: usize = 256;
type Positions =
    std::collections::HashMap<u64, usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>;

pub(super) struct PendingFlips {
    entries: Vec<PendingListFlip>,
    positions: Option<Positions>,
}
impl PendingFlips {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            positions: None,
        }
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn iter(&self) -> std::slice::Iter<'_, PendingListFlip> {
        self.entries.iter()
    }

    #[inline]
    pub(super) fn push(&mut self, entry: PendingListFlip) {
        if let Some(positions) = &mut self.positions {
            debug_assert!(!positions.contains_key(&entry.id));
            positions.insert(entry.id, self.entries.len());
        }
        self.entries.push(entry);
    }

    #[cold]
    fn index(&mut self) {
        let mut positions =
            Positions::with_capacity_and_hasher(self.entries.len(), Default::default());
        positions.extend(self.entries.iter().enumerate().map(|(i, p)| (p.id, i)));
        self.positions = Some(positions);
    }

    #[inline]
    fn take(&mut self, id: u64) -> Option<PendingListFlip> {
        if self.positions.is_none() {
            if self.entries.len() < INDEX_AT {
                let at = self.entries.iter().position(|p| p.id == id)?;
                return Some(self.entries.swap_remove(at));
            }
            self.index();
        }
        let positions = self.positions.as_mut().expect("pending flip index");
        let at = positions.remove(&id)?;
        let entry = self.entries.swap_remove(at);
        if let Some(moved) = self.entries.get(at) {
            *positions.get_mut(&moved.id).expect("pending flip index") = at;
        }
        if self.entries.is_empty() {
            self.positions = None;
        }
        Some(entry)
    }

    /// Keep surviving entries in their original order, as partition did.
    /// No temporary array of survivors and no work to rebuild the index
    /// when this heap had no pending entries.
    pub(super) fn take_heap(&mut self, heap: u64) -> Vec<PendingListFlip> {
        let mine: Vec<_> = self
            .entries
            .extract_if(.., |p| p.flip.heap == heap)
            .collect();
        if !mine.is_empty() {
            self.reindex();
        }
        mine
    }

    /// Drop entries for a retired heap without disturbing survivors.
    pub(super) fn retain(&mut self, keep: impl FnMut(&PendingListFlip) -> bool) {
        let before = self.entries.len();
        self.entries.retain(keep);
        if self.entries.len() != before {
            self.reindex();
        }
    }

    fn reindex(&mut self) {
        if self.entries.is_empty() {
            self.positions = None;
        } else if let Some(positions) = &mut self.positions {
            positions.clear();
            positions.extend(self.entries.iter().enumerate().map(|(i, p)| (p.id, i)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn item(id: u64, heap: u64) -> PendingListFlip {
        PendingListFlip {
            id,
            origin: (0, 0),
            flip: Flip {
                after: 0,
                heap,
                index: id as u32,
                handle: 0,
                key: 1,
                late: None,
            },
        }
    }
    #[test]
    fn indexed_and_linear_paths_match_previous_order() {
        let mut q = PendingFlips::new();
        let mut reference = Vec::<(u64, u64)>::new();
        let mut seed = 17u64;
        for id in 1..=12000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let heap = (seed >> 32) % 7;
            q.push(item(id, heap));
            reference.push((id, heap));
            if id % 3 == 0 {
                let target = (seed >> 16) % id + 1;
                let old = reference
                    .iter()
                    .position(|p| p.0 == target)
                    .map(|i| reference.swap_remove(i));
                let new = q.take(target).map(|p| (p.id, p.flip.heap));
                assert_eq!(new, old);
            }
            if id % 127 == 0 {
                let (mine, rest): (Vec<_>, Vec<_>) =
                    reference.into_iter().partition(|p| p.1 == heap);
                reference = rest;
                let extracted = q
                    .take_heap(heap)
                    .into_iter()
                    .map(|p| (p.id, p.flip.heap))
                    .collect::<Vec<_>>();
                assert_eq!(extracted, mine);
                for (id, heap) in mine {
                    q.push(item(id, heap));
                    reference.push((id, heap));
                }
            }
            assert_eq!(q.len(), reference.len());
            assert!(
                q.iter()
                    .map(|p| (p.id, p.flip.heap))
                    .eq(reference.iter().copied())
            );
        }
        for (id, _) in reference {
            assert_eq!(q.take(id).unwrap().id, id);
            assert!(q.take(id).is_none());
        }
        assert_eq!(q.len(), 0);
        assert!(q.positions.is_none());
    }
    #[test]
    fn retired_heap_removal_repairs_index_and_keeps_survivors() {
        let mut q = PendingFlips::new();
        for id in 0..1024 {
            q.push(item(id, id % 3));
        }
        assert_eq!(q.take(0).unwrap().id, 0);
        let expected: Vec<_> = q
            .iter()
            .filter(|p| p.flip.heap != 1)
            .map(|p| p.id)
            .collect();
        q.retain(|p| p.flip.heap != 1);
        assert!(q.iter().map(|p| p.id).eq(expected.iter().copied()));
        assert!(q.take(1).is_none());
        for id in expected {
            assert_eq!(q.take(id).unwrap().id, id);
        }
        assert!(q.positions.is_none());
    }
    #[test]
    fn small_queue_does_not_allocate_index() {
        let mut q = PendingFlips::new();
        for id in 0..INDEX_AT as u64 - 1 {
            q.push(item(id, 1));
        }
        assert!(q.positions.is_none());
        assert_eq!(q.take_heap(3).len(), 0);
        assert_eq!(q.take_heap(1).len(), INDEX_AT - 1);
        assert_eq!(q.len(), 0);
    }
}
