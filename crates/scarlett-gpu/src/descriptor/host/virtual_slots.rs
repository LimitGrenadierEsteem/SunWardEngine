//! Guest descriptor residency without physical-slot aliasing.
//!
//! The CPU map and every GPU-visible snapshot own leases. Replacing or
//! invalidating a guest entry therefore cannot recycle a slot until every
//! older snapshot and unfinished publication has released it. A native
//! descriptor must be written into a freshly reserved lease before publish().
//! The caller holds each immutable Snapshot through GPU completion, and
//! serializes changes to VirtualSlots (normally with the owning heap's lock).
//! Dynamic descriptor tables and the null descriptor are outside this pool.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(crate) const MAX_GUEST_DESCRIPTORS: u32 = 1 << 21;
const UNOWNED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Error {
    GuestCountTooLarge {
        requested: u32,
    },
    InvalidLayout {
        capacity: u32,
        null_slot: u32,
    },
    GuestOutOfBounds {
        index: u32,
        count: u32,
    },
    ForeignLease,
    AliasedLease {
        physical: u32,
        owner: u32,
        requested: u32,
    },
    RetiredLease,
    EpochExhausted,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::GuestCountTooLarge { requested } => {
                write!(
                    f,
                    "guest descriptor count {requested} exceeds {MAX_GUEST_DESCRIPTORS}"
                )
            }
            Self::InvalidLayout {
                capacity,
                null_slot,
            } => {
                write!(
                    f,
                    "resident capacity {capacity} does not precede null slot {null_slot}"
                )
            }
            Self::GuestOutOfBounds { index, count } => {
                write!(f, "guest descriptor {index} is outside 0..{count}")
            }
            Self::ForeignLease => f.write_str("descriptor lease belongs to another heap"),
            Self::AliasedLease {
                physical,
                owner,
                requested,
            } => {
                write!(
                    f,
                    "physical slot {physical} belongs to guest {owner}, not {requested}"
                )
            }
            Self::RetiredLease => f.write_str("retired descriptor lease cannot be republished"),
            Self::EpochExhausted => f.write_str("descriptor mapping epoch exhausted"),
        }
    }
}

impl std::error::Error for Error {}

#[derive(Default)]
struct FreeSlots {
    next: u32,
    returned: Vec<u32>,
}

struct Allocator {
    capacity: u32,
    free: Mutex<FreeSlots>,
    // Optional native keeper cleanup. Installed before the first reservation.
    retire: Option<Box<dyn Fn(u32) + Send + Sync>>,
}

impl Allocator {
    fn reserve(self: &Arc<Self>) -> Option<Arc<Lease>> {
        let index = {
            let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = free.returned.pop() {
                index
            } else if free.next < self.capacity {
                let index = free.next;
                free.next += 1;
                index
            } else {
                return None;
            }
        };
        Some(Arc::new(Lease {
            index,
            allocator: Arc::clone(self),
            published: AtomicBool::new(false),
        }))
    }

    fn free_count(&self) -> u32 {
        let free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        self.capacity - free.next + free.returned.len() as u32
    }
}

/// Exclusive physical descriptor residency. Clones pin the same descriptor;
/// they never constitute permission to overwrite it. Reserve another lease
/// for a changed descriptor, write it, and publish the replacement instead.
pub(crate) struct Lease {
    index: u32,
    allocator: Arc<Allocator>,
    published: AtomicBool,
}

impl Lease {
    pub(crate) fn index(&self) -> u32 {
        self.index
    }
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("index", &self.index)
            .finish_non_exhaustive()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Only this private constructor can create a lease, and Arc runs
        // Drop once, after the current map and every snapshot let it go.
        // Transfer the keeper before exposing the index to a new publisher.
        // Do not call native cleanup under the allocator's free-list lock.
        if let Some(retire) = &self.allocator.retire {
            retire(self.index);
        }
        self.allocator
            .free
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .returned
            .push(self.index);
    }
}

/// One heap's current guest mapping. Mutations need exclusive access, while
/// reserve() is independently thread-safe and may run beside other reserves.
pub(crate) struct VirtualSlots {
    allocator: Arc<Allocator>,
    slots: Vec<Option<Arc<Lease>>>,
    // The guest currently publishing each resident slot. Old snapshots may
    // still own leases whose current owner is UNOWNED.
    owners: Vec<u32>,
    null_slot: u32,
    mapped: u32,
    epoch: u64,
}

impl VirtualSlots {
    pub(crate) fn new(
        guest_count: u32,
        resident_capacity: u32,
        null_slot: u32,
    ) -> Result<Self, Error> {
        if guest_count > MAX_GUEST_DESCRIPTORS {
            return Err(Error::GuestCountTooLarge {
                requested: guest_count,
            });
        }
        if resident_capacity > null_slot || null_slot >= MAX_GUEST_DESCRIPTORS {
            return Err(Error::InvalidLayout {
                capacity: resident_capacity,
                null_slot,
            });
        }
        Ok(Self {
            allocator: Arc::new(Allocator {
                capacity: resident_capacity,
                free: Mutex::default(),
                retire: None,
            }),
            slots: vec![None; guest_count as usize],
            owners: vec![UNOWNED; resident_capacity as usize],
            null_slot,
            mapped: 0,
            epoch: 0,
        })
    }

    pub(crate) fn guest_count(&self) -> u32 {
        self.slots.len() as u32
    }
    pub(crate) fn capacity(&self) -> u32 {
        self.allocator.capacity
    }
    pub(crate) fn free_count(&self) -> u32 {
        self.allocator.free_count()
    }
    pub(crate) fn mapped_count(&self) -> u32 {
        self.mapped
    }
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Configure cleanup before any slot can escape this allocator.
    /// No replacement after a lease exists; that could mix ownership epochs.
    pub(super) fn install_retirement(
        &mut self,
        retire: impl Fn(u32) + Send + Sync + 'static,
    ) -> bool {
        let Some(a) = Arc::get_mut(&mut self.allocator) else {
            return false;
        };
        let free = a.free.get_mut().unwrap_or_else(|e| e.into_inner());
        if a.retire.is_some() || free.next != 0 || !free.returned.is_empty() {
            return false;
        }
        a.retire = Some(Box::new(retire));
        true
    }

    /// Reserve without changing any guest's published descriptor. Failure
    /// leaves the map intact. Drop an abandoned reservation to return it.
    pub(crate) fn reserve(&self) -> Option<Arc<Lease>> {
        self.allocator.reserve()
    }

    /// A clone pins the current descriptor even if the guest is rewritten.
    pub(crate) fn current(&self, guest: u32) -> Option<Arc<Lease>> {
        self.slots.get(guest as usize)?.as_ref().map(Arc::clone)
    }

    /// Borrow the populated entries of one bounded page. The caller holds
    /// the map lock; only leases retained by the final page need cloning.
    pub(crate) fn page_entries(
        &self,
        page: u32,
        entries: u32,
    ) -> impl Iterator<Item = (u32, &Arc<Lease>)> + Clone {
        let slice = if entries.is_power_of_two() {
            page.checked_mul(entries)
                .and_then(|start| {
                    let end = start.saturating_add(entries).min(self.guest_count());
                    self.slots.get(start as usize..end as usize)
                })
                .unwrap_or(&[])
        } else {
            &[]
        };
        slice
            .iter()
            .enumerate()
            .filter_map(|(offset, slot)| slot.as_ref().map(|lease| (offset as u32, lease)))
    }

    /// Pin only one mapping page for the CPU reference tests.
    #[cfg(test)]
    pub(crate) fn page(&self, page: u32, entries: u32) -> Vec<(u32, Arc<Lease>)> {
        self.page_entries(page, entries)
            .map(|(offset, lease)| (offset, Arc::clone(lease)))
            .collect()
    }

    /// Publish only after the native descriptor write has completed.
    /// Every validation precedes mutation, including the epoch increment.
    pub(crate) fn publish(&mut self, guest: u32, lease: Arc<Lease>) -> Result<(), Error> {
        let slot = self
            .slots
            .get(guest as usize)
            .ok_or(Error::GuestOutOfBounds {
                index: guest,
                count: self.guest_count(),
            })?;
        if !Arc::ptr_eq(&lease.allocator, &self.allocator) {
            return Err(Error::ForeignLease);
        }
        let owner = self.owners[lease.index as usize];
        if owner != UNOWNED && owner != guest {
            return Err(Error::AliasedLease {
                physical: lease.index,
                owner,
                requested: guest,
            });
        }
        if slot.as_ref().is_some_and(|old| Arc::ptr_eq(old, &lease)) {
            return Ok(());
        }
        if lease.published.load(Ordering::Acquire) {
            // The currently published identical lease was handled above.
            // An invalidated lease can remain pinned by old GPU snapshots;
            // it is not permission to publish that physical slot again.
            return Err(Error::RetiredLease);
        }
        let epoch = self.epoch.checked_add(1).ok_or(Error::EpochExhausted)?;
        lease.published.store(true, Ordering::Release);
        let old = self.slots[guest as usize].replace(lease);
        if let Some(old) = &old {
            self.owners[old.index as usize] = UNOWNED;
        } else {
            self.mapped += 1;
        }
        let physical = self.slots[guest as usize].as_ref().unwrap().index;
        self.owners[physical as usize] = guest;
        self.epoch = epoch;
        // Any GPU snapshot of the old descriptor still keeps its lease.
        drop(old);
        Ok(())
    }

    /// New snapshots read null; older snapshots retain their old descriptor.
    pub(crate) fn invalidate(&mut self, guest: u32) -> Result<(), Error> {
        let slot = self
            .slots
            .get(guest as usize)
            .ok_or(Error::GuestOutOfBounds {
                index: guest,
                count: self.guest_count(),
            })?;
        if slot.is_none() {
            return Ok(());
        }
        let epoch = self.epoch.checked_add(1).ok_or(Error::EpochExhausted)?;
        let old = self.slots[guest as usize].take().unwrap();
        self.owners[old.index as usize] = UNOWNED;
        self.mapped -= 1;
        self.epoch = epoch;
        drop(old);
        Ok(())
    }

    /// Dense reference snapshot for allocator/lifetime tests. Production
    /// builds immutable shared pages through page(), then a GPU directory.
    /// The final word represents every out-of-range guest index in this
    /// CPU reference model.
    pub(crate) fn snapshot(&self) -> Snapshot {
        let mut words = Vec::with_capacity(self.slots.len() + 2);
        let mut leases = Vec::with_capacity(self.mapped as usize);
        words.push(self.guest_count());
        for slot in &self.slots {
            if let Some(lease) = slot {
                words.push(lease.index);
                leases.push(Arc::clone(lease));
            } else {
                words.push(self.null_slot);
            }
        }
        words.push(self.null_slot);
        Snapshot {
            words: words.into_boxed_slice(),
            leases,
            epoch: self.epoch,
        }
    }
}

/// Immutable mapping words plus the physical descriptors they name.
/// Keep in Arc if several command lists use the same mapping version.
pub(crate) struct Snapshot {
    words: Box<[u32]>,
    leases: Vec<Arc<Lease>>,
    epoch: u64,
}

impl Snapshot {
    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }
    pub(crate) fn pinned_count(&self) -> usize {
        self.leases.len()
    }

    /// CPU equivalent of the shader's bounded mapping lookup. Clamp the
    /// guest index before adding one, so even u32::MAX cannot overflow.
    pub(crate) fn resolve(&self, guest: u32) -> u32 {
        let safe = guest.min(self.words[0]) as usize;
        self.words[safe + 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn page_snapshots_pin_only_their_own_descriptors_and_bound_the_last_page() {
        let mut map = VirtualSlots::new(1_245_184, 3, 999_999).unwrap();
        for guest in [0, 1024, 1_245_183] {
            let lease = map.reserve().unwrap();
            map.publish(guest, lease).unwrap();
        }
        let page = map.page(4863, 256);
        assert_eq!(page.len(), 1);
        assert_eq!(page[0].0, 255);
        assert!(map.page(4864, 256).is_empty());
        assert!(map.page(u32::MAX, 256).is_empty());
        assert!(map.page(0, 0).is_empty());
        assert!(map.page(0, u32::MAX).is_empty());
        map.invalidate(1_245_183).unwrap();
        assert_eq!(map.free_count(), 0);
        drop(page);
        assert_eq!(map.free_count(), 1);
        assert_eq!(map.page(0, 256).len(), 1);
        assert_eq!(map.page(4, 256).len(), 1);
        // A caller using another radix gets the same descriptor lease.
        assert_eq!(map.page(1, 1024).len(), 1);
    }

    #[test]
    fn all_1245184_guest_indices_are_representable_on_a_million_slot_heap() {
        const GUESTS: u32 = 1_245_184;
        const NULL: u32 = 999_999;
        const DYNAMIC: u32 = 1 << 18;
        const NULL_BANK: u32 = 1050;
        let mut map = VirtualSlots::new(GUESTS, NULL + 1 - NULL_BANK - DYNAMIC, NULL).unwrap();
        for guest in [0, 737_854, 737_855, 999_999, 1_000_000, GUESTS - 1] {
            let lease = map.reserve().unwrap();
            assert!(lease.index() < NULL + 1 - NULL_BANK - DYNAMIC);
            map.publish(guest, lease).unwrap();
        }
        let snapshot = map.snapshot();
        assert_eq!(snapshot.words().len(), GUESTS as usize + 2);
        assert_eq!(snapshot.words()[0], GUESTS);
        assert_eq!(snapshot.words().last(), Some(&NULL));
        assert_eq!(snapshot.resolve(GUESTS - 1), 5);
        assert_eq!(snapshot.resolve(GUESTS), NULL);
        assert_eq!(snapshot.resolve(u32::MAX), NULL);
        assert_eq!(snapshot.resolve(1), NULL);
        assert_eq!(snapshot.pinned_count(), 6);
        assert!(
            snapshot.words()[1..]
                .iter()
                .all(|&physical| physical < NULL + 1 - NULL_BANK - DYNAMIC || physical == NULL)
        );
        assert_eq!(map.capacity(), NULL + 1 - NULL_BANK - DYNAMIC);
    }

    #[test]
    fn guest_bounds_layout_and_alias_validation_preserve_the_old_map() {
        assert!(matches!(
            VirtualSlots::new(u32::MAX, 1, 2),
            Err(Error::GuestCountTooLarge { .. })
        ));
        assert!(matches!(
            VirtualSlots::new(1, 3, 2),
            Err(Error::InvalidLayout { .. })
        ));
        assert!(matches!(
            VirtualSlots::new(1, u32::MAX, u32::MAX),
            Err(Error::InvalidLayout { .. })
        ));
        let mut map = VirtualSlots::new(2, 2, 9).unwrap();
        let lease = map.reserve().unwrap();
        map.publish(0, Arc::clone(&lease)).unwrap();
        let before = map.snapshot();
        assert_eq!(
            map.publish(1, Arc::clone(&lease)),
            Err(Error::AliasedLease {
                physical: lease.index(),
                owner: 0,
                requested: 1
            })
        );
        assert_eq!(
            map.publish(2, Arc::clone(&lease)),
            Err(Error::GuestOutOfBounds { index: 2, count: 2 })
        );
        assert_eq!(
            map.publish(u32::MAX, Arc::clone(&lease)),
            Err(Error::GuestOutOfBounds {
                index: u32::MAX,
                count: 2
            })
        );
        assert_eq!(
            map.invalidate(u32::MAX),
            Err(Error::GuestOutOfBounds {
                index: u32::MAX,
                count: 2
            })
        );
        let foreign = VirtualSlots::new(2, 2, 9).unwrap().reserve().unwrap();
        assert_eq!(map.publish(0, foreign), Err(Error::ForeignLease));
        assert_eq!(map.snapshot().words(), before.words());
        assert_eq!(map.epoch(), before.epoch());
        assert_eq!(map.mapped_count(), 1);
        map.publish(0, lease).unwrap();
        assert_eq!(map.epoch(), before.epoch());
        map.invalidate(1).unwrap();
        assert_eq!(map.epoch(), before.epoch());
    }

    #[test]
    fn copy_on_write_snapshots_pin_slots_until_the_last_owner_is_dropped() {
        let mut map = VirtualSlots::new(3, 2, 5).unwrap();
        let first = map.reserve().unwrap();
        let first_index = first.index();
        map.publish(2, first).unwrap();
        let a = Arc::new(map.snapshot());
        let a2 = Arc::clone(&a);
        let replacement = map.reserve().unwrap();
        let replacement_index = replacement.index();
        assert_ne!(replacement_index, first_index);
        map.publish(2, replacement).unwrap();
        let b = map.snapshot();
        assert_eq!(a.resolve(2), first_index);
        assert_eq!(b.resolve(2), replacement_index);
        assert!(map.reserve().is_none());
        drop(a);
        assert!(map.reserve().is_none());
        drop(a2);
        assert_eq!(map.free_count(), 1);
        let recycled = map.reserve().unwrap();
        assert_eq!(recycled.index(), first_index);
        map.invalidate(2).unwrap();
        assert_eq!(map.snapshot().resolve(2), 5);
        assert_eq!(b.resolve(2), replacement_index);
        assert!(map.reserve().is_none());
        drop(b);
        let returned = map.reserve().unwrap();
        assert_eq!(returned.index(), replacement_index);
        drop((returned, recycled));
        assert_eq!(map.free_count(), 2);
    }

    #[test]
    fn unpublished_reservations_and_exhaustion_do_not_change_mappings() {
        let mut map = VirtualSlots::new(5, 2, 4).unwrap();
        let first = map.reserve().unwrap();
        map.publish(4, first).unwrap();
        let before = map.snapshot();
        let abandoned = map.reserve().unwrap();
        assert!(map.reserve().is_none());
        assert_eq!(map.snapshot().words(), before.words());
        assert_eq!(map.epoch(), before.epoch());
        drop(abandoned);
        assert_eq!(map.free_count(), 1);
        let replacement = map.reserve().unwrap();
        map.publish(4, replacement).unwrap();
        assert_eq!(before.resolve(4), 0);
        assert!(map.reserve().is_none());
        drop(before);
        assert_eq!(map.free_count(), 1);
    }

    #[test]
    fn every_resident_slot_stays_before_the_dynamic_range_and_null() {
        const NULL: u32 = 999_999;
        const DYNAMIC: u32 = 262_144;
        const NULL_BANK: u32 = 1050;
        const CAPACITY: u32 = NULL + 1 - NULL_BANK - DYNAMIC;
        let map = VirtualSlots::new(1, CAPACITY, NULL).unwrap();
        let leases: Vec<_> = (0..CAPACITY)
            .map(|expected| {
                let lease = map.reserve().unwrap();
                assert_eq!(lease.index(), expected);
                assert!(lease.index() < CAPACITY);
                lease
            })
            .collect();
        assert_eq!(map.free_count(), 0);
        assert!(map.reserve().is_none());
        assert_eq!(map.epoch(), 0);
        drop(leases);
        assert_eq!(map.free_count(), CAPACITY);
    }

    #[test]
    fn current_lease_pin_survives_invalidation_without_a_snapshot() {
        let mut map = VirtualSlots::new(2, 1, 3).unwrap();
        let lease = map.reserve().unwrap();
        map.publish(1, lease).unwrap();
        let pin = map.current(1).unwrap();
        assert!(map.current(0).is_none());
        assert!(map.current(2).is_none());
        assert!(map.current(u32::MAX).is_none());
        map.invalidate(1).unwrap();
        assert_eq!(map.mapped_count(), 0);
        assert!(map.reserve().is_none());
        drop(pin);
        assert_eq!(map.free_count(), 1);
    }

    #[test]
    fn empty_heaps_and_zero_residency_have_a_safe_null_sentinel() {
        let empty = VirtualSlots::new(0, 0, 0).unwrap();
        assert!(empty.reserve().is_none());
        assert_eq!(empty.snapshot().words(), &[0, 0]);
        assert_eq!(empty.snapshot().resolve(u32::MAX), 0);
        let mut map = VirtualSlots::new(MAX_GUEST_DESCRIPTORS, 0, 999_999).unwrap();
        assert!(map.reserve().is_none());
        map.invalidate(MAX_GUEST_DESCRIPTORS - 1).unwrap();
        let snapshot = map.snapshot();
        assert_eq!(snapshot.resolve(MAX_GUEST_DESCRIPTORS - 1), 999_999);
        assert_eq!(snapshot.resolve(u32::MAX), 999_999);
        assert_eq!(snapshot.pinned_count(), 0);
    }

    #[test]
    fn snapshots_outlive_the_mapping_and_epoch_overflow_is_transactional() {
        let mut map = VirtualSlots::new(2, 2, 3).unwrap();
        let first = map.reserve().unwrap();
        map.publish(0, first).unwrap();
        map.epoch = u64::MAX;
        let snapshot = map.snapshot();
        let other = map.reserve().unwrap();
        assert_eq!(map.publish(0, other), Err(Error::EpochExhausted));
        assert_eq!(map.invalidate(0), Err(Error::EpochExhausted));
        assert_eq!(map.snapshot().words(), snapshot.words());
        assert_eq!(map.free_count(), 1);
        drop(map);
        assert_eq!(snapshot.resolve(0), 0);
        assert_eq!(snapshot.resolve(1), 3);
        assert_eq!(snapshot.pinned_count(), 1);
    }

    #[test]
    fn concurrent_reservations_never_alias_live_leases() {
        const THREADS: usize = 8;
        const EACH: usize = 128;
        const CAPACITY: u32 = (THREADS * EACH) as u32;
        let map = Arc::new(VirtualSlots::new(1, CAPACITY, CAPACITY + 1).unwrap());
        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let threads: Vec<_> = (0..THREADS)
            .map(|_| {
                let map = Arc::clone(&map);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    (0..EACH)
                        .map(|_| map.reserve().unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let leases: Vec<_> = threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect();
        let unique: BTreeSet<_> = leases.iter().map(|lease| lease.index()).collect();
        assert_eq!(unique.len(), CAPACITY as usize);
        assert_eq!(unique.first(), Some(&0));
        assert_eq!(unique.last(), Some(&(CAPACITY - 1)));
        assert_eq!(map.free_count(), 0);
        assert!(map.reserve().is_none());
        drop(leases);
        assert_eq!(map.free_count(), CAPACITY);
    }

    #[test]
    fn randomized_copy_on_write_lifetimes_match_live_snapshot_ownership() {
        const GUESTS: u32 = 31;
        const CAPACITY: u32 = 47;
        const NULL: u32 = 63;
        let mut map = VirtualSlots::new(GUESTS, CAPACITY, NULL).unwrap();
        let mut snapshots: Vec<(Snapshot, Vec<u32>)> = Vec::new();
        let mut held: Vec<Arc<Lease>> = Vec::new();
        let mut rng = 0x7f4a_7c15u32;
        for _ in 0..20_000 {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let guest = (rng >> 8) % GUESTS;
            match rng % 7 {
                0 | 1 | 2 => {
                    let before = map.epoch();
                    if let Some(lease) = map.reserve() {
                        map.publish(guest, lease).unwrap();
                        assert_eq!(map.epoch(), before + 1);
                    } else {
                        assert_eq!(map.epoch(), before);
                    }
                }
                3 => {
                    map.invalidate(guest).unwrap();
                }
                4 if snapshots.len() < 7 => {
                    let snapshot = map.snapshot();
                    let expected = snapshot.words().to_vec();
                    snapshots.push((snapshot, expected));
                }
                5 if !snapshots.is_empty() => {
                    snapshots.swap_remove((rng >> 16) as usize % snapshots.len());
                }
                _ => {
                    if held.len() < 5
                        && let Some(lease) = map.reserve()
                    {
                        held.push(lease);
                    } else if !held.is_empty() {
                        held.swap_remove((rng >> 16) as usize % held.len());
                    }
                }
            }
            // Same physical index may appear in several snapshots only
            // when every appearance pins exactly the same Arc<Lease>.
            let mut resident: BTreeMap<u32, *const Lease> = BTreeMap::new();
            let mut check = |lease: &Arc<Lease>| {
                assert!(lease.index() < CAPACITY);
                let identity = Arc::as_ptr(lease);
                if let Some(previous) = resident.insert(lease.index(), identity) {
                    assert_eq!(previous, identity);
                }
            };
            let mut current = BTreeSet::new();
            for lease in map.slots.iter().flatten() {
                assert!(current.insert(lease.index()));
                check(lease);
            }
            assert_eq!(current.len(), map.mapped_count() as usize);
            for (snapshot, expected) in &snapshots {
                assert_eq!(snapshot.words(), expected.as_slice());
                assert_eq!(snapshot.resolve(u32::MAX), NULL);
                for lease in &snapshot.leases {
                    check(lease);
                }
            }
            for lease in &held {
                check(lease);
            }
            assert_eq!(map.free_count() + resident.len() as u32, CAPACITY);
        }
        drop((snapshots, held));
        for guest in 0..GUESTS {
            map.invalidate(guest).unwrap();
        }
        assert_eq!(map.free_count(), CAPACITY);
        assert_eq!(map.mapped_count(), 0);
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::*;
    #[test]
    fn retired_lease_cannot_return_to_current_map() {
        let mut map = VirtualSlots::new(2, 2, 9).unwrap();
        let lease = map.reserve().unwrap();
        map.publish(0, lease.clone()).unwrap();
        let snapshot = map.snapshot();
        map.invalidate(0).unwrap();
        let epoch = map.epoch();
        assert_eq!(map.publish(0, lease.clone()), Err(Error::RetiredLease));
        assert_eq!(map.publish(1, lease.clone()), Err(Error::RetiredLease));
        assert_eq!(map.epoch(), epoch);
        assert_eq!(snapshot.resolve(0), lease.index());
        assert_eq!(map.mapped_count(), 0);
    }
    #[test]
    fn cleanup_runs_once_after_the_last_snapshot_before_reuse() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut map = VirtualSlots::new(2, 1, 9).unwrap();
        let e = events.clone();
        assert!(map.install_retirement(move |i| e.lock().unwrap().push(i)));
        assert!(!map.install_retirement(|_| panic!("replaced callback")));
        let lease = map.reserve().unwrap();
        map.publish(0, lease).unwrap();
        let snapshot = Arc::new(map.snapshot());
        let replay = snapshot.clone();
        map.invalidate(0).unwrap();
        drop(snapshot);
        assert!(map.reserve().is_none());
        assert!(events.lock().unwrap().is_empty());
        drop(replay);
        assert_eq!(*events.lock().unwrap(), vec![0]);
        let replacement = map.reserve().unwrap();
        assert_eq!(replacement.index(), 0);
        drop(replacement);
        assert_eq!(*events.lock().unwrap(), vec![0, 0]);
    }
    #[test]
    fn retiring_slot_is_not_available_during_cleanup() {
        let began = Arc::new(std::sync::Barrier::new(2));
        let end = Arc::new(std::sync::Barrier::new(2));
        let mut map = VirtualSlots::new(1, 1, 9).unwrap();
        let b = began.clone();
        let e = end.clone();
        assert!(map.install_retirement(move |_| {
            b.wait();
            e.wait();
        }));
        let lease = map.reserve().unwrap();
        let worker = std::thread::spawn(move || drop(lease));
        began.wait();
        assert_eq!(map.free_count(), 0);
        assert!(map.reserve().is_none());
        end.wait();
        worker.join().unwrap();
        assert_eq!(map.free_count(), 1);
    }
    #[test]
    fn cannot_attach_cleanup_after_a_reservation() {
        let mut map = VirtualSlots::new(1, 1, 9).unwrap();
        let lease = map.reserve().unwrap();
        assert!(!map.install_retirement(|_| {}));
        drop(lease);
        assert!(!map.install_retirement(|_| {}));
    }
}
