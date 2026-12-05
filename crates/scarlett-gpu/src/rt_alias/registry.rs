//! CPU-side reference model. Not wired to a physical RT allocator.
//! Only authoritative runtime adapters may supply the fence/descriptor proofs.
#![allow(dead_code)]
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct Range {
    pub heap: u64,
    pub offset: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Layout {
    pub device: u64,
    pub heap_type: u32,
    pub flags: u32,
    pub creation_node: u32,
    pub visible_nodes: u32,
    pub size: u64,
    pub alignment: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Owner {
    pub range: Range,
    pub generation: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct Timeline {
    pub device: u64,
    pub queue: u64,
    pub fence_epoch: u64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Error {
    Invalid,
    Overlap,
    Stale,
    Busy,
    UnknownFence,
    Removed,
    Overflow,
    Poisoned,
    Incompatible,
    Incomplete,
    WrongPhase,
}
type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Active,
    Sealed,
    Reserved,
    Activating(Timeline, u64),
    Quarantined,
}
struct Entry {
    layout: Layout,
    generation: u64,
    phase: Phase,
    recordings: BTreeSet<u64>,
    readbacks: BTreeSet<u64>,
    descriptors: BTreeSet<u64>,
    fences: BTreeMap<Timeline, u64>,
    descriptors_retired: bool,
}
impl Entry {
    fn new(layout: Layout, generation: u64, phase: Phase) -> Self {
        Self {
            layout,
            generation,
            phase,
            recordings: BTreeSet::new(),
            readbacks: BTreeSet::new(),
            descriptors: BTreeSet::new(),
            fences: BTreeMap::new(),
            descriptors_retired: false,
        }
    }
}
#[derive(Default)]
struct State {
    next: u64,
    entries: BTreeMap<Range, Entry>,
    completed: BTreeMap<Timeline, u64>,
    removed: BTreeSet<u64>,
}
impl State {
    fn id(&mut self) -> Result<u64> {
        self.next = self.next.checked_add(1).ok_or(Error::Overflow)?;
        Ok(self.next)
    }
    fn entry(&mut self, o: Owner) -> Result<&mut Entry> {
        let e = self.entries.get_mut(&o.range).ok_or(Error::Stale)?;
        if e.generation != o.generation {
            return Err(Error::Stale);
        }
        if self.removed.contains(&e.layout.device) {
            return Err(Error::Removed);
        }
        Ok(e)
    }
}
#[derive(Default)]
pub(super) struct Registry(Mutex<State>);
/// A descriptor's allocation-generation pin; cloned or copied descriptors
/// must obtain independent pins (or share an owning Arc at the caller).
/// Dropping a pin does not certify GPU completion; recording/fence pins
/// must remain independently registered.
pub(super) struct DescriptorLease<'a> {
    registry: &'a Registry,
    owner: Owner,
    id: u64,
}
impl Drop for DescriptorLease<'_> {
    fn drop(&mut self) {
        if self.registry.end_descriptor(self.owner, self.id).is_err() {
            let _ = self.registry.quarantine(self.owner);
        }
    }
}
pub(super) struct OwnedDescriptorLease {
    registry: std::sync::Arc<Registry>,
    owner: Owner,
    id: u64,
}
impl Drop for OwnedDescriptorLease {
    fn drop(&mut self) {
        if self.registry.end_descriptor(self.owner, self.id).is_err() {
            let _ = self.registry.quarantine(self.owner);
        }
    }
}
impl Registry {
    pub fn owned_descriptor_lease(
        self: &std::sync::Arc<Self>,
        owner: Owner,
    ) -> Result<OwnedDescriptorLease> {
        let id = self.begin_descriptor(owner)?;
        Ok(OwnedDescriptorLease {
            registry: self.clone(),
            owner,
            id,
        })
    }
    pub fn descriptor_lease(&self, owner: Owner) -> Result<DescriptorLease<'_>> {
        let id = self.begin_descriptor(owner)?;
        Ok(DescriptorLease {
            registry: self,
            owner,
            id,
        })
    }
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, State>> {
        self.0.lock().map_err(|_| Error::Poisoned)
    }
    fn validate(r: Range, l: Layout) -> Result<u64> {
        if r.heap == 0
            || l.device == 0
            || l.size == 0
            || !l.alignment.is_power_of_two()
            || r.offset % l.alignment != 0
        {
            return Err(Error::Invalid);
        }
        r.offset.checked_add(l.size).ok_or(Error::Overflow)
    }
    pub fn register(&self, range: Range, layout: Layout) -> Result<Owner> {
        self.register_phase(range, layout, Phase::Active)
    }
    pub fn register_pending(&self, range: Range, layout: Layout) -> Result<Owner> {
        self.register_phase(range, layout, Phase::Reserved)
    }
    fn register_phase(&self, range: Range, layout: Layout, phase: Phase) -> Result<Owner> {
        let end = Self::validate(range, layout)?;
        let mut s = self.lock()?;
        if s.removed.contains(&layout.device) {
            return Err(Error::Removed);
        }
        if let Some((k, e)) = s.entries.range(..=range).next_back() {
            if k.heap == range.heap
                && (k.offset + e.layout.size > range.offset || e.layout.device != layout.device)
            {
                return Err(Error::Overlap);
            }
        }
        if let Some((k, e)) = s.entries.range(range..).next() {
            if k.heap == range.heap && (k.offset < end || e.layout.device != layout.device) {
                return Err(Error::Overlap);
            }
        }
        let generation = s.id()?;
        s.entries
            .insert(range, Entry::new(layout, generation, phase));
        Ok(Owner { range, generation })
    }
    // Recording leases persist until reset/discard, including re-execution.
    pub fn begin_recording(&self, o: Owner) -> Result<u64> {
        let mut s = self.lock()?;
        if s.entry(o)?.phase != Phase::Active {
            return Err(Error::WrongPhase);
        }
        let id = s.id()?;
        s.entry(o)?.recordings.insert(id);
        Ok(id)
    }
    pub fn end_recording(&self, o: Owner, id: u64) -> Result<()> {
        if !self.lock()?.entry(o)?.recordings.remove(&id) {
            return Err(Error::Stale);
        }
        Ok(())
    }
    fn valid_timeline(t: Timeline, device: u64) -> bool {
        t.device == device && device != 0 && t.queue != 0 && t.fence_epoch != 0
    }
    // Call while recording is still pinned, only after successful queue Signal.
    pub fn submit(&self, o: Owner, id: u64, t: Timeline, value: u64) -> Result<()> {
        let mut s = self.lock()?;
        let e = s.entry(o)?;
        if e.phase != Phase::Active || !e.recordings.contains(&id) {
            return Err(Error::Stale);
        }
        if !Self::valid_timeline(t, e.layout.device) || value == 0 || value == u64::MAX {
            return Err(Error::UnknownFence);
        }
        e.fences
            .entry(t)
            .and_modify(|v| *v = (*v).max(value))
            .or_insert(value);
        Ok(())
    }
    pub fn observe(&self, t: Timeline, value: u64) -> Result<()> {
        let mut s = self.lock()?;
        if !Self::valid_timeline(t, t.device) {
            return Err(Error::UnknownFence);
        }
        if value == u64::MAX {
            s.removed.insert(t.device);
            return Err(Error::Removed);
        }
        if s.removed.contains(&t.device) {
            return Err(Error::Removed);
        }
        let prior = s.completed.entry(t).or_default();
        if value < *prior {
            return Err(Error::UnknownFence);
        }
        *prior = value;
        Ok(())
    }
    pub fn begin_readback(&self, o: Owner) -> Result<u64> {
        let mut s = self.lock()?;
        if s.entry(o)?.phase != Phase::Active {
            return Err(Error::WrongPhase);
        }
        let id = s.id()?;
        s.entry(o)?.readbacks.insert(id);
        Ok(id)
    }
    pub fn end_readback(&self, o: Owner, id: u64) -> Result<()> {
        if !self.lock()?.entry(o)?.readbacks.remove(&id) {
            return Err(Error::Stale);
        }
        Ok(())
    }
    // Caller must know final logical use. Wrapper drop is insufficient.
    pub fn seal(&self, o: Owner) -> Result<()> {
        let mut s = self.lock()?;
        let e = s.entry(o)?;
        if e.phase != Phase::Active {
            return Err(Error::WrongPhase);
        }
        if !e.recordings.is_empty() {
            return Err(Error::Busy);
        }
        e.phase = Phase::Sealed;
        Ok(())
    }
    pub fn begin_descriptor(&self, o: Owner) -> Result<u64> {
        let mut s = self.lock()?;
        if s.entry(o)?.phase != Phase::Active {
            return Err(Error::WrongPhase);
        }
        let id = s.id()?;
        s.entry(o)?.descriptors.insert(id);
        Ok(id)
    }
    pub fn end_descriptor(&self, o: Owner, id: u64) -> Result<()> {
        if !self.lock()?.entry(o)?.descriptors.remove(&id) {
            return Err(Error::Stale);
        }
        Ok(())
    }
    pub fn retire_descriptors(&self, o: Owner) -> Result<()> {
        let mut s = self.lock()?;
        let e = s.entry(o)?;
        if e.phase != Phase::Sealed {
            return Err(Error::WrongPhase);
        }
        if !e.descriptors.is_empty() {
            return Err(Error::Busy);
        }
        e.descriptors_retired = true;
        Ok(())
    }
    pub fn reserve(&self, old: Owner, layout: Layout) -> Result<Owner> {
        Self::validate(old.range, layout)?;
        let mut s = self.lock()?;
        let e = s.entries.get(&old.range).ok_or(Error::Stale)?;
        if e.generation != old.generation {
            return Err(Error::Stale);
        }
        if s.removed.contains(&e.layout.device) {
            return Err(Error::Removed);
        }
        if e.phase != Phase::Sealed {
            return Err(Error::WrongPhase);
        }
        // First increment: exact layout only, no splitting or merging.
        if e.layout != layout {
            return Err(Error::Incompatible);
        }
        if !e.recordings.is_empty()
            || !e.readbacks.is_empty()
            || !e.descriptors.is_empty()
            || !e.descriptors_retired
        {
            return Err(Error::Busy);
        }
        if e.fences
            .iter()
            .any(|(t, v)| s.completed.get(t).is_none_or(|done| done < v))
        {
            return Err(Error::Incomplete);
        }
        let generation = s.id()?;
        s.entries
            .insert(old.range, Entry::new(layout, generation, Phase::Reserved));
        Ok(Owner {
            range: old.range,
            generation,
        })
    }
    // Barrier + initialization must be submitted together and signalled.
    // The new owner cannot be recorded by any other list until completion.
    pub fn activate_submitted(
        &self,
        o: Owner,
        t: Timeline,
        value: u64,
        barrier_then_init: bool,
    ) -> Result<()> {
        let mut s = self.lock()?;
        let e = s.entry(o)?;
        if e.phase != Phase::Reserved {
            return Err(Error::WrongPhase);
        }
        if !barrier_then_init {
            return Err(Error::Incomplete);
        }
        if !Self::valid_timeline(t, e.layout.device) || value == 0 || value == u64::MAX {
            return Err(Error::UnknownFence);
        }
        e.phase = Phase::Activating(t, value);
        Ok(())
    }
    pub fn finish_activation(&self, o: Owner) -> Result<()> {
        let mut s = self.lock()?;
        let Phase::Activating(t, v) = s.entry(o)?.phase else {
            return Err(Error::WrongPhase);
        };
        if s.completed.get(&t).is_none_or(|done| *done < v) {
            return Err(Error::Incomplete);
        }
        s.entry(o)?.phase = Phase::Active;
        Ok(())
    }
    pub fn quarantine(&self, o: Owner) -> Result<()> {
        self.lock()?.entry(o)?.phase = Phase::Quarantined;
        Ok(())
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod closure_tests {
    use super::*;
    fn layout() -> Layout {
        Layout {
            device: 1,
            heap_type: 1,
            flags: 1,
            creation_node: 1,
            visible_nodes: 1,
            size: 65536,
            alignment: 65536,
        }
    }
    fn range() -> Range {
        Range { heap: 1, offset: 0 }
    }
    fn timeline() -> Timeline {
        Timeline {
            device: 1,
            queue: 1,
            fence_epoch: 1,
        }
    }
    #[test]
    fn first_generation_requires_activation() {
        let r = Registry::default();
        let o = r.register_pending(range(), layout()).unwrap();
        assert_eq!(r.begin_recording(o), Err(Error::WrongPhase));
        assert_eq!(r.begin_descriptor(o), Err(Error::WrongPhase));
        r.activate_submitted(o, timeline(), 1, true).unwrap();
        assert_eq!(r.finish_activation(o), Err(Error::Incomplete));
        r.observe(timeline(), 1).unwrap();
        r.finish_activation(o).unwrap();
        assert!(r.begin_recording(o).is_ok());
    }
    #[test]
    fn raii_descriptor_drop_does_not_replace_recording_or_fence() {
        let r = Registry::default();
        let o = r.register(range(), layout()).unwrap();
        let pin = r.descriptor_lease(o).unwrap();
        let recording = r.begin_recording(o).unwrap();
        r.submit(o, recording, timeline(), 4).unwrap();
        drop(pin);
        assert_eq!(r.seal(o), Err(Error::Busy));
        r.end_recording(o, recording).unwrap();
        r.seal(o).unwrap();
        r.retire_descriptors(o).unwrap();
        assert_eq!(r.reserve(o, layout()), Err(Error::Incomplete));
        r.observe(timeline(), 4).unwrap();
        assert!(r.reserve(o, layout()).is_ok());
    }
    #[test]
    fn live_descriptor_generation_blocks_retirement() {
        let r = Registry::default();
        let o = r.register(range(), layout()).unwrap();
        let a = r.begin_descriptor(o).unwrap();
        let b = r.begin_descriptor(o).unwrap();
        r.seal(o).unwrap();
        assert_eq!(r.begin_descriptor(o), Err(Error::WrongPhase));
        assert_eq!(r.retire_descriptors(o), Err(Error::Busy));
        r.end_descriptor(o, a).unwrap();
        assert_eq!(r.retire_descriptors(o), Err(Error::Busy));
        r.end_descriptor(o, b).unwrap();
        r.retire_descriptors(o).unwrap();
        let n = r.reserve(o, layout()).unwrap();
        assert_eq!(r.end_descriptor(o, b), Err(Error::Stale));
        assert_ne!(n.generation, o.generation);
    }
}
