//! Conservative, host-independent dependency model for future native queue routing.
//!
//! Not a replacement for the existing runtime synchronization. A caller must
//! prove canonical backing identity, lack of untracked aliases, and full access
//! coverage before using this planner. Unknown accesses must stay on the
//! original synchronized path. Queue waits do not replace resource barriers.
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct QueueId(pub u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FencePoint {
    pub queue: QueueId,
    pub value: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceKey {
    pub backing: u64,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Debug)]
pub struct Access {
    pub key: ResourceKey,
    /// Subresource indices for textures; byte offsets for buffers.
    pub range: Range<u64>,
    pub mode: Mode,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reject {
    UnknownResource,
    StaleGeneration,
    InvalidRange,
    AliasingUnproven,
    InvalidFence,
    InFlightReplacement,
    Capacity,
}

#[derive(Clone, Debug)]
struct Flight {
    range: Range<u64>,
    mode: Mode,
    fence: FencePoint,
}

struct Resource {
    generation: u64,
    extent: u64,
    flights: Vec<Flight>,
}

/// All registrations must describe canonical, non-overlapping backing IDs.
/// The caller serializes planning, queue waits, execution, signal and record.
#[derive(Default)]
pub struct DependencyRegistry {
    resources: HashMap<u64, Resource>,
    signalled: HashMap<QueueId, u64>,
    completed: HashMap<QueueId, u64>,
}

const MAX_FLIGHTS_PER_RESOURCE: usize = 4096;

impl DependencyRegistry {
    pub fn register(
        &mut self,
        key: ResourceKey,
        extent: u64,
        unique_backing_proven: bool,
    ) -> Result<(), Reject> {
        if !unique_backing_proven {
            return Err(Reject::AliasingUnproven);
        }
        if extent == 0 {
            return Err(Reject::InvalidRange);
        }
        if let Some(old) = self.resources.get(&key.backing) {
            if key.generation <= old.generation {
                return Err(Reject::StaleGeneration);
            }
            if !old.flights.is_empty() {
                return Err(Reject::InFlightReplacement);
            }
        }
        self.resources.insert(
            key.backing,
            Resource {
                generation: key.generation,
                extent,
                flights: Vec::new(),
            },
        );
        Ok(())
    }

    fn resource(&self, a: &Access) -> Result<&Resource, Reject> {
        let r = self
            .resources
            .get(&a.key.backing)
            .ok_or(Reject::UnknownResource)?;
        if r.generation != a.key.generation {
            return Err(Reject::StaleGeneration);
        }
        if a.range.start >= a.range.end || a.range.end > r.extent {
            return Err(Reject::InvalidRange);
        }
        Ok(r)
    }

    /// Maximum required producer fence per queue; never a CPU wait.
    /// Same-queue work uses queue order, but still needs appropriate barriers.
    /// Read/read does not produce a data hazard (layout transitions are separate).
    pub fn plan(&self, next: FencePoint, accesses: &[Access]) -> Result<Vec<FencePoint>, Reject> {
        if next.value == 0
            || next.value == u64::MAX
            || self
                .signalled
                .get(&next.queue)
                .is_some_and(|&v| next.value <= v)
        {
            return Err(Reject::InvalidFence);
        }
        if accesses.is_empty() {
            return Err(Reject::UnknownResource);
        }
        let mut waits = BTreeMap::<QueueId, u64>::new();
        let mut adds = HashMap::<u64, usize>::new();
        for a in accesses {
            let r = self.resource(a)?;
            let n = adds.entry(a.key.backing).or_default();
            *n += 1;
            if r.flights.len().saturating_add(*n) > MAX_FLIGHTS_PER_RESOURCE {
                return Err(Reject::Capacity);
            }
            for f in &r.flights {
                if f.fence.queue == next.queue
                    || (f.mode == Mode::Read && a.mode == Mode::Read)
                    || f.range.start >= a.range.end
                    || a.range.start >= f.range.end
                {
                    continue;
                }
                waits
                    .entry(f.fence.queue)
                    .and_modify(|v| *v = (*v).max(f.fence.value))
                    .or_insert(f.fence.value);
            }
        }
        Ok(waits
            .into_iter()
            .map(|(queue, value)| FencePoint { queue, value })
            .collect())
    }

    /// Call only after successful enqueue of all planned waits, commands and
    /// queue Signal, with no intervening registry mutation since plan().
    /// A failed submission cannot be published as a producer.
    pub fn record_signalled(
        &mut self,
        fence: FencePoint,
        accesses: &[Access],
    ) -> Result<(), Reject> {
        self.plan(fence, accesses)?;
        for a in accesses {
            self.resources
                .get_mut(&a.key.backing)
                .expect("validated")
                .flights
                .push(Flight {
                    range: a.range.clone(),
                    mode: a.mode,
                    fence,
                });
        }
        self.signalled.insert(fence.queue, fence.value);
        Ok(())
    }

    /// Only actual completed values may retire access records.
    /// UINT64_MAX is the device-removed sentinel, never proof of completion.
    pub fn retire(&mut self, point: FencePoint) -> Result<(), Reject> {
        if point.value == u64::MAX
            || self
                .signalled
                .get(&point.queue)
                .is_none_or(|&v| point.value > v)
            || self
                .completed
                .get(&point.queue)
                .is_some_and(|&v| point.value < v)
        {
            return Err(Reject::InvalidFence);
        }
        self.completed.insert(point.queue, point.value);
        for resource in self.resources.values_mut() {
            resource
                .flights
                .retain(|f| f.fence.queue != point.queue || f.fence.value > point.value);
        }
        Ok(())
    }
}

/// A standalone per-subresource state model. None means unknown, not COMMON.
/// Queue ownership, split transitions and alias invalidation remain caller duties.
pub struct SubresourceStates {
    key: ResourceKey,
    states: Vec<Option<u32>>,
}

impl SubresourceStates {
    pub fn new(key: ResourceKey, count: u32, initial: Option<u32>) -> Result<Self, Reject> {
        if count == 0 || count > 65536 {
            return Err(Reject::InvalidRange);
        }
        Ok(Self {
            key,
            states: vec![initial; count as usize],
        })
    }

    pub fn get(&self, key: ResourceKey, sub: u32) -> Result<Option<u32>, Reject> {
        if key != self.key {
            return Err(Reject::StaleGeneration);
        }
        self.states
            .get(sub as usize)
            .copied()
            .ok_or(Reject::InvalidRange)
    }

    pub fn set(
        &mut self,
        key: ResourceKey,
        range: Range<u32>,
        state: Option<u32>,
    ) -> Result<(), Reject> {
        if key != self.key {
            return Err(Reject::StaleGeneration);
        }
        if range.start >= range.end {
            return Err(Reject::InvalidRange);
        }
        self.states
            .get_mut(range.start as usize..range.end as usize)
            .ok_or(Reject::InvalidRange)?
            .fill(state);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(generation: u64) -> ResourceKey {
        ResourceKey {
            backing: 1,
            generation,
        }
    }
    fn f(q: u64, value: u64) -> FencePoint {
        FencePoint {
            queue: QueueId(q),
            value,
        }
    }
    fn a(range: Range<u64>, mode: Mode) -> Access {
        Access {
            key: key(1),
            range,
            mode,
        }
    }
    #[test]
    fn cross_queue_hazards_and_retirement() {
        let mut r = DependencyRegistry::default();
        r.register(key(1), 100, true).unwrap();
        r.record_signalled(f(1, 1), &[a(0..10, Mode::Read)])
            .unwrap();
        assert!(r.plan(f(2, 1), &[a(0..10, Mode::Read)]).unwrap().is_empty());
        r.record_signalled(f(2, 1), &[a(0..10, Mode::Read)])
            .unwrap();
        assert_eq!(
            r.plan(f(3, 1), &[a(5..8, Mode::Write)]).unwrap(),
            vec![f(1, 1), f(2, 1)]
        );
        assert!(
            r.plan(f(3, 1), &[a(10..20, Mode::Write)])
                .unwrap()
                .is_empty()
        );
        r.record_signalled(f(3, 1), &[a(5..8, Mode::Write)])
            .unwrap();
        assert_eq!(
            r.plan(f(2, 2), &[a(5..8, Mode::Read)]).unwrap(),
            vec![f(3, 1)]
        );
        assert_eq!(r.retire(f(3, u64::MAX)), Err(Reject::InvalidFence));
        assert_eq!(r.retire(f(3, 2)), Err(Reject::InvalidFence));
        assert_eq!(r.retire(f(99, 1)), Err(Reject::InvalidFence));
        assert_eq!(
            r.register(key(2), 100, true),
            Err(Reject::InFlightReplacement)
        );
        for q in 1..=3 {
            r.retire(f(q, 1)).unwrap();
        }
        assert!(r.plan(f(2, 2), &[a(5..8, Mode::Write)]).unwrap().is_empty());
        r.register(key(2), 100, true).unwrap();
        assert_eq!(
            r.plan(f(2, 2), &[a(0..1, Mode::Read)]),
            Err(Reject::StaleGeneration)
        );
    }
    #[test]
    fn rejects_unknown_aliases_and_preserves_distinct_subresources() {
        let mut r = DependencyRegistry::default();
        assert_eq!(
            r.register(key(1), 100, false),
            Err(Reject::AliasingUnproven)
        );
        assert_eq!(
            r.plan(f(1, 1), &[a(0..1, Mode::Read)]),
            Err(Reject::UnknownResource)
        );
        let mut s = SubresourceStates::new(key(1), 4, None).unwrap();
        s.set(key(1), 1..3, Some(0x400)).unwrap();
        assert_eq!(s.get(key(1), 0), Ok(None));
        assert_eq!(s.get(key(1), 2), Ok(Some(0x400)));
        assert_eq!(s.get(key(1), 3), Ok(None));
        assert_eq!(s.set(key(1), 3..5, Some(0)), Err(Reject::InvalidRange));
        assert_eq!(s.get(key(2), 1), Err(Reject::StaleGeneration));
    }
    #[test]
    fn same_queue_order_and_maximum_producer_value() {
        let mut r = DependencyRegistry::default();
        r.register(key(1), 100, true).unwrap();
        r.record_signalled(f(1, 1), &[a(0..20, Mode::Write)])
            .unwrap();
        assert!(r.plan(f(1, 2), &[a(0..20, Mode::Read)]).unwrap().is_empty());
        r.record_signalled(f(1, 2), &[a(10..30, Mode::Write)])
            .unwrap();
        assert_eq!(
            r.plan(f(2, 1), &[a(0..30, Mode::Read)]).unwrap(),
            vec![f(1, 2)]
        );
        assert_eq!(
            r.plan(f(1, 2), &[a(0..1, Mode::Read)]),
            Err(Reject::InvalidFence)
        );
    }
}

#[cfg(all(windows, test))]
mod native_tests;
