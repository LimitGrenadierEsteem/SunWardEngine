//! Dense descriptor ranges and frame-based sweep scheduling.
/// Frames after which every buffer slot of the heap was looked at again.
pub(super) const HEAP_ROUND: u64 = 16;

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
pub(super) struct HeapRanges<T> {
    /// Dense entry per descriptor slot; u32::MAX means no kept range.
    index: Vec<u32>,
    /// Only active ranges. Slot order is immaterial to per-copy min/max spans.
    dense: Vec<(u32, (T, u64, u64))>,
}

impl<T> Default for HeapRanges<T> {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            dense: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SweepKind {
    All,
    Part(u32),
    Changed,
}

/// Descriptor writes can require several preparations in one frame. Advance
/// the periodic stale-slot scan only once per frame; every preparation still
/// consumes all changed slots before its immutable descriptor map is captured.
#[derive(Default)]
pub(super) struct SweepSchedule {
    frame: Option<u64>,
    passes: u64,
}

impl SweepSchedule {
    pub(super) fn next(&mut self, frame: u64, spread: bool) -> SweepKind {
        if self.frame == Some(frame) {
            return SweepKind::Changed;
        }
        self.frame = Some(frame);
        let pass = self.passes;
        self.passes += 1;
        if pass == 0 || (!spread && pass % HEAP_ROUND == 0) {
            SweepKind::All
        } else if spread {
            SweepKind::Part((pass % HEAP_ROUND) as u32)
        } else {
            SweepKind::Changed
        }
    }
}

impl<T> HeapRanges<T> {
    pub(super) fn clear(&mut self) {
        self.index.fill(u32::MAX);
        self.dense.clear();
    }

    pub(super) fn remove(&mut self, slot: usize) {
        let Some(&entry) = self.index.get(slot) else {
            return;
        };
        if entry == u32::MAX {
            return;
        }
        self.index[slot] = u32::MAX;
        let entry = entry as usize;
        self.dense.swap_remove(entry);
        if let Some((moved_slot, _)) = self.dense.get(entry) {
            self.index[*moved_slot as usize] = entry as u32;
        }
    }

    pub(super) fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let at = slot as usize;
        let Some(range) = range else {
            self.remove(at);
            return;
        };
        if at >= self.index.len() {
            self.index.resize(at + 1, u32::MAX);
        }
        let entry = self.index[at];
        if entry == u32::MAX {
            // Host descriptor-heap limits keep this below the empty sentinel.
            self.index[at] = self.dense.len() as u32;
            self.dense.push((slot, range));
        } else {
            self.dense[entry as usize].1 = range;
        }
    }

    /// Forgets one partition of descriptor slots selected by buffer_slots_of.
    pub(super) fn forget_part(&mut self, part: u32, parts: u32) {
        for slot in (part as usize..self.index.len()).step_by(parts as usize) {
            self.remove(slot);
        }
    }

    pub(super) fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.dense.iter().map(|(_, range)| range)
    }

    #[cfg(test)]
    fn is_none(&self, slot: u32) -> bool {
        self.index
            .get(slot as usize)
            .is_none_or(|&entry| entry == u32::MAX)
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges, SweepKind, SweepSchedule};

    #[test]
    fn descriptor_writes_do_not_advance_the_periodic_sweep_in_one_frame() {
        let mut schedule = SweepSchedule::default();
        assert_eq!(schedule.next(0, true), SweepKind::All);
        for _ in 0..8 {
            assert_eq!(schedule.next(0, true), SweepKind::Changed);
        }
        let mut seen = [false; HEAP_ROUND as usize];
        for frame in 1..=HEAP_ROUND {
            let SweepKind::Part(part) = schedule.next(frame, true) else {
                panic!("new frame must advance the spread sweep");
            };
            assert!(!seen[part as usize], "partition visited twice in one round");
            seen[part as usize] = true;
            for _ in 0..8 {
                assert_eq!(schedule.next(frame, true), SweepKind::Changed);
            }
        }
        assert!(seen.into_iter().all(|visited| visited));
        assert_eq!(schedule.passes, HEAP_ROUND + 1);
    }

    #[test]
    fn unspread_sweep_runs_once_every_sixteen_distinct_frames() {
        let mut schedule = SweepSchedule::default();
        for frame in 0..=HEAP_ROUND * 2 {
            let expected = if frame % HEAP_ROUND == 0 {
                SweepKind::All
            } else {
                SweepKind::Changed
            };
            assert_eq!(schedule.next(frame, false), expected);
            assert_eq!(schedule.next(frame, false), SweepKind::Changed);
        }
    }

    #[test]
    fn frame_token_changes_restart_periodic_progress_even_after_wrap() {
        let mut schedule = SweepSchedule::default();
        assert_eq!(schedule.next(10, true), SweepKind::All);
        assert_eq!(schedule.next(9, true), SweepKind::Part(1));
        assert_eq!(schedule.next(u64::MAX, true), SweepKind::Part(2));
        assert_eq!(schedule.next(0, true), SweepKind::Part(3));
        assert_eq!(schedule.next(0, true), SweepKind::Changed);
    }

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges::default();
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.is_none(slot), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(
            ranges.ranges().all(|r| r.1 != 0),
            "a slot not looked at in a round"
        );
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// Dense removal may move another descriptor; every later replacement and
    /// deletion must still address the original slot, including sparse high slots.
    #[test]
    fn dense_ranges_match_slot_map_through_replacement_delete_clear_and_retry() {
        use std::collections::BTreeMap;

        fn check(ranges: &HeapRanges<u64>, expected: &BTreeMap<u32, (u64, u64, u64)>) {
            let mut actual: Vec<_> = ranges.ranges().copied().collect();
            let mut values: Vec<_> = expected.values().copied().collect();
            actual.sort_unstable();
            values.sort_unstable();
            assert_eq!(actual, values);
            assert_eq!(ranges.dense.len(), expected.len());
            for (&slot, range) in expected {
                let at = ranges.index[slot as usize];
                assert_ne!(at, u32::MAX);
                assert_eq!(ranges.dense[at as usize], (slot, *range));
            }
        }

        let mut ranges = HeapRanges::default();
        let mut expected = BTreeMap::new();
        for slot in [2, 17, 999_998] {
            let value = (u64::from(slot), 10, 20);
            ranges.set(slot, Some(value));
            expected.insert(slot, value);
        }
        ranges.set(2, None); // Move the sparse last entry into the removed entry.
        expected.remove(&2);
        ranges.set(999_998, Some((7, 30, 40))); // Must replace the moved entry.
        expected.insert(999_998, (7, 30, 40));
        ranges.set(17, None); // Remove a different entry after the move.
        expected.remove(&17);
        ranges.set(2, Some((9, 50, 60))); // A failed/removed slot can be retried.
        expected.insert(2, (9, 50, 60));
        check(&ranges, &expected);

        let (len, capacity) = (ranges.index.len(), ranges.index.capacity());
        ranges.set(u32::MAX, None); // Null high slots must not grow the index.
        assert_eq!(
            (ranges.index.len(), ranges.index.capacity()),
            (len, capacity)
        );

        let slots = [0, 1, 16, 17, 32, 63, 64, 65, 129, 65_537, 999_998];
        for step in 0..96u64 {
            let slot = slots[(step as usize * 5 + step as usize / 7) % slots.len()];
            match step % 13 {
                0 => {
                    let part = step as u32 % HEAP_ROUND as u32;
                    ranges.forget_part(part, HEAP_ROUND as u32);
                    expected.retain(|slot, _| *slot % HEAP_ROUND as u32 != part);
                }
                1 => {
                    ranges.set(slot, None);
                    expected.remove(&slot);
                }
                2 => {
                    ranges.clear();
                    expected.clear();
                }
                _ => {
                    let value = (step % 5, step * 4, step * 4 + 32);
                    ranges.set(slot, Some(value));
                    expected.insert(slot, value);
                }
            }
            check(&ranges, &expected);
        }
        assert_eq!(
            ranges.index.iter().filter(|&&at| at != u32::MAX).count(),
            expected.len(),
            "no stale reverse index may survive a removal or full clear"
        );
    }

    /// Descriptor references may alias one copy. Removing them releases exactly
    /// their ownership; a previously captured refresh span remains a live owner.
    #[test]
    fn dense_ranges_preserve_alias_spans_and_refresh_arc_ownership() {
        use std::collections::BTreeMap;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CopyDrop(Arc<AtomicUsize>);
        impl Drop for CopyDrop {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let first = Arc::new(CopyDrop(dropped.clone()));
        let second = Arc::new(CopyDrop(dropped.clone()));
        let weak_first = Arc::downgrade(&first);
        let weak_second = Arc::downgrade(&second);
        let first_key = Arc::as_ptr(&first) as usize;
        let second_key = Arc::as_ptr(&second) as usize;
        let mut ranges = HeapRanges::default();
        ranges.set(2, Some((first.clone(), 100, 164)));
        ranges.set(500_000, Some((first.clone(), 32, 48)));
        ranges.set(18, Some((second.clone(), 40, 44)));
        assert_eq!(
            (Arc::strong_count(&first), Arc::strong_count(&second)),
            (3, 2)
        );

        let mut captured: BTreeMap<usize, (Arc<CopyDrop>, u64, u64)> = BTreeMap::new();
        for (copy, from, to) in ranges.ranges() {
            let span = captured
                .entry(Arc::as_ptr(copy) as usize)
                .or_insert_with(|| (copy.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        assert_eq!((captured[&first_key].1, captured[&first_key].2), (32, 164));
        assert_eq!((captured[&second_key].1, captured[&second_key].2), (40, 44));
        assert_eq!(
            (Arc::strong_count(&first), Arc::strong_count(&second)),
            (4, 3)
        );

        ranges.set(2, None);
        assert_eq!(
            (Arc::strong_count(&first), Arc::strong_count(&second)),
            (3, 3)
        );
        ranges.set(500_000, Some((second.clone(), 80, 96)));
        assert_eq!(
            (Arc::strong_count(&first), Arc::strong_count(&second)),
            (2, 4)
        );
        ranges.clear();
        assert_eq!(
            (Arc::strong_count(&first), Arc::strong_count(&second)),
            (2, 2)
        );
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        drop(ranges);
        drop(first);
        drop(second);
        assert_eq!(
            (weak_first.strong_count(), weak_second.strong_count()),
            (1, 1)
        );
        drop(captured);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert!(weak_first.upgrade().is_none() && weak_second.upgrade().is_none());
    }

    #[test]
    fn dense_ranges_keep_same_frame_changes_and_periodic_failed_slot_retry() {
        let mut schedule = SweepSchedule::default();
        let mut ranges = HeapRanges::default();
        assert_eq!(schedule.next(0, true), SweepKind::All);
        ranges.set(16, Some((1u32, 10, 20)));
        ranges.set(17, None); // A descriptor exists, but mirroring failed this pass.
        ranges.set(32, Some((2, 30, 40)));

        assert_eq!(schedule.next(0, true), SweepKind::Changed);
        ranges.set(32, None); // A descriptor removed later in the same frame.
        ranges.set(18, Some((3, 50, 60)));
        assert!(ranges.is_none(17) && ranges.is_none(32));
        assert_eq!(ranges.ranges().count(), 2);

        let SweepKind::Part(part) = schedule.next(1, true) else {
            panic!("a new prepared frame must advance the existing scheduler");
        };
        assert_eq!(part, 1);
        ranges.forget_part(part, HEAP_ROUND as u32);
        let mut slots = vec![17]; // Host buffer-slot snapshot still names failed slot 17.
        super::super::append_changed(&mut slots, vec![16]); // Same frame also deletes slot 16.
        assert_eq!(slots, [17, 16]);
        for slot in slots {
            ranges.set(slot, (slot == 17).then_some((4, 70, 80)));
        }
        assert!(ranges.is_none(16) && ranges.is_none(32));
        assert!(!ranges.is_none(17));
        assert_eq!(schedule.next(1, true), SweepKind::Changed);
        ranges.set(18, Some((3, 90, 100))); // Immediate replacement, no extra sweep.
        let mut actual: Vec<_> = ranges.ranges().copied().collect();
        actual.sort_unstable();
        assert_eq!(actual, [(3, 90, 100), (4, 70, 80)]);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges::default());
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(
                slot,
                Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)),
            );
        }
        fn join<S: std::hash::BuildHasher + Default>(
            ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>,
        ) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans
                    .entry(Arc::as_ptr(copy) as usize)
                    .or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(
                &mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(
                    &mut slots.ranges()
                )
            ),
        );
    }
}
