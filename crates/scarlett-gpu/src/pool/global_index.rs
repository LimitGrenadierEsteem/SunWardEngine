//! Global eligible range index for staging best-fit. Pool lock owns all state.
//! The block map remains authoritative; only changed blocks are synchronized.
use super::*;
use std::collections::BTreeSet;

type Entry = (u64, usize, u64, u64); // size, slot, offset, generation
const EMPTY: usize = 3;
fn category<B>(b: &Block<B>) -> usize {
    if b.free.whole(b.capacity) {
        EMPTY
    } else {
        match b.affinity {
            Some(lifetime::Class::Required) => 0,
            Some(lifetime::Class::Speculative) => 1,
            _ => 2,
        }
    }
}
#[derive(Default)]
pub(super) struct GlobalIndex {
    entries: [BTreeSet<Entry>; 4],
}
impl GlobalIndex {
    pub(super) fn remove_empty<B>(&mut self, i: usize, b: &Block<B>) {
        assert!(b.free.whole(b.capacity));
        assert!(self.entries[EMPTY].remove(&(b.capacity, i, 0, b.generation)));
    }
    pub(super) fn sync<B>(&mut self, i: usize, block: Option<&Block<B>>) {
        let Some(b) = block else {
            return;
        };
        let class = category(b);
        for (start, size) in b.free.iter() {
            assert!(self.entries[class].insert((size, i, start, b.generation)));
        }
    }
    fn apply<B>(&mut self, i: usize, old: usize, b: &Block<B>, delta: ranges::RangeDelta) {
        let new = category(b);
        let generation = b.generation;
        for (start, size) in delta.removed.into_iter().flatten() {
            assert!(self.entries[old].remove(&(size, i, start, generation)));
        }
        // Only a class transition migrates unchanged ranges. Normal splits
        // and merges perform a bounded number of ordered-tree updates.
        if old != new {
            for (start, size) in b.free.iter() {
                if delta.added.contains(&Some((start, size))) {
                    continue;
                }
                let e = (size, i, start, generation);
                assert!(self.entries[old].remove(&e));
                assert!(self.entries[new].insert(e));
            }
        }
        for (start, size) in delta.added.into_iter().flatten() {
            assert!(self.entries[new].insert((size, i, start, generation)));
        }
    }
    fn find_in(&self, class: usize, len: u64, align: u64) -> Option<(Entry, u64)> {
        self.entries[class].range((len, 0, 0, 0)..).find_map(|&e| {
            let (size, _, start, _) = e;
            let (_, _, at) = Ranges::aligned(start, size, len, align)?;
            Some((e, at))
        })
    }
    fn find(&self, len: u64, align: u64, class: Option<lifetime::Class>) -> Option<(Entry, u64)> {
        let same = match class {
            Some(lifetime::Class::Required) => Some(0),
            Some(lifetime::Class::Speculative) => Some(1),
            _ => None,
        };
        if let Some(same) = same {
            if let Some(found) = self.find_in(same, len, align) {
                return Some(found);
            }
            if let Some(found) = self.find_in(EMPTY, len, align) {
                return Some(found);
            }
            return (0..3)
                .filter(|&i| i != same)
                .filter_map(|i| self.find_in(i, len, align))
                .min_by_key(|&(e, _)| e);
        }
        (0..4)
            .filter_map(|i| self.find_in(i, len, align))
            .min_by_key(|&(e, _)| e)
    }
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_STAGING_GLOBAL_INDEX").is_some_and(|v| v == "1"))
}

impl<B: Clone> Pool<B> {
    pub(super) fn enable_global_index(&mut self) {
        if self.global_index.is_none() {
            let mut index = GlobalIndex::default();
            for (i, b) in self.blocks.iter().enumerate() {
                index.sync(i, b.as_ref());
            }
            self.global_index = Some(index);
        }
    }
    pub(super) fn sync_global(&mut self, i: usize) {
        if let Some(index) = &mut self.global_index {
            index.sync(i, self.blocks.get(i).and_then(Option::as_ref));
        }
    }
    /// Experimental hysteresis; avoid a global tree on small active pools.
    pub(super) fn take_adaptive_index(&mut self, len: u64, align: u64) -> Option<(usize, u64)> {
        if self.active_blocks <= 32 {
            self.global_index = None;
        } else if self.active_blocks >= 64 {
            self.enable_global_index();
        }
        if self.global_index.is_some() {
            self.take_global_best_fit(len, align)
        } else if let Some(class) = self.affinity {
            self.take_affinity(len, align, class, true)
        } else {
            self.take_best_fit(len, align)
        }
    }
    pub(super) fn take_global_best_fit(&mut self, len: u64, align: u64) -> Option<(usize, u64)> {
        let ((size, i, start, generation), at) =
            self.global_index
                .as_ref()?
                .find(len, align, self.affinity)?;
        assert_eq!(
            self.blocks[i].as_ref()?.generation,
            generation,
            "stale global range generation"
        );
        self.cut_indexed(i, start, size, at, len);
        Some((i, at))
    }
    pub(super) fn cut_indexed(&mut self, i: usize, start: u64, size: u64, at: u64, len: u64) {
        let b = self.blocks[i].as_mut().expect("live block");
        let old = category(b);
        let delta = b.free.cut_delta(start, size, at, len);
        self.mark_affinity(i, len);
        if let Some(index) = &mut self.global_index {
            index.apply(i, old, self.blocks[i].as_ref().unwrap(), delta);
        }
    }
    pub(super) fn give_indexed(&mut self, piece: Piece) -> bool {
        let b = self.blocks[piece.block]
            .as_mut()
            .expect("validated live block");
        let old = category(b);
        let delta = b.free.give_delta(piece.start, piece.len);
        if let Some(index) = &mut self.global_index {
            index.apply(piece.block, old, b, delta);
        }
        b.free.whole(b.capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn setup() -> Pool<u64> {
        let mut p = Pool::new(8);
        for i in 0..128 {
            let b = p.add_sized(i, 0, 8192);
            let r = &mut p.blocks[b].as_mut().unwrap().free;
            r.take(512 + (i % 7) * 512, 512).unwrap();
            let at = r.take(512, 512).unwrap();
            r.take(512, 512).unwrap();
            r.give(at, 512);
        }
        p
    }
    #[test]
    fn global_best_fit_matches_reference_through_reclamation_and_slot_reuse() {
        let mut a = setup();
        let mut b = setup();
        b.enable_global_index();
        let mut live = Vec::new();
        let mut random = 7u64;
        for i in 0..4096u64 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            if !live.is_empty() && random % 3 == 0 {
                let (x, y) = live.swap_remove(random as usize % live.len());
                a.give_fenced(x, i);
                b.give_fenced(y, i);
                a.reclaim_fenced(i);
                b.reclaim_fenced(i);
            } else {
                let len = 1 + (random >> 20) % 2048;
                let align = 1 << ((random >> 32) % 10);
                let x = a.take_best_fit(len, align);
                let y = b.take_global_best_fit(len, align);
                assert_eq!(x, y);
                if let (Some((j, at)), Some((k, bt))) = (x, y) {
                    live.push((
                        a.finish_piece(j, at, len).unwrap().0,
                        b.finish_piece(k, bt, len).unwrap().0,
                    ));
                } else {
                    a.add_sized(i, 0, 8192);
                    b.add_sized(i, 0, 8192);
                }
            }
            if i % 31 == 0 {
                assert_eq!(a.trim_above_capacity(0), b.trim_above_capacity(0));
                assert_eq!(a.capacity(), b.capacity());
            }
        }
        for (x, y) in live {
            a.give_fenced(x, 0);
            b.give_fenced(y, 0);
        }
        a.reclaim_fenced(0);
        b.reclaim_fenced(0);
        let mut expected = GlobalIndex::default();
        for (i, block) in b.blocks.iter().enumerate() {
            expected.sync(i, block.as_ref());
        }
        assert_eq!(b.global_index.as_ref().unwrap().entries, expected.entries);
    }

    #[test]
    fn affinity_index_matches_ranked_scan_and_class_transitions() {
        let mut a = setup();
        let mut b = setup();
        for p in [&mut a, &mut b] {
            for (i, slot) in p.blocks.iter_mut().enumerate() {
                slot.as_mut().unwrap().affinity = Some(if i % 2 == 0 {
                    lifetime::Class::Required
                } else {
                    lifetime::Class::Speculative
                });
            }
            for i in 0..8 {
                p.add_sized(i, 0, 8192);
            }
        }
        b.enable_global_index();
        let mut live = Vec::new();
        let mut random = 17u64;
        for i in 0..8192u64 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let class = if random >> 63 == 0 {
                lifetime::Class::Required
            } else {
                lifetime::Class::Speculative
            };
            a.affinity = Some(class);
            b.affinity = Some(class);
            if !live.is_empty() && random % 3 == 0 {
                let (x, y) = live.swap_remove(random as usize % live.len());
                a.give_fenced(x, i);
                b.give_fenced(y, i);
                a.reclaim_fenced(i);
                b.reclaim_fenced(i);
            } else {
                let len = 1 + (random >> 20) % 4096;
                let align = 1 << ((random >> 32) % 10);
                let x = a.take_affinity(len, align, class, true);
                let y = b.take_global_best_fit(len, align);
                assert_eq!(x, y, "iteration {i}");
                if let (Some((j, at)), Some((k, bt))) = (x, y) {
                    live.push((
                        a.finish_piece(j, at, len).unwrap().0,
                        b.finish_piece(k, bt, len).unwrap().0,
                    ));
                    assert_eq!(
                        a.blocks[j].as_ref().unwrap().affinity,
                        b.blocks[k].as_ref().unwrap().affinity
                    );
                } else {
                    a.add_sized(i, 0, 8192);
                    b.add_sized(i, 0, 8192);
                }
            }
            if i % 31 == 0 {
                assert_eq!(a.trim_above_capacity(0), b.trim_above_capacity(0));
                assert_eq!(a.capacity(), b.capacity());
                let mut expected = GlobalIndex::default();
                for (j, block) in b.blocks.iter().enumerate() {
                    expected.sync(j, block.as_ref());
                }
                assert_eq!(b.global_index.as_ref().unwrap().entries, expected.entries);
            }
        }
        for (x, y) in live {
            a.give_fenced(x, 0);
            b.give_fenced(y, 0);
        }
        a.reclaim_fenced(0);
        b.reclaim_fenced(0);
        let mut expected = GlobalIndex::default();
        for (i, block) in b.blocks.iter().enumerate() {
            expected.sync(i, block.as_ref());
        }
        assert_eq!(b.global_index.as_ref().unwrap().entries, expected.entries);
    }

    #[test]
    #[ignore = "Release delta maintenance vs full block reindex"]
    fn benchmark_delta_updates() {
        use std::{hint::black_box, time::Instant};
        for holes in [4usize, 256] {
            let mut samples = [[0.; 7]; 2];
            for round in 0..7 {
                for j in 0..2 {
                    let mode = (round + j) % 2;
                    let mut p = Pool::new(8);
                    let k = p.add_sized(1, 0, holes as u64 * 1024);
                    let b = p.blocks[k].as_mut().unwrap();
                    for i in 0..holes * 2 {
                        assert_eq!(b.free.take(512, 512), Some(i as u64 * 512));
                    }
                    for i in 0..holes {
                        b.free.give(i as u64 * 1024, 512);
                    }
                    p.enable_global_index();
                    let start = Instant::now();
                    for _ in 0..4096 {
                        let len = black_box(512);
                        if mode == 1 {
                            let (k, at) = p.take_global_best_fit(len, 512).unwrap();
                            let piece = p.finish_piece(k, at, len).unwrap().0;
                            p.release_piece(piece);
                        } else {
                            let index = p.global_index.as_mut().unwrap();
                            let ((size, i, s, generation), at) =
                                index.find(len, 512, None).unwrap();
                            let b = p.blocks[i].as_mut().unwrap();
                            let cat = category(b);
                            for (s, z) in b.free.iter() {
                                assert!(index.entries[cat].remove(&(z, i, s, generation)));
                            }
                            b.free.cut(s, size, at, len);
                            index.sync(i, Some(b));
                            for (s, z) in b.free.iter() {
                                assert!(index.entries[cat].remove(&(z, i, s, generation)));
                            }
                            b.free.give(at, len);
                            index.sync(i, Some(b));
                        }
                    }
                    samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                    let mut expected = GlobalIndex::default();
                    expected.sync(k, p.blocks[k].as_ref());
                    assert_eq!(p.global_index.as_ref().unwrap().entries, expected.entries);
                }
            }
            for s in &mut samples {
                s.sort_by(f64::total_cmp);
            }
            println!(
                "delta_index holes={holes} cycles=4096 rebuild_ms={:.6} delta_ms={:.6} speedup={:.3}",
                samples[0][3],
                samples[1][3],
                samples[0][3] / samples[1][3]
            );
        }
    }

    #[test]
    fn adaptive_index_promotes_and_demotes_on_active_count() {
        let mut p = Pool::new(8);
        for i in 0..63 {
            p.add_sized(i, 0, 8192);
        }
        assert_eq!(p.blocks(), 63);
        assert!(p.take_adaptive_index(8193, 512).is_none());
        assert!(p.global_index.is_none());
        p.add_sized(63, 0, 8192);
        assert!(p.take_adaptive_index(8193, 512).is_none());
        assert!(p.global_index.is_some());
        p.trim_above_capacity(40 * 8192);
        assert_eq!(p.blocks(), 40);
        assert!(p.take_adaptive_index(8193, 512).is_none());
        assert!(p.global_index.is_some());
        p.trim_spares(0, true);
        assert_eq!(p.blocks(), 0);
        assert!(p.take_adaptive_index(8193, 512).is_none());
        assert!(p.global_index.is_none());
        assert_eq!(p.active_blocks, p.blocks.iter().flatten().count());
    }

    #[test]
    fn trim_and_time_reclaim_remove_stale_index_entries() {
        let mut p = Pool::new(8);
        let i = p.add_sized(1, 0, 8192);
        let j = p.add_sized(2, 0, 8192);
        p.enable_global_index();
        let (k, at) = p.take_global_best_fit(2048, 512).unwrap();
        assert_eq!(k, i);
        let piece = p.finish_piece(k, at, 2048).unwrap().0;
        p.give(piece, 0);
        p.trim_spares(0, true);
        assert!(p.blocks[j].is_none());
        assert_eq!(p.capacity(), 8192);
        p.reclaim_ranges(REST - 1);
        assert_eq!(p.take_global_best_fit(8192, 512), None);
        p.reclaim_ranges(REST);
        p.trim_spares(0, true);
        assert!(
            p.global_index
                .as_ref()
                .unwrap()
                .entries
                .iter()
                .all(BTreeSet::is_empty)
        );
        assert_eq!(p.capacity(), 0);
        let new = p.add_sized(3, 0, 8192);
        assert_eq!(new, i);
        let generation = p.blocks[new].as_ref().unwrap().generation;
        assert_ne!(generation, piece.generation);
        assert!(!p.release_piece(piece));
        let (k, at) = p.take_global_best_fit(8192, 512).unwrap();
        assert_eq!((k, at), (new, 0));
    }

    #[test]
    #[ignore = "Release small pool search and update benchmark"]
    fn benchmark_small_index() {
        use std::{hint::black_box, time::Instant};
        let mut samples = [[0.; 7]; 2];
        for round in 0..7 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let mut p = Pool::new(8);
                for i in 0..8 {
                    p.add_sized(i, 0, 8192);
                }
                if mode == 1 {
                    p.enable_global_index();
                }
                let start = Instant::now();
                for i in 0..16384 {
                    let len = black_box(2048);
                    let (k, at) = if mode == 0 {
                        p.take_best_fit(len, 512)
                    } else {
                        p.take_global_best_fit(len, 512)
                    }
                    .unwrap();
                    let piece = p.finish_piece(k, at, len).unwrap().0;
                    p.give_fenced(piece, i);
                    p.reclaim_fenced(i);
                    black_box(piece);
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
            }
        }
        for s in &mut samples {
            s.sort_by(f64::total_cmp);
        }
        println!(
            "small_index blocks=8 cycles=16384 scan_ms={:.6} indexed_ms={:.6} speedup={:.3}",
            samples[0][3],
            samples[1][3],
            samples[0][3] / samples[1][3]
        );
    }

    #[test]
    #[ignore = "Release global index search and update benchmark"]
    fn benchmark_global_index() {
        use std::{hint::black_box, time::Instant};
        let mut samples = [[0.; 7]; 2];
        for round in 0..7 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let mut p = Pool::new(8);
                // Most blocks have free space, but only the last block fits.
                for i in 0..2048 {
                    let k = p.add_sized(i, 0, 8192);
                    if i != 2047 {
                        p.blocks[k].as_mut().unwrap().free.take(7680, 512).unwrap();
                    }
                }
                if mode == 1 {
                    p.enable_global_index();
                }
                let start = Instant::now();
                for i in 0..4096 {
                    let len = black_box(2048);
                    let (k, at) = if mode == 0 {
                        p.take_best_fit(len, 512)
                    } else {
                        p.take_global_best_fit(len, 512)
                    }
                    .unwrap();
                    assert_eq!(k, 2047);
                    let piece = p.finish_piece(k, at, len).unwrap().0;
                    p.give_fenced(piece, i);
                    p.reclaim_fenced(i);
                    black_box(piece);
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
            }
        }
        for s in &mut samples {
            s.sort_by(f64::total_cmp);
        }
        println!(
            "global_index blocks=2048 cycles=4096 scan_ms={:.6} indexed_ms={:.6} speedup={:.3}",
            samples[0][3],
            samples[1][3],
            samples[0][3] / samples[1][3]
        );
    }
}
