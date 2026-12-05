//! Physical tile heap pool.
use super::*;

pub(super) struct Heap {
    pub(super) heap: ID3D12Heap,
    pub(super) free: Vec<(u32, u32)>,
}

// SAFETY: a heap of the device, named only in queue and device calls, which
// any thread may make; its free runs are plain numbers behind `POOL`'s lock.
unsafe impl Send for Heap {}

impl Heap {
    pub(super) fn free_tiles(&self) -> u32 {
        self.free.iter().map(|run| run.1).sum()
    }
}

/// The pool's heaps by place; a place is empty after its heap went back to
/// the card (a texture names its heaps by place).
pub(super) static POOL: Mutex<Vec<Option<Heap>>> = Mutex::new(Vec::new());

/// Only a canonical, completely returned heap is reclaimable. Summing
/// free lengths alone would accept overlapping or duplicated tile returns.
fn whole_free(free: &[(u32, u32)], capacity: u32) -> bool {
    capacity != 0 && free == [(0, capacity)]
}

/// Release even the last idle heap under local memory pressure. Slot
/// indices stay stable, and the same lifetime rule as give_back applies:
/// a live Tiled owner must still own its runs. Never wait for this lock
/// from another allocator's OOM recovery path.
pub(crate) fn trim_idle_local() -> u64 {
    let retired = {
        let Ok(mut pool) = POOL.try_lock() else { return 0; };
        let mut retired = Vec::new();
        for slot in pool.iter_mut() {
            if slot.as_ref().is_some_and(|h| whole_free(&h.free, HEAP_TILES)) {
                if let Some(heap) = slot.take() {
                    retired.push(heap);
                }
            }
        }
        let count = retired.len() as u64;
        STATS[3].fetch_sub(count * u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
        STATS[8].fetch_add(count, Ordering::Relaxed);
        retired
    };
    let bytes = retired.len() as u64 * u64::from(HEAP_TILES) * TILE;
    // Release native COM storage outside the tile pool lock, before retry.
    drop(retired);
    bytes
}

/// `count` tiles of one heap, in as many runs as it takes, the lowest free
/// tiles first (single free tiles are used up before a long run is cut):
/// the heap, its place in the pool and the runs (first tile, tiles). A new
/// heap is made when no heap has that many free.
pub(super) fn take(
    device: &ID3D12Device,
    count: u32,
) -> Option<(ID3D12Heap, usize, Vec<(u32, u32)>)> {
    if count == 0 || count > HEAP_TILES {
        return None;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let found = pool
        .iter()
        .position(|h| h.as_ref().is_some_and(|h| h.free_tiles() >= count));
    let index = match found {
        Some(index) => index,
        None => {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: u64::from(HEAP_TILES) * TILE,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
            };
            let create = || -> windows::core::Result<ID3D12Heap> {
                let mut made: Option<ID3D12Heap> = None;
                // SAFETY: plain creation; the out pointer is ours.
                unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made)?; }
                let heap = made.ok_or_else(windows::core::Error::empty)?;
                crate::host::resident_local(device, &heap)?;
                Ok(heap)
            };
            // The tile lock is held. The other allocator uses try_lock
            // and cannot recurse into this pool or wait on it.
            let made = crate::host::with_local_reclaim(
                create,
                |e| crate::resource::pc_native_profile::enabled()
                    && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY,
                crate::pool::trim_local_for_allocation,
            ).and_then(|heap| {
                crate::host::mapped(device)?;
                Ok(heap)
            });
            let heap = match made {
                Ok(heap) => heap,
                Err(e) => {
                    crate::residency::allocation_error(&e);
                    tracing::warn!(error = %e, "tile heap not admitted; mip upload remains pending");
                    return None;
                }
            };
            let fresh = Heap {
                heap,
                free: vec![(0, HEAP_TILES)],
            };
            STATS[3].fetch_add(u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
            match pool.iter().position(Option::is_none) {
                Some(index) => {
                    pool[index] = Some(fresh);
                    index
                }
                None => {
                    pool.push(Some(fresh));
                    pool.len() - 1
                }
            }
        }
    };
    let h = pool[index].as_mut()?;
    let runs = take_runs(&mut h.free, count)?;
    Some((h.heap.clone(), index, runs))
}

/// Gives the runs `runs` of the pool's heap at `index` back; runs that
/// touch become one. A heap with every tile free goes back to the card,
/// unless it is the pool's only one. (Called when the texture that held
/// the tiles is dropped: nothing on the card reads through its mappings
/// any more, as for any host texture that is dropped.)
pub(super) fn give_back(index: usize, runs: &[(u32, u32)]) {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(h)) = pool.get_mut(index) else {
        return;
    };
    h.free.extend_from_slice(runs);
    h.free.sort_unstable();
    let mut joined: Vec<(u32, u32)> = Vec::with_capacity(h.free.len());
    for &(from, tiles) in &h.free {
        match joined.last_mut() {
            Some(last) if last.0 + last.1 == from => last.1 += tiles,
            _ => joined.push((from, tiles)),
        }
    }
    h.free = joined;
    let all_free = whole_free(&h.free, HEAP_TILES);
    if all_free && pool.iter().flatten().count() > 1 {
        pool[index] = None;
        STATS[3].fetch_sub(u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
        STATS[8].fetch_add(1, Ordering::Relaxed);
    }
}

/// Consume an ordered free-list prefix, moving the surviving suffix at most
/// once. On insufficient capacity, leave the input unchanged.
pub(super) fn take_runs(free: &mut Vec<(u32, u32)>, count: u32) -> Option<Vec<(u32, u32)>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let mut runs = Vec::new();
    let mut left = count;
    let mut consumed = 0;
    for &(start, tiles) in free.iter() {
        let part = tiles.min(left);
        runs.push((start, part));
        left -= part;
        if part == tiles {
            consumed += 1;
        }
        if left == 0 {
            break;
        }
    }
    if left != 0 {
        return None;
    }
    if let Some(&(start, part)) = runs.last() {
        if let Some(next) = free.get_mut(consumed) {
            if next.0 == start {
                *next = (start + part, next.1 - part);
            }
        }
    }
    free.drain(..consumed);
    Some(runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_local_heap_requires_the_entire_canonical_range() {
        assert!(whole_free(&[(0, 1024)], 1024));
        assert!(!whole_free(&[], 1024));
        assert!(!whole_free(&[(0, 1023)], 1024));
        assert!(!whole_free(&[(1, 1024)], 1024));
        assert!(!whole_free(&[(0, 512), (0, 512)], 1024));
        assert!(!whole_free(&[(0, 512), (512, 512)], 1024));
        assert!(!whole_free(&[(0, 0)], 0));
    }

    fn legacy(free: &mut Vec<(u32, u32)>, mut left: u32) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        while left > 0 {
            let (start, tiles) = free[0];
            let part = tiles.min(left);
            out.push((start, part));
            if part == tiles {
                free.remove(0);
            } else {
                free[0] = (start + part, tiles - part);
            }
            left -= part;
        }
        out
    }
    #[test]
    fn prefix_take_matches_legacy_and_preserves_insufficient_pool() {
        let input: Vec<_> = (0..128).map(|i| (i * 8, 1 + i % 4)).collect();
        let total = input.iter().map(|x| x.1).sum::<u32>();
        for count in 0..=total {
            let (mut a, mut b) = (input.clone(), input.clone());
            assert_eq!(take_runs(&mut a, count), Some(legacy(&mut b, count)));
            assert_eq!(a, b);
        }
        let mut a = input.clone();
        assert_eq!(take_runs(&mut a, total + 1), None);
        assert_eq!(a, input);
    }
    #[test]
    #[ignore]
    fn benchmark_fragmented_tile_prefix() {
        use std::{hint::black_box, time::Instant};
        for n in [8, 64, 512] {
            let input: Vec<_> = (0..n).map(|i| (i * 2, 1)).collect();
            let mut times = [[0.; 9]; 2];
            for round in 0..9 {
                for j in 0..2 {
                    let mode = (round + j) % 2;
                    let mut elapsed = 0.;
                    for _ in 0..2048 {
                        let mut free = input.clone();
                        let start = Instant::now();
                        let out = if mode == 0 {
                            legacy(black_box(&mut free), n / 2)
                        } else {
                            take_runs(black_box(&mut free), n / 2).unwrap()
                        };
                        elapsed += start.elapsed().as_secs_f64() * 1e6;
                        black_box((out, free));
                    }
                    times[mode][round] = elapsed / 2048.;
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            println!(
                "runs={n} old_us={:.3} new_us={:.3} ratio={:.3}",
                times[0][4],
                times[1][4],
                times[0][4] / times[1][4]
            );
        }
    }
}
