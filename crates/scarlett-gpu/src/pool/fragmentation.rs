//! Optional staging best-fit and periodic fragmentation census.
use super::*;

pub(super) fn best_fit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_STAGING_BEST_FIT").is_some_and(|v| v == "1"))
}

impl<B: Clone> Pool<B> {
    /// Prefer the smallest fitting interval; ties preserve block/offset order.
    /// This is used only after staging ranges become eligible for reuse.
    pub(super) fn take_best_fit(&mut self, len: u64, align: u64) -> Option<(usize, u64)> {
        let mut best: Option<(u64, usize, u64, u64)> = None;
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let Some(b) = b else { continue };
            let Some((start, size, at)) = b.free.best_fit(len, align) else {
                continue;
            };
            if best.is_none_or(|(z, _, _, _)| size < z) {
                best = Some((size, i, start, at));
                if size == len {
                    break;
                }
            }
        }
        let (size, i, start, at) = best?;
        Some((i, self.blocks[i].as_mut()?.free.cut(start, size, at, len)))
    }

    fn fragmentation(&self) -> [u64; 4] {
        let (mut free, mut largest, mut ranges, mut sum_largest) = (0, 0, 0, 0);
        for b in self.blocks.iter().flatten() {
            let max = b.free.largest();
            free += b.free.bytes();
            largest = largest.max(max);
            ranges += b.free.count() as u64;
            sum_largest += max;
        }
        [free, largest, ranges, free - sum_largest]
    }
}

/// Free bytes, largest single free interval, interval count, and free bytes
/// outside the largest interval of each block. Inter-block separation is
/// intentionally distinct from within-block fragmentation.
pub(crate) fn staging_fragmentation() -> [u64; 4] {
    lock(&STAGING).fragmentation()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn best_fit_preserves_large_range_and_avoids_growth() {
        let run = |best: bool| {
            let mut p = Pool::new(8);
            let a = p.add_sized(1, 0, 8 << 20);
            let b = p.add_sized(2, 0, 8 << 20);
            p.blocks[b]
                .as_mut()
                .unwrap()
                .free
                .take(6 << 20, 512)
                .unwrap();
            let take = |p: &mut Pool<u32>, len| {
                if best {
                    p.take_best_fit(len, 512)
                } else {
                    p.blocks
                        .iter_mut()
                        .enumerate()
                        .find_map(|(i, b)| Some((i, b.as_mut()?.free.take(len, 512)?)))
                }
            };
            let (i, _) = take(&mut p, 2 << 20).unwrap();
            assert_eq!(i, if best { b } else { a });
            assert_eq!(p.fragmentation()[0], 8 << 20);
            take(&mut p, 8 << 20).is_some()
        };
        assert!(!run(false));
        assert!(run(true));
    }

    #[test]
    #[ignore = "native D3D12 fragmented upload block placement comparison"]
    fn native_fragmentation_placement() {
        use std::time::Instant;
        const M: u64 = 1 << 20;
        let host = crate::host::host().expect("native D3D12 device");
        drop(host.upload_buffer(16 * M).unwrap());
        let mut samples = [[0.; 5]; 2];
        for round in 0..5 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let start = Instant::now();
                let mut p = Pool::new(8);
                let mut creates = 2;
                let a = p.add_sized(host.upload_buffer(16 * M).unwrap(), 0, 16 * M);
                let b = p.add_sized(host.upload_buffer(16 * M).unwrap(), 0, 16 * M);
                let mut pieces = Vec::new();
                for (i, len) in [(a, 8 * M), (b, 14 * M)] {
                    let at = p.blocks[i].as_mut().unwrap().free.take(len, 512).unwrap();
                    pieces.push(p.finish_piece(i, at, len).unwrap());
                }
                // Two eligible free intervals: 8 MiB then 2 MiB.
                assert_eq!(p.fragmentation()[0], 10 * M);
                for len in [2 * M, 8 * M] {
                    let found = if mode == 1 {
                        p.take_best_fit(len, 512)
                    } else {
                        p.blocks
                            .iter_mut()
                            .enumerate()
                            .find_map(|(i, b)| Some((i, b.as_mut()?.free.take(len, 512)?)))
                    };
                    let (i, at) = found.unwrap_or_else(|| {
                        creates += 1;
                        let i = p.add_sized(host.upload_buffer(16 * M).unwrap(), 0, 16 * M);
                        (
                            i,
                            p.blocks[i].as_mut().unwrap().free.take(len, 512).unwrap(),
                        )
                    });
                    pieces.push(p.finish_piece(i, at, len).unwrap());
                }
                let cap = p.capacity();
                assert_eq!(cap, if mode == 1 { 32 * M } else { 48 * M });
                assert_eq!(creates, if mode == 1 { 2 } else { 3 });
                // Every live range has exclusive ownership; touch and verify
                // all bytes, then retire only never-submitted test allocations.
                for (i, (piece, (_, data), _)) in pieces.iter().enumerate() {
                    unsafe {
                        std::ptr::write_bytes(
                            data.add(piece.start as usize),
                            (i + 1) as u8,
                            piece.len as usize,
                        );
                    }
                }
                for (i, (piece, (_, data), _)) in pieces.into_iter().enumerate() {
                    let range = unsafe {
                        std::slice::from_raw_parts(
                            data.add(piece.start as usize),
                            piece.len as usize,
                        )
                    };
                    assert!(range.iter().all(|&x| x == (i + 1) as u8));
                    p.give_fenced(piece, 0);
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                println!(
                    "fragmentation_native mode={mode} creates={creates} capacity_mib={} ms={:.3}",
                    cap / M,
                    samples[mode][round]
                );
                assert_eq!(p.trim_empty(0), cap);
            }
        }
        for (mode, v) in samples.iter_mut().enumerate() {
            v.sort_by(f64::total_cmp);
            println!("fragmentation_native_median mode={mode} ms={:.3}", v[2]);
        }
        assert!(unsafe { host.device().GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn fragmentation_separates_inter_and_intra_block_free_space() {
        let mut p = Pool::new(8);
        let a = p.add_sized(1, 0, 8192);
        p.add_sized(2, 0, 4096);
        let r = &mut p.blocks[a].as_mut().unwrap().free;
        r.take(2048, 1).unwrap();
        r.take(2048, 1).unwrap();
        r.take(2048, 1).unwrap();
        r.give(0, 2048);
        assert_eq!(p.fragmentation(), [8192, 4096, 3, 2048]);
    }
}
