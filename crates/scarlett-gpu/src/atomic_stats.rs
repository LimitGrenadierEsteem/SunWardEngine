//! Common fixed-size telemetry snapshots, with no dynamic allocation.
use std::sync::atomic::{AtomicU64, Ordering};

/// Cumulative observations; never reset lifetime or peak counters.
#[inline]
pub(crate) fn read<const N: usize>(counters: &[AtomicU64; N]) -> [u64; N] {
    counters.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// Read and reset independent interval counters. Each increment belongs to
/// exactly one interval, though an array is not a transactional snapshot.
#[inline]
pub(crate) fn take<const N: usize>(counters: &[AtomicU64; N]) -> [u64; N] {
    counters.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
}

#[inline]
pub(crate) fn per_frame<const N: usize>(values: [u64; N], unit: f64, frames: f64) -> [f64; N] {
    values.map(|n| n as f64 / unit / frames)
}

#[inline]
pub(crate) fn take_per_frame<const N: usize>(
    counters: &[AtomicU64; N],
    unit: f64,
    frames: f64,
) -> [f64; N] {
    per_frame(take(counters), unit, frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_do_not_reset_and_takes_do() {
        let c = [
            AtomicU64::new(1),
            AtomicU64::new(77),
            AtomicU64::new(u64::MAX),
        ];
        assert_eq!(read(&c), [1, 77, u64::MAX]);
        assert_eq!(read(&c), [1, 77, u64::MAX]);
        assert_eq!(take(&c), [1, 77, u64::MAX]);
        assert_eq!(take(&c), [0; 3]);
    }

    #[test]
    fn per_frame_preserves_previous_scaling_and_order() {
        let v = [0, 17, 1000000, u64::MAX];
        for unit in [1.0, 1000.0, 1e6] {
            for frames in [1.0, 17.0, 59.94] {
                let old: Vec<_> = v.iter().map(|&n| n as f64 / unit / frames).collect();
                assert_eq!(per_frame(v, unit, frames).as_slice(), old);
                let c = v.map(AtomicU64::new);
                assert_eq!(take_per_frame(&c, unit, frames).as_slice(), old);
                assert_eq!(read(&c), [0; 4]);
            }
        }
        let empty: [AtomicU64; 0] = [];
        assert_eq!(take(&empty), []);
    }

    #[test]
    fn concurrent_interval_reads_conserve_all_increments() {
        use std::sync::atomic::AtomicBool;
        let c = [AtomicU64::new(0), AtomicU64::new(0)];
        let done = AtomicBool::new(false);
        let sums = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let mut sums = [0, 0];
                while !done.load(Ordering::Acquire) {
                    let v = take(&c);
                    for i in 0..2 {
                        sums[i] += v[i];
                    }
                    std::thread::yield_now();
                }
                let v = take(&c);
                for i in 0..2 {
                    sums[i] += v[i];
                }
                sums
            });
            let writers: Vec<_> = (0..4)
                .map(|i| {
                    let c = &c;
                    s.spawn(move || {
                        for _ in 0..20000 {
                            c[i % 2].fetch_add(1, Ordering::Relaxed);
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().unwrap();
            }
            done.store(true, Ordering::Release);
            reader.join().unwrap()
        });
        assert_eq!(sums, [40000, 40000]);
        assert_eq!(read(&c), [0, 0]);
    }
}
