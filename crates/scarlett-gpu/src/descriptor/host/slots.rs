/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
pub(super) struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    pub(super) fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    pub(super) fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    pub(super) fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    pub(super) fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(
                n,
                bits.load(std::sync::atomic::Ordering::Acquire),
                &mut out,
                &which,
            );
        }
        out
    }

    /// Enumerate just one round's partition. For divisors of 64, mask
    /// the word before enumerating its bits; every word has the same phase.
    pub(super) fn part(&self, part: u32, parts: u32) -> Vec<u32> {
        assert!(parts != 0 && part < parts);
        if 64 % parts != 0 {
            return self.all(|slot| slot % parts == part);
        }
        let mask = (part..64)
            .step_by(parts as usize)
            .fold(0u64, |mask, bit| mask | (1u64 << bit));
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(
                n,
                bits.load(std::sync::atomic::Ordering::Acquire) & mask,
                &mut out,
                &|_| true,
            );
        }
        out
    }

    /// All of them, and none is left.
    pub(super) fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Compare the old predicate walk and the masked path using the same
    /// snapshots. Run in an optimized test binary; not a frame benchmark.
    #[test]
    #[ignore]
    fn benchmark_masked_partition() {
        use std::{hint::black_box, time::Instant};
        let set = Slots::new(1_048_576);
        for n in 0..72_000u32 {
            set.put((n * 7919) % 1_048_576);
        }
        for part in 0..16 {
            assert_eq!(set.part(part, 16), set.all(|s| s % 16 == part));
        }
        let run = |masked: bool| {
            let start = Instant::now();
            for n in 0..512u32 {
                let p = black_box(n % 16);
                let out = if masked {
                    set.part(p, 16)
                } else {
                    set.all(|s| s % 16 == p)
                };
                black_box(out);
            }
            start.elapsed().as_secs_f64() * 1e6 / 512.
        };
        let mut old = Vec::new();
        let mut new = Vec::new();
        for n in 0..9 {
            if n % 2 == 0 {
                old.push(run(false));
                new.push(run(true));
            } else {
                new.push(run(true));
                old.push(run(false));
            }
        }
        old.sort_by(f64::total_cmp);
        new.sort_by(f64::total_cmp);
        println!(
            "partition_us median old={:.3} masked={:.3} speedup={:.3}x",
            old[4],
            new[4],
            old[4] / new[4]
        );
    }

    #[test]
    fn masked_partition_matches_predicate_and_keeps_changes() {
        let set = Slots::new(1000);
        for slot in 0..1000 {
            if slot % 3 != 1 {
                set.put(slot);
            }
        }
        for parts in [1, 2, 3, 4, 5, 8, 16, 32, 64, 65] {
            for part in 0..parts {
                assert_eq!(set.part(part, parts), set.all(|slot| slot % parts == part));
            }
        }
        let expected = set.all(|_| true);
        assert_eq!(set.take(), expected);
        assert!(set.part(0, 16).is_empty());
    }
}
