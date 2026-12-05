//! Ordered, generation-preserving returns of staging ranges.
//! Only the completed submission frontier may make a range reusable.
use super::Piece;
use std::collections::BTreeMap;

pub(super) struct FenceReturns {
    buckets: BTreeMap<u64, Bucket>,
    // Most polls occur before the GPU reaches the first pending fence.
    first: Option<u64>,
    count: usize,
    bytes: u64,
}

#[derive(Default)]
struct Bucket {
    pieces: Vec<Piece>,
    bytes: u64,
}

impl FenceReturns {
    pub(super) const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            first: None,
            count: 0,
            bytes: 0,
        }
    }
    pub(super) fn push(&mut self, submission: u64, piece: Piece) {
        let bucket = self.buckets.entry(submission).or_default();
        bucket.pieces.push(piece);
        bucket.bytes += piece.len;
        self.first = Some(self.first.map_or(submission, |v| v.min(submission)));
        self.count += 1;
        self.bytes += piece.len;
    }
    pub(super) fn pop_ready(&mut self, completed: u64) -> Option<Vec<Piece>> {
        if self.first? > completed {
            return None;
        }
        let (_, bucket) = self.buckets.pop_first().expect("checked first bucket");
        self.first = self.buckets.first_key_value().map(|(&at, _)| at);
        self.count -= bucket.pieces.len();
        self.bytes -= bucket.bytes;
        Some(bucket.pieces)
    }
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.count
    }
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    fn piece(i: usize) -> Piece {
        Piece {
            block: i / 64,
            generation: 1,
            allocation: i as u64 + 1,
            start: (i % 64) as u64 * 512,
            len: 512,
        }
    }
    #[test]
    fn matches_unordered_scan_with_interleaved_returns_and_completion() {
        let mut old = VecDeque::new();
        let mut new = FenceReturns::new();
        for frame in 0..256u64 {
            for j in 0..73 {
                let i = frame as usize * 73 + j;
                let at = frame + (i * 37 % 31) as u64;
                let p = piece(i);
                old.push_back((at, p));
                new.push(at, p);
            }
            let mut a = Vec::new();
            let mut b = Vec::new();
            for _ in 0..old.len() {
                let (at, p) = old.pop_front().unwrap();
                if at <= frame {
                    a.push(p)
                } else {
                    old.push_back((at, p))
                }
            }
            while let Some(p) = new.pop_ready(frame) {
                b.extend(p)
            }
            a.sort_by_key(|p| (p.block, p.start));
            b.sort_by_key(|p| (p.block, p.start));
            assert_eq!(a, b);
            assert_eq!(old.len(), new.len());
            assert_eq!(old.iter().map(|(_, p)| p.len).sum::<u64>(), new.bytes());
        }
        let mut remaining = 0;
        while let Some(p) = new.pop_ready(u64::MAX) {
            remaining += p.len()
        }
        assert_eq!(remaining, old.len());
        assert_eq!(new.len(), 0);
        assert_eq!(new.bytes(), 0);
    }
    #[test]
    #[ignore = "release microbenchmark: mixed fence return and completion"]
    fn benchmark_mixed_fence_churn() {
        use std::{hint::black_box, time::Instant};
        const FRAMES: u64 = 256;
        const RETURNS: usize = 256;
        const POLLS: usize = 32;
        let mut samples = [[0.; 9]; 2];
        for round in 0..9 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let mut old = VecDeque::new();
                let mut new = FenceReturns::new();
                let mut released = 0usize;
                let start = Instant::now();
                for frame in 0..FRAMES {
                    for i in 0..RETURNS {
                        let at = frame + 1 + (i * 37 % 32) as u64;
                        let p = black_box(piece(frame as usize * RETURNS + i));
                        if mode == 0 {
                            old.push_back((at, p))
                        } else {
                            new.push(at, p)
                        }
                    }
                    for _ in 0..POLLS {
                        let completed = black_box(frame);
                        if mode == 0 {
                            for _ in 0..old.len() {
                                let (at, p) = old.pop_front().unwrap();
                                if at > completed {
                                    old.push_back((at, p));
                                } else {
                                    black_box(p);
                                    released += 1;
                                }
                            }
                        } else {
                            while let Some(p) = new.pop_ready(completed) {
                                released += p.len();
                                for v in p {
                                    black_box(v);
                                }
                            }
                        }
                    }
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(
                    released + if mode == 0 { old.len() } else { new.len() },
                    FRAMES as usize * RETURNS
                );
            }
        }
        for r in &mut samples {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "fence_churn frames={FRAMES} returns={RETURNS} polls={POLLS} scan_ms={:.6} ordered_ms={:.6} speedup={:.3}",
            samples[0][4],
            samples[1][4],
            samples[0][4] / samples[1][4]
        );
    }

    #[test]
    #[ignore = "release microbenchmark: allocation polling while GPU is behind"]
    fn benchmark_pending_fence_poll() {
        use std::{hint::black_box, time::Instant};
        const N: usize = 16384;
        const POLLS: usize = 2048;
        let mut samples = [[0.; 9]; 2];
        for round in 0..9 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let mut old = VecDeque::new();
                let mut new = FenceReturns::new();
                for i in 0..N {
                    let at = 100 + (i * 37 % 64) as u64;
                    if mode == 0 {
                        old.push_back((at, piece(i)))
                    } else {
                        new.push(at, piece(i))
                    }
                }
                let start = Instant::now();
                for _ in 0..POLLS {
                    let completed = black_box(99);
                    if mode == 0 {
                        for _ in 0..old.len() {
                            let (at, p) = old.pop_front().unwrap();
                            if at > completed {
                                old.push_back((at, p));
                            } else {
                                panic!("early release")
                            }
                        }
                        black_box(&old);
                    } else {
                        assert!(black_box(new.pop_ready(completed)).is_none());
                    }
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                if mode == 0 {
                    assert_eq!(old.len(), N)
                } else {
                    assert_eq!(new.len(), N)
                }
            }
        }
        for r in &mut samples {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "fence_poll pending={N} polls={POLLS} scan_ms={:.6} ordered_ms={:.6} speedup={:.2}",
            samples[0][4],
            samples[1][4],
            samples[0][4] / samples[1][4]
        );
    }
}

#[cfg(test)]
#[test]
fn cached_frontier_and_bucket_bytes_survive_out_of_order_returns() {
    let mut q = FenceReturns::new();
    let piece = |allocation, len| Piece {
        block: 0,
        generation: 1,
        allocation,
        start: 0,
        len,
    };
    let a = piece(1, 11);
    let b = piece(2, 31);
    let c = piece(3, 71);
    q.push(u64::MAX, a);
    q.push(9, b);
    q.push(9, c);
    assert_eq!(q.bytes(), 113);
    assert_eq!(q.pop_ready(8), None);
    assert_eq!(q.pop_ready(9), Some(vec![b, c]));
    assert_eq!(q.bytes(), 11);
    assert_eq!(q.pop_ready(u64::MAX - 1), None);
    assert_eq!(q.pop_ready(u64::MAX), Some(vec![a]));
    assert_eq!(q.pop_ready(u64::MAX), None);
    assert_eq!(q.bytes(), 0);
    q.push(0, c);
    assert_eq!(q.pop_ready(0), Some(vec![c]));
    assert_eq!(q.bytes(), 0);
}
