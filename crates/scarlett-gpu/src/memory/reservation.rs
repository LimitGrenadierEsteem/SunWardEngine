//! Atomic admission credits. These bound pending work, not actual OS residency.
use std::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
};

pub(crate) struct Budget {
    used: AtomicU64,
    peak: AtomicU64,
    refused: AtomicU64,
}
impl Budget {
    pub(crate) const fn new() -> Self {
        Self {
            used: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            refused: AtomicU64::new(0),
        }
    }
    pub(crate) fn reserve(&self, bytes: u64, limit: u64) -> Option<Lease<'_>> {
        if bytes == 0 {
            return None;
        }
        match self.used.fetch_update(AcqRel, Acquire, |used| {
            used.checked_add(bytes).filter(|&next| next <= limit)
        }) {
            Ok(old) => {
                self.peak.fetch_max(old + bytes, Relaxed);
                Some(Lease {
                    budget: self,
                    bytes: AtomicU64::new(bytes),
                })
            }
            Err(_) => {
                self.refused.fetch_add(1, Relaxed);
                None
            }
        }
    }
    pub(crate) fn snapshot(&self) -> [u64; 3] {
        [
            self.used.load(Acquire),
            self.peak.load(Relaxed),
            self.refused.load(Relaxed),
        ]
    }
}

/// One credit per operation; explicit completion and Drop are idempotent.
pub(crate) struct Lease<'a> {
    budget: &'a Budget,
    bytes: AtomicU64,
}
impl Lease<'_> {
    pub(crate) fn release(&self) {
        let n = self.bytes.swap(0, AcqRel);
        if n != 0 {
            self.budget.used.fetch_sub(n, AcqRel);
        }
    }
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_limit_and_rollback() {
        let b = Budget::new();
        let a = b.reserve(60, 100).unwrap();
        assert!(b.reserve(41, 100).is_none());
        let c = b.reserve(40, 100).unwrap();
        assert_eq!(b.snapshot(), [100, 100, 1]);
        a.release();
        a.release();
        drop(a);
        assert_eq!(b.snapshot()[0], 40);
        drop(c);
        assert_eq!(b.snapshot()[0], 0);
        assert!(b.reserve(u64::MAX, u64::MAX).is_some());
    }
    #[test]
    fn concurrent_reservations_cannot_oversubscribe() {
        let b = Budget::new();
        let barrier = std::sync::Barrier::new(16);
        let admitted = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..16 {
                s.spawn(|| {
                    let lease = b.reserve(10, 70);
                    if lease.is_some() {
                        admitted.fetch_add(1, Relaxed);
                    }
                    barrier.wait();
                    assert!(b.snapshot()[0] <= 70);
                    barrier.wait();
                    drop(lease);
                });
            }
        });
        assert_eq!(admitted.load(Relaxed), 7);
        assert_eq!(b.snapshot(), [0, 70, 9]);
    }
    #[test]
    fn reduced_limit_rejects_growth_without_revoking_owners() {
        let b = Budget::new();
        let a = b.reserve(80, 100).unwrap();
        assert!(b.reserve(1, 50).is_none());
        assert_eq!(b.snapshot()[0], 80);
        drop(a);
        assert!(b.reserve(50, 50).is_some());
    }
}
