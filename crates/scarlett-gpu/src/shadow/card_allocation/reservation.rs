//! Checked byte reservation, with rollback until allocation succeeds.
use std::sync::atomic::{AtomicU64, Ordering};
/// Local budget headroom for optional device-local mirrors.
pub(in crate::shadow) fn local_mirror_fits(
    budget: u64,
    used: u64,
    size: u64,
    percent: u64,
) -> bool {
    size != 0
        && budget != 0
        && percent <= 100
        && u128::from(used) + u128::from(size) <= u128::from(budget) * u128::from(percent) / 100
}

/// Optional copies require a current local-budget sample under V6.
/// Old contracts retain the explicit unknown-budget fallback.
pub(super) fn sampled_mirror_fits(
    sample: Option<[u64; 2]>,
    size: u64,
    percent: u64,
    require_sample: bool,
) -> bool {
    match sample {
        Some([budget, used]) => local_mirror_fits(budget, used, size, percent),
        None => !require_sample && size != 0 && percent <= 100,
    }
}

/// Reserve a window's bytes before allocating it. Never publish an
/// over-limit counter, even transiently, or wrap on malformed sizes.
/// Existing lifetime accounting releases this reservation on failure
/// or on resource retirement.
fn reserve_window_bytes(counter: &AtomicU64, size: u64, limit: u64) -> bool {
    if size == 0 {
        return false;
    }
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(size).filter(|&next| next <= limit)
        })
        .is_ok()
}

#[cfg(test)]
mod native_window_admission_tests {
    use super::{AtomicU64, Ordering, reserve_window_bytes};

    #[test]
    fn native_window_admission_is_bounded_and_nonwrapping() {
        let used = AtomicU64::new(8);
        assert!(reserve_window_bytes(&used, 2, 10));
        assert!(!reserve_window_bytes(&used, 1, 10));
        assert!(!reserve_window_bytes(&used, u64::MAX, u64::MAX));
        assert!(!reserve_window_bytes(&used, 0, 10));
        assert_eq!(used.load(Ordering::Acquire), 10);
        used.fetch_sub(2, Ordering::Release);
        assert!(reserve_window_bytes(&used, 2, 10));
    }

    #[test]
    fn concurrent_native_window_admission_never_exceeds_limit() {
        let used = AtomicU64::new(0);
        let accepted = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..32 {
                        if reserve_window_bytes(&used, 1, 73) {
                            accepted.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(used.load(Ordering::Acquire), 73);
        assert_eq!(accepted.load(Ordering::Acquire), 73);
    }
}

#[cfg(test)]
mod native_local_mirror_tests {
    use super::*;
    #[test]
    fn native_local_mirror_admission_respects_headroom() {
        assert!(local_mirror_fits(1000, 700, 100, 80));
        assert!(!local_mirror_fits(1000, 700, 101, 80));
        assert!(!local_mirror_fits(1000, 900, 1, 80));
        assert!(!local_mirror_fits(0, 0, 1, 80));
        assert!(!local_mirror_fits(u64::MAX, u64::MAX - 1, 2, 100));
        assert!(!local_mirror_fits(1000, 0, 0, 80));
    }
}

pub(super) struct Reservation<'a> {
    counter: &'a AtomicU64,
    size: u64,
    committed: bool,
}
impl<'a> Reservation<'a> {
    pub(super) fn acquire(counter: &'a AtomicU64, size: u64, limit: u64) -> Option<Self> {
        reserve_window_bytes(counter, size, limit)
            .then_some(())
            .map(|()| Self {
                counter,
                size,
                committed: false,
            })
    }

    /// The caller's resource lifetime accounting takes over on success.
    pub(super) fn finish<T>(mut self, result: Option<T>) -> Option<T> {
        self.committed = result.is_some();
        result
    }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.counter.fetch_sub(self.size, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
#[test]
fn reservation_rolls_back_failure_and_unwind_but_not_success() {
    let count = AtomicU64::new(0);
    assert!(Reservation::acquire(&count, 12, 10).is_none());
    assert_eq!(count.load(Ordering::Acquire), 0);
    let r = Reservation::acquire(&count, 8, 10).unwrap();
    assert!(Reservation::acquire(&count, 3, 10).is_none());
    assert_eq!(r.finish(None::<u32>), None);
    assert_eq!(count.load(Ordering::Acquire), 0);
    let result = std::panic::catch_unwind(|| {
        let _r = Reservation::acquire(&count, 10, 10).unwrap();
        panic!("test reservation unwind");
    });
    assert!(result.is_err());
    assert_eq!(count.load(Ordering::Acquire), 0);
    assert_eq!(
        Reservation::acquire(&count, 7, 10).unwrap().finish(Some(5)),
        Some(5)
    );
    assert_eq!(count.load(Ordering::Acquire), 7);
}

#[cfg(test)]
#[test]
fn pc_optional_mirrors_require_a_budget_without_overflow() {
    assert!(!sampled_mirror_fits(None, 4096, 80, true));
    assert!(sampled_mirror_fits(None, 4096, 80, false));
    assert!(!sampled_mirror_fits(Some([0, 0]), 4096, 80, true));
    assert!(!sampled_mirror_fits(Some([1000, 799]), 2, 80, true));
    assert!(sampled_mirror_fits(Some([1000, 799]), 1, 80, true));
    assert!(local_mirror_fits(u64::MAX, u64::MAX - 1, 1, 100));
    assert!(!local_mirror_fits(u64::MAX, u64::MAX, 1, 100));
    assert!(local_mirror_fits(199, 0, 159, 80));
    assert!(!local_mirror_fits(199, 0, 160, 80));
}
