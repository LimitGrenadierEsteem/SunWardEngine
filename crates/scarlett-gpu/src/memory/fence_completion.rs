//! Common interpretation of D3D12 fence observations.
//! UINT64_MAX denotes device removal, never successful completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Observation {
    Pending,
    Reached,
    Removed,
}

#[inline]
pub(crate) fn classify(value: u64, target: u64) -> Observation {
    if value == u64::MAX {
        Observation::Removed
    } else if value >= target {
        Observation::Reached
    } else {
        Observation::Pending
    }
}

/// Avoid registering a wait once a fence is observed reached or removed.
/// A wait callback must return a fresh observation; an event wake alone
/// is not proof of completion. The caller must still check the result.
#[inline]
pub(crate) fn observe_or_wait(value: u64, target: u64, wait: impl FnOnce() -> u64) -> u64 {
    match classify(value, target) {
        Observation::Pending => wait(),
        Observation::Reached | Observation::Removed => value,
    }
}

#[inline]
pub(crate) fn reached(value: u64, target: u64) -> bool {
    classify(value, target) == Observation::Reached
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fence_sentinel_and_boundaries() {
        assert_eq!(classify(0, 0), Observation::Reached);
        assert_eq!(classify(9, 10), Observation::Pending);
        assert_eq!(classify(10, 10), Observation::Reached);
        assert_eq!(classify(11, 10), Observation::Reached);
        assert_eq!(classify(u64::MAX - 1, u64::MAX), Observation::Pending);
        for target in [0, 1, 10, u64::MAX] {
            assert_eq!(classify(u64::MAX, target), Observation::Removed);
            assert!(!reached(u64::MAX, target));
        }
    }
    #[test]
    fn already_observed_fences_do_not_arm_an_event() {
        for value in [10, 11, u64::MAX] {
            assert_eq!(
                observe_or_wait(value, 10, || panic!("unexpected wait")),
                value
            );
        }
    }
    #[test]
    fn pending_wait_needs_fresh_verified_completion() {
        for result in [9, 10, 11, u64::MAX] {
            let mut calls = 0;
            let value = observe_or_wait(8, 10, || {
                calls += 1;
                result
            });
            assert_eq!(calls, 1);
            assert_eq!(value, result);
            assert_eq!(reached(value, 10), result == 10 || result == 11);
        }
    }
}
