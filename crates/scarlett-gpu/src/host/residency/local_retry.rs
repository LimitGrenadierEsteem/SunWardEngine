//! Bounded DEFAULT-resource recovery. No fallback memory domain and no
//! retries after arbitrary HRESULTs. The failed owner must already be gone.
pub(crate) fn with_local_reclaim<T, E>(
    mut create: impl FnMut() -> Result<T, E>,
    is_oom: impl Fn(&E) -> bool,
    reclaim: impl FnOnce() -> u64,
) -> Result<T, E> {
    match create() {
        Err(error) if is_oom(&error) && reclaim() != 0 => create(),
        result => result,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    #[test]
    fn denied_budget_without_reclaim_never_publishes_or_retries() {
        let calls = Cell::new(0);
        let result: Result<(), u32> = with_local_reclaim(
            || { calls.set(calls.get() + 1); Err(1) }, |e| *e == 1, || 0);
        assert_eq!(result, Err(1));
        assert_eq!(calls.get(), 1);
    }
    #[test]
    fn budget_reclaimed_once_retries_the_same_domain() {
        let calls = Cell::new(0);
        let result = with_local_reclaim(
            || { let n = calls.get(); calls.set(n + 1); if n == 0 { Err(1) } else { Ok(7) } },
            |e| *e == 1, || 65536);
        assert_eq!(result, Ok(7));
        assert_eq!(calls.get(), 2);
    }
    #[test]
    fn sustained_budget_exhaustion_is_a_real_error() {
        let calls = Cell::new(0);
        let result: Result<(), u32> = with_local_reclaim(
            || { calls.set(calls.get() + 1); Err(1) }, |e| *e == 1, || 65536);
        assert_eq!(result, Err(1));
        assert_eq!(calls.get(), 2);
    }
    #[test]
    fn invalid_resource_is_not_an_oom_retry() {
        let result: Result<(), u32> = with_local_reclaim(
            || Err(2), |e| *e == 1, || panic!("non-OOM must not reclaim"));
        assert_eq!(result, Err(2));
    }
}
