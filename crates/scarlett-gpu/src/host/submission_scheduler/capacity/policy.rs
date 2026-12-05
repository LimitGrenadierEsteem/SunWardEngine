//! Pure admission policy and fixed wait snapshots.
pub(in crate::host::submission_scheduler) fn byte_capacity_ready(
    current: u64,
    incoming: u64,
    limit: u64,
) -> bool {
    // An individually oversized mandatory submission must make progress.
    limit == 0 || current == 0 || (current < limit && incoming <= limit - current)
}
pub(in crate::host::submission_scheduler) fn admission_limit(
    limit: usize,
    incoming_lists: usize,
) -> usize {
    // flight_capacity_ready uses a strict "current < limit" check. Reserve
    // room for the incoming list batch before allowing it to be submitted.
    limit
        .saturating_sub(incoming_lists)
        .saturating_add(1)
        .max(1)
}

/// Fixed limits for a single admission wait; a producer samples the
/// adaptive policy again after reacquiring submitted. Completion of its
/// own already-published flight may end a post-publication wait.
#[derive(Clone, Copy)]
pub(super) struct Capacity {
    lists: usize,
    bytes: u64,
    incoming: u64,
}
impl Capacity {
    pub(super) const fn new(lists: usize, bytes: u64, incoming: u64) -> Self {
        Self {
            lists,
            bytes,
            incoming,
        }
    }
    pub(super) fn ready(
        self,
        lists: usize,
        bytes: u64,
        own: Option<u64>,
        finished: impl FnOnce() -> u64,
    ) -> bool {
        (lists < self.lists && byte_capacity_ready(bytes, self.incoming, self.bytes))
            || own.is_some_and(|n| finished() >= n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_matches_reference_through_capacity_and_completion_changes() {
        for limit in [1, 8, 16, 128, 256] {
            for incoming_lists in [1, 7, 128, 512] {
                let lists_limit = admission_limit(limit, incoming_lists);
                for byte_limit in [0, 64, 128, u64::MAX] {
                    for incoming in [0, 1, 64, 129, u64::MAX] {
                        let cap = Capacity::new(lists_limit, byte_limit, incoming);
                        for lists in [0, 1, 7, 16, 127, 256] {
                            for bytes in [0, 1, 63, 64, 128, u64::MAX] {
                                for (own, finished) in [(None, 0), (Some(9), 8), (Some(9), 9)] {
                                    let expected = own.is_some_and(|n| finished >= n)
                                        || (lists < lists_limit
                                            && byte_capacity_ready(bytes, incoming, byte_limit));
                                    assert_eq!(cap.ready(lists, bytes, own, || finished), expected);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn no_completion_query_when_capacity_is_available_or_no_own_flight() {
        let cap = Capacity::new(4, 64, 16);
        assert!(cap.ready(1, 8, Some(3), || panic!("unneeded completion")));
        assert!(!cap.ready(4, 8, None, || panic!("no own flight")));
        assert!(cap.ready(4, 8, Some(3), || 3));
        assert!(!cap.ready(4, 8, Some(3), || 2));
    }
}
