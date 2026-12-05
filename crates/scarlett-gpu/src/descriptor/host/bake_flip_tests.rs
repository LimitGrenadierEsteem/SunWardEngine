use super::*;

#[test]
fn pending_list_flips_promote_once_and_clean_up() {
    let heap = 0xdead_beefu64;
    let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(PendingListFlip {
            id: id1,
            origin: (1, 1),
            flip: Flip {
                after: 0,
                heap,
                index: 7,
                handle: 0,
                key: 11,
                late: Some(1),
            },
        });
        pending.push(PendingListFlip {
            id: id2,
            origin: (2, 1),
            flip: Flip {
                after: 0,
                heap,
                index: 8,
                handle: 0,
                key: 12,
                late: Some(1),
            },
        });
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }
    let taken = take_pending_list_flip(id1).expect("id1 should be present");
    assert_eq!(taken.index, 7);
    assert!(
        take_pending_list_flip(id1).is_none(),
        "second take must be a no-op"
    );
    remove_pending_list_flip(id2);
    assert!(
        take_pending_list_flip(id2).is_none(),
        "removed entry must be gone"
    );
}

#[test]
fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
    let heap = 0xcafe_babeu64;
    let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    {
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        for (id, idx) in [(id1, 10), (id2, 11)] {
            pending.push(PendingListFlip {
                id,
                origin: (3, 1),
                flip: Flip {
                    after: 0,
                    heap,
                    index: idx,
                    handle: 0,
                    key: 20,
                    late: Some(1),
                },
            });
        }
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }
    struct TestGuard(u64);
    impl TestGuard {
        fn id(&self) -> u64 {
            self.0
        }
    }
    impl Drop for TestGuard {
        fn drop(&mut self) {
            remove_pending_list_flip(self.0);
        }
    }
    let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
        let guard = TestGuard(id);
        Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
    };
    let cb1 = make_cb(id1);
    let cb2 = make_cb(id2);
    // Must still be present after make_cb returns (guard moved, not dropped).
    assert_eq!(cb1(), Some(10));
    assert_eq!(cb1(), None);
    drop(cb2);
    assert!(
        take_pending_list_flip(id2).is_none(),
        "dropping uncalled closure cleans up entry"
    );
}
