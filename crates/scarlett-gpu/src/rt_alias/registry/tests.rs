use super::*;
fn layout() -> Layout {
    Layout {
        device: 1,
        heap_type: 1,
        flags: 4,
        creation_node: 1,
        visible_nodes: 1,
        size: 65536,
        alignment: 65536,
    }
}
fn range() -> Range {
    Range { heap: 1, offset: 0 }
}
fn timeline(q: u64) -> Timeline {
    Timeline {
        device: 1,
        queue: q,
        fence_epoch: 1,
    }
}
fn sealed(r: &Registry) -> Owner {
    let o = r.register(range(), layout()).unwrap();
    r.seal(o).unwrap();
    r.retire_descriptors(o).unwrap();
    o
}
#[test]
fn rejects_overlap_alignment_overflow() {
    let r = Registry::default();
    r.register(range(), layout()).unwrap();
    assert_eq!(r.register(range(), layout()), Err(Error::Overlap));
    assert_eq!(
        r.register(Range { heap: 1, offset: 1 }, layout()),
        Err(Error::Invalid)
    );
    assert_eq!(
        r.register(
            Range {
                heap: 1,
                offset: u64::MAX - 65535
            },
            layout()
        ),
        Err(Error::Overflow)
    );
    r.register(
        Range {
            heap: 1,
            offset: 65536,
        },
        layout(),
    )
    .unwrap();
    let mut l = layout();
    l.size *= 2;
    assert_eq!(
        r.register(Range { heap: 1, offset: 0 }, l),
        Err(Error::Overlap)
    );
}
#[test]
fn queues_and_fence_epochs_are_independent() {
    let r = Registry::default();
    let o = r.register(range(), layout()).unwrap();
    let lease = r.begin_recording(o).unwrap();
    r.submit(o, lease, timeline(1), 9).unwrap();
    r.submit(o, lease, timeline(2), 3).unwrap();
    assert_eq!(r.seal(o), Err(Error::Busy));
    r.end_recording(o, lease).unwrap();
    r.seal(o).unwrap();
    r.retire_descriptors(o).unwrap();
    r.observe(timeline(1), 100).unwrap();
    r.observe(
        Timeline {
            fence_epoch: 2,
            ..timeline(2)
        },
        100,
    )
    .unwrap();
    assert_eq!(r.reserve(o, layout()), Err(Error::Incomplete));
    r.observe(timeline(2), 3).unwrap();
    assert!(r.reserve(o, layout()).is_ok());
}
#[test]
fn readback_and_descriptor_retirement_independent() {
    let r = Registry::default();
    let o = r.register(range(), layout()).unwrap();
    let read = r.begin_readback(o).unwrap();
    r.seal(o).unwrap();
    assert_eq!(r.reserve(o, layout()), Err(Error::Busy));
    r.retire_descriptors(o).unwrap();
    assert_eq!(r.reserve(o, layout()), Err(Error::Busy));
    r.end_readback(o, read).unwrap();
    assert_eq!(r.end_readback(o, read), Err(Error::Stale));
    assert!(r.reserve(o, layout()).is_ok());
}
#[test]
fn activation_requires_order_and_completion() {
    let r = Registry::default();
    let o = sealed(&r);
    let mut l = layout();
    l.flags = 8;
    assert_eq!(r.reserve(o, l), Err(Error::Incompatible));
    let n = r.reserve(o, layout()).unwrap();
    assert_ne!(o.generation, n.generation);
    assert_eq!(r.reserve(o, layout()), Err(Error::Stale));
    assert_eq!(r.begin_recording(n), Err(Error::WrongPhase));
    assert_eq!(
        r.activate_submitted(n, timeline(1), 8, false),
        Err(Error::Incomplete)
    );
    r.activate_submitted(n, timeline(1), 8, true).unwrap();
    r.observe(timeline(2), 100).unwrap();
    r.observe(timeline(1), 7).unwrap();
    assert_eq!(r.finish_activation(n), Err(Error::Incomplete));
    assert_eq!(r.begin_recording(n), Err(Error::WrongPhase));
    r.observe(timeline(1), 8).unwrap();
    r.finish_activation(n).unwrap();
    assert!(r.begin_recording(n).is_ok());
}
#[test]
fn device_removal_is_not_completion() {
    let r = Registry::default();
    let o = sealed(&r);
    assert_eq!(r.observe(timeline(1), u64::MAX), Err(Error::Removed));
    assert_eq!(r.observe(timeline(1), 99), Err(Error::Removed));
    assert_eq!(r.reserve(o, layout()), Err(Error::Removed));
}
#[test]
fn concurrent_ownership_transfer_only_one_wins() {
    let r = Registry::default();
    let o = sealed(&r);
    for _ in 0..1 {
        let wins = std::thread::scope(|s| {
            let a = s.spawn(|| r.reserve(o, layout()));
            let b = s.spawn(|| r.reserve(o, layout()));
            [a.join().unwrap(), b.join().unwrap()]
                .into_iter()
                .filter(|v| v.is_ok())
                .count()
        });
        assert_eq!(wins, 1);
    }
}
#[test]
fn abandoned_reservation_is_quarantined() {
    let r = Registry::default();
    let o = sealed(&r);
    let n = r.reserve(o, layout()).unwrap();
    r.quarantine(n).unwrap();
    assert_eq!(
        r.activate_submitted(n, timeline(1), 8, true),
        Err(Error::WrongPhase)
    );
    assert_eq!(r.reserve(n, layout()), Err(Error::WrongPhase));
}
#[test]
fn repeated_submissions_keep_maximum_fence_and_recording_lease() {
    let r = Registry::default();
    let o = r.register(range(), layout()).unwrap();
    let id = r.begin_recording(o).unwrap();
    r.submit(o, id, timeline(1), 3).unwrap();
    r.submit(o, id, timeline(1), 9).unwrap();
    r.observe(timeline(1), 3).unwrap();
    assert_eq!(r.seal(o), Err(Error::Busy));
    r.end_recording(o, id).unwrap();
    r.seal(o).unwrap();
    r.retire_descriptors(o).unwrap();
    assert_eq!(r.reserve(o, layout()), Err(Error::Incomplete));
    r.observe(timeline(1), 9).unwrap();
    assert!(r.reserve(o, layout()).is_ok());
}
