use super::*;

fn fill(src: usize, asked: bool) -> Does {
    Does::Fill {
        src,
        len: 4,
        asked,
        to: true,
    }
}
fn placed() -> Does {
    Does::Placed {
        src: 500,
        dst: 100,
        len: 4,
    }
}
fn sample() -> ConflictSample {
    conflict_sample(&[placed(), fill(100, true)], &[(10, 4), (10, 8)], (0, 1)).unwrap()
}

#[test]
fn conflict_profile_observes_only_the_actual_front_retry() {
    for (front, by_order, expected) in [
        (false, false, None),
        (true, true, None),
        (true, false, Some((0, 1))),
    ] {
        let mut observed = None;
        assert_eq!(
            submission_plan_observed(&[placed(), fill(100, true)], 2, by_order, front, |pair| {
                observed = Some(pair)
            }),
            Err(BEHIND_PLACED)
        );
        assert_eq!(observed, expected);
    }
    let mut calls = 0;
    assert_eq!(
        submission_plan_observed(&[fill(100, true), placed()], 2, false, true, |_| calls += 1),
        Ok((vec![(0, 0)], true))
    );
    assert_eq!(
        submission_plan_observed(
            &[Does::Read {
                from: 100,
                to: 104,
                asked: true
            }],
            2,
            false,
            true,
            |_| calls += 1
        ),
        Err("a texture reads it")
    );
    let copy = Does::Copy {
        src: 900,
        dst: 100,
        len: 4,
        asked: false,
    };
    assert_eq!(
        submission_plan_observed(&[fill(100, true), copy, placed()], 2, false, true, |_| {
            calls += 1
        }),
        Err("a title copy would move ahead of a placed copy's preparation")
    );
    assert_eq!(
        calls, 0,
        "other refusals and successful retries are not conflict samples"
    );
}

#[test]
fn conflict_profile_maps_original_same_and_cross_list_steps() {
    let does = [placed(), fill(100, true)];
    let same = conflict_sample(&does, &[(10, 4), (10, 8)], (0, 1)).unwrap();
    assert_eq!(
        (
            same.placed.does_index,
            same.placed.host_list,
            same.placed.deferred_index
        ),
        (0, 10, 4)
    );
    assert_eq!(
        (
            same.selected.does_index,
            same.selected.host_list,
            same.selected.deferred_index
        ),
        (1, 10, 8)
    );
    assert_eq!(same.placed.host_list, same.selected.host_list);
    assert_eq!(
        (
            same.kind,
            same.asked,
            same.selected_read,
            same.selected_write
        ),
        (ConflictKind::Fill, true, (100, 104), None)
    );
    let cross = conflict_sample(&does, &[(10, 4), (20, 2)], (0, 1)).unwrap();
    assert_ne!(cross.placed.host_list, cross.selected.host_list);
    assert_eq!(
        cross.selected.deferred_index, 2,
        "flattened indices are not deferred-step indices"
    );
    assert_eq!(
        (cross.placed_read, cross.placed_write),
        ((500, 504), (100, 104))
    );
    let replayed = conflict_sample(&does, &[(10, 8), (10, 4)], (0, 1)).unwrap();
    assert_eq!(replayed.placed.host_list, replayed.selected.host_list);
    assert!(
        replayed.selected.deferred_index < replayed.placed.deferred_index,
        "equal object identities do not establish the same execution occurrence"
    );
}

#[test]
fn conflict_profile_identifies_a_copy_selected_by_dependency_closure() {
    let does = [
        placed(),
        Does::Copy {
            src: 900,
            dst: 100,
            len: 4,
            asked: false,
        },
        fill(100, true),
    ];
    let steps = [(10, 2), (20, 5), (20, 9)];
    let mut observed = None;
    assert_eq!(
        submission_plan_observed(&does, 2, false, true, |pair| observed =
            conflict_sample(&does, &steps, pair)),
        Err(BEHIND_PLACED)
    );
    let observed = observed.unwrap();
    assert_eq!(
        (observed.placed.does_index, observed.selected.does_index),
        (0, 1)
    );
    assert_eq!((observed.kind, observed.asked), (ConflictKind::Copy, false));
    assert_eq!(
        (observed.selected_read, observed.selected_write),
        ((900, 904), Some((100, 104)))
    );
}

#[test]
fn conflict_profile_rejects_missing_mismatched_or_overflowed_metadata() {
    let does = [placed(), fill(100, true)];
    assert!(conflict_sample(&does, &[(10, 4)], (0, 1)).is_none());
    assert!(conflict_sample(&does, &[(10, 4), (20, 8)], (1, 0)).is_none());
    assert!(conflict_sample(&[placed(), fill(104, true)], &[(10, 4), (20, 8)], (0, 1)).is_none());
    let overflow = Does::Fill {
        src: usize::MAX - 1,
        len: 4,
        asked: true,
        to: true,
    };
    assert!(conflict_sample(&[placed(), overflow], &[(10, 4), (20, 8)], (0, 1)).is_none());
    let mut called = false;
    assert_eq!(
        submission_plan_observed(&does, 2, false, true, |pair| {
            called = true;
            assert!(conflict_sample(&does, &[], pair).is_none());
        }),
        Err(BEHIND_PLACED),
        "diagnostic mapping failure does not replace the planner's error"
    );
    assert!(called);
}

#[test]
fn conflict_profile_caps_metadata_work_and_resets_only_when_drained() {
    let mut window = ConflictWindow::new();
    let mut calls = 0;
    assert_eq!(
        window.capture(|| {
            calls += 1;
            None
        }),
        ConflictCapture::MetadataUnavailable
    );
    for _ in 1..CONFLICT_SAMPLE_LIMIT {
        assert_eq!(
            window.capture(|| {
                calls += 1;
                Some(sample())
            }),
            ConflictCapture::Sampled
        );
    }
    assert_eq!(
        window.capture(|| panic!("capture limit must not call the metadata provider")),
        ConflictCapture::Limit
    );
    assert_eq!(calls, CONFLICT_SAMPLE_LIMIT);
    let drained = window.take();
    assert_eq!(drained.iter().flatten().count(), CONFLICT_SAMPLE_LIMIT - 1);
    assert_eq!(window.capture(|| Some(sample())), ConflictCapture::Sampled);
    assert_eq!(window.take().iter().flatten().count(), 1);
}

#[test]
fn conflict_profile_never_waits_for_its_sample_lock() {
    let window = std::sync::Mutex::new(ConflictWindow::new());
    let held = window.lock().unwrap();
    assert_eq!(
        capture_conflict(&window, || panic!("a busy lock must not inspect metadata")),
        ConflictCapture::LockUnavailable
    );
    drop(held);
    assert_eq!(
        capture_conflict(&window, || Some(sample())),
        ConflictCapture::Sampled
    );
    assert_eq!(window.lock().unwrap().take().iter().flatten().count(), 1);
}
