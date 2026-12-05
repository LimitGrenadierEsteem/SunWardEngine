use super::*;

#[cfg(test)]
#[test]
fn bake_upload_batch_preserves_required_order_and_fence_publication() {
    use std::cell::{Cell, RefCell};
    const MIB: u64 = 1 << 20;
    // The observed 403 MiB bake, plus one indivisible oversized texture.
    let mut inputs = vec![7 * MIB; 57];
    inputs.push(4 * MIB);
    inputs.insert(29, 96 * MIB);
    let mut pending = Vec::new();
    let published = RefCell::new(Vec::new());
    let completed = Cell::new(0usize);
    let mut batches = Vec::new();
    let mut batch = BakeUploadBatch::default();
    let mut finish = |pending: &mut Vec<usize>, batch: &mut BakeUploadBatch| {
        let number = completed.get() + 1;
        complete_bake_batch(
            pending,
            || completed.set(number),
            |index| {
                assert_eq!(
                    completed.get(),
                    number,
                    "publication must follow fence completion"
                );
                published.borrow_mut().push(index);
            },
        );
        batches.push(std::mem::take(batch));
    };
    for (index, &bytes) in inputs.iter().enumerate() {
        pending.push(index);
        if batch.record(bytes) {
            finish(&mut pending, &mut batch);
        }
    }
    if !pending.is_empty() {
        finish(&mut pending, &mut batch);
    }
    drop(finish);
    assert_eq!(*published.borrow(), (0..inputs.len()).collect::<Vec<_>>());
    assert_eq!(
        batches.iter().map(|b| b.logical_bytes).sum::<u64>(),
        499 * MIB
    );
    assert!(batches.len() > 1);
    assert!(
        batches
            .iter()
            .all(|b| b.logical_bytes < BAKE_UPLOAD_BATCH_BYTES + 96 * MIB)
    );
    assert!(batches.iter().any(|b| b.logical_bytes >= 96 * MIB));

    // Tiny or row-padded inputs must also have a bounded command count.
    let mut tiny = BakeUploadBatch::default();
    for _ in 0..BAKE_UPLOAD_BATCH_TEXTURES - 1 {
        assert!(!tiny.record(1));
    }
    assert!(tiny.record(1));
}

#[cfg(all(test, panic = "unwind"))]
#[test]
fn bake_upload_batch_failed_completion_keeps_descriptors_unpublished() {
    let mut pending = vec![3, 7, 11];
    let published = std::cell::Cell::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        complete_bake_batch(
            &mut pending,
            || panic!("upload fence did not complete"),
            |_| published.set(published.get() + 1),
        );
    }));
    assert!(result.is_err());
    assert_eq!(published.get(), 0);
    assert_eq!(pending, [3, 7, 11]);
}

#[cfg(test)]
#[test]
fn bake_upload_batch_waits_do_not_reduce_required_preparation_allowance() {
    use std::time::Duration;
    let allowance = Duration::from_millis(30);
    let preparation = Duration::from_millis(29);
    let waits = Duration::from_millis(400);
    assert!(bake_preparation_elapsed(preparation + waits, waits) < allowance);
    assert!(bake_preparation_elapsed(Duration::from_millis(31) + waits, waits) > allowance);
    assert_eq!(
        bake_preparation_elapsed(preparation, Duration::ZERO),
        preparation
    );
    assert_eq!(
        bake_preparation_elapsed(Duration::ZERO, waits),
        Duration::ZERO
    );
}

#[cfg(test)]
#[test]
fn bake_pending_promotions_survive_batch_boundaries_and_no_copy_tail() {
    use std::cell::{Cell, RefCell};
    let mut pending = Vec::new();
    let mut batch = BakeUploadBatch::default();
    let finished = Cell::new(false);
    let published = RefCell::new(Vec::new());
    // A previously completed upload still needs publication; the next copy
    // reaches the threshold. Its own key must already be queued at the fence.
    assert!(!queue_bake_promotion(&mut pending, &mut batch, 10, None));
    assert!(queue_bake_promotion(
        &mut pending,
        &mut batch,
        11,
        Some(32 << 20)
    ));
    assert_eq!(pending, [10, 11]);
    complete_bake_batch(
        &mut pending,
        || finished.set(true),
        |key| {
            assert!(finished.get());
            published.borrow_mut().push(key);
        },
    );
    batch = BakeUploadBatch::default();
    finished.set(false);
    // The next promotion records no copy. It must not disappear merely
    // because no byte/count threshold triggers another intermediate flush.
    assert!(!queue_bake_promotion(&mut pending, &mut batch, 12, None));
    assert_eq!((batch.logical_bytes, batch.textures), (0, 0));
    complete_bake_batch(
        &mut pending,
        || finished.set(true),
        |key| {
            assert!(finished.get());
            published.borrow_mut().push(key);
        },
    );
    assert!(pending.is_empty());
    assert_eq!(*published.borrow(), [10, 11, 12]);
}

#[cfg(test)]
#[test]
fn bake_recording_context_restored_after_intermediate_flush() {
    let outer = PauseBakeRecording::new();
    PASS_BUDGET.set(Some((1500, 2 << 30, true)));
    crate::texture::BAKING.set(true);
    {
        let _paused = PauseBakeRecording::new();
        assert_eq!(PASS_BUDGET.get(), None);
        assert!(!crate::texture::BAKING.get());
    }
    assert_eq!(PASS_BUDGET.get(), Some((1500, 2 << 30, true)));
    assert!(crate::texture::BAKING.get());
    drop(outer);
}

#[cfg(test)]
#[test]
fn bake_pending_recordings_without_staging_still_hit_count_limit() {
    let mut pending = Vec::new();
    let mut batch = BakeUploadBatch::default();
    // Alias work can record commands but create no staging entry. Zero known
    // logical bytes must still count this complete recording toward the cap.
    for index in 0..BAKE_UPLOAD_BATCH_TEXTURES {
        assert_eq!(
            queue_bake_promotion(&mut pending, &mut batch, index, Some(0)),
            index + 1 == BAKE_UPLOAD_BATCH_TEXTURES
        );
    }
    assert_eq!(batch.logical_bytes, 0);
    assert_eq!(batch.textures, BAKE_UPLOAD_BATCH_TEXTURES);
    let mut published = Vec::new();
    complete_bake_batch(&mut pending, || {}, |key| published.push(key));
    assert_eq!(
        published,
        (0..BAKE_UPLOAD_BATCH_TEXTURES).collect::<Vec<_>>()
    );
}

#[cfg(test)]
#[test]
fn staging_reuse_pass_does_not_charge_earlier_growth() {
    const MIB: u64 = 1 << 20;
    let earlier = 64 * MIB;
    let credit = 4 * MIB;
    assert!(staging_pass_spent(earlier, earlier, true) < credit);
    assert!(staging_pass_spent(earlier + 3 * MIB, earlier, true) < credit);
    assert_eq!(staging_pass_spent(earlier + credit, earlier, true), credit);
    assert_eq!(staging_pass_spent(earlier, earlier, false), earlier);
    // A frame reset cannot underflow; the local allocation quota still applies.
    assert_eq!(staging_pass_spent(0, earlier, true), 0);
}
