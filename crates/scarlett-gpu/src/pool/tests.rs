use super::*;

#[test]
fn unripe_selection_matches_sorted_reference() {
    let make_pool = || {
        let mut p = Pool::new(8);
        for i in 0..128usize {
            let b = p.add(i, 10 + (i * 37 % 31) as u64);
            let free = &mut p.blocks[b].as_mut().unwrap().free;
            if i % 7 == 0 {
                *free = Ranges::from_ranges(BTreeMap::new());
            } else if i % 3 == 0 {
                *free = Ranges::from_ranges(BTreeMap::from([(31, 700), (8192, 2048)]));
            }
        }
        p
    };
    let mut a = make_pool();
    let mut b = make_pool();
    let ripe = Ripe {
        started: 100,
        finished: 9,
        ahead: 2,
    };
    for i in 0..1024 {
        let len = [512, 1024, 4096, BLOCK / 2][i % 4];
        let align = [1, 64, 512, 65536][i % 4];
        let mut order: Vec<_> = a
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| Some((b.as_ref()?.made, i)))
            .collect();
        order.sort_unstable();
        let expected = order
            .into_iter()
            .find_map(|(_, i)| Some((i, a.blocks[i].as_mut()?.free.take(len, align)?)));
        assert_eq!(b.take_oldest_unripe(len, align, ripe), expected);
    }
    for (x, y) in a.blocks.iter().zip(&b.blocks) {
        assert_eq!(
            x.as_ref().unwrap().free.entries(),
            y.as_ref().unwrap().free.entries()
        );
    }
}

#[test]
fn ranges_are_cut_aligned_and_join_again() {
    let mut r = Ranges::new(1024);
    assert_eq!(r.take(100, 64), Some(0));
    assert_eq!(r.take(100, 64), Some(128));
    assert_eq!(r.take(28, 4), Some(100));
    assert_eq!(r.take(2000, 4), None);
    r.give(128, 100);
    r.give(0, 100);
    assert!(!r.whole(1024));
    r.give(100, 28);
    assert!(r.whole(1024));
}

#[test]
fn empty_blocks_stay_while_the_card_has_room() {
    assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
    assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
    assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
    assert_eq!(spares(None, true), SPARE);
}

#[test]
fn rejects_overlapping_and_out_of_bounds_returns_without_mutation() {
    for indexed in [false, true] {
        let mut pool = Pool::new(8);
        let (piece, _, _) = pool.take(BLOCK / 4, 512, 0, || Some(1)).unwrap();
        let block = pool.blocks[piece.block].as_mut().unwrap();
        if indexed {
            block.free.enable_index();
        }
        let free = block.free.bytes();
        let mut invalid = piece;
        invalid.start = piece.start + piece.len / 2;
        assert!(!pool.release_piece(invalid));
        invalid = piece;
        invalid.start = BLOCK - 512;
        assert!(!pool.release_piece(invalid));
        invalid.start = u64::MAX - 255;
        assert!(!pool.release_piece(invalid));
        invalid = piece;
        invalid.len = 0;
        assert!(!pool.release_piece(invalid));
        assert_eq!(
            pool.blocks[piece.block].as_ref().unwrap().free.bytes(),
            free
        );
        assert!(pool.release_piece(piece));
        assert!(!pool.release_piece(piece));
        assert_eq!(
            pool.blocks[piece.block].as_ref().unwrap().free.bytes(),
            BLOCK
        );
    }
}

#[test]
fn allocation_identity_rejects_aba_and_duplicate_returns() {
    for indexed in [false, true] {
        let mut p = Pool::new(8);
        let block = p.add_sized(1u64, 0, 8192);
        if indexed {
            p.enable_global_index();
        }
        let take = |p: &mut Pool<u64>| {
            let (i, at) = if indexed {
                p.take_global_best_fit(512, 512)
            } else {
                p.take_best_fit(512, 512)
            }
            .unwrap();
            p.finish_piece(i, at, 512).unwrap().0
        };
        let old = take(&mut p);
        assert!(p.give_fenced(old, 42));
        assert!(!p.give_fenced(old, 0));
        assert!(!p.give(old, 0));
        assert!(!p.release_owned_piece(old, ReturnState::Timed));
        assert!(!p.reclaim_fenced(41));
        assert_eq!(p.ownership_queued, 1);
        assert_eq!(p.blocks[block].as_ref().unwrap().free.bytes(), 7680);
        assert!(p.reclaim_fenced(42));
        assert!(p.ownership.as_ref().unwrap().is_empty());
        let next = take(&mut p);
        assert_eq!(
            (next.block, next.generation, next.start, next.len),
            (old.block, old.generation, old.start, old.len)
        );
        assert_ne!(next.allocation, old.allocation);
        assert!(!p.give_fenced(old, 0));
        assert!(!p.give(old, 0));
        assert!(!p.release_piece(old));
        assert_eq!(p.blocks[block].as_ref().unwrap().free.bytes(), 7680);
        let mut forged = next;
        forged.len = 256;
        assert!(!p.give_fenced(forged, 0));
        assert!(p.give(next, 100));
        assert!(!p.give_fenced(next, 0));
        assert!(!p.reclaim_ranges(100 + REST - 1));
        assert!(p.reclaim_ranges(100 + REST));
        assert_eq!(p.ownership_queued, 0);
        assert!(p.ownership.as_ref().unwrap().is_empty());
        assert_eq!(p.blocks[block].as_ref().unwrap().free.bytes(), 8192);
        assert_eq!(p.ownership_rejected, 8);
        assert_eq!(p.trim_above_capacity(0), 8192);
    }
}

#[test]
fn fenced_return_waits_and_rejects_stale_generation() {
    let mut pool = Pool::new(1);
    let (piece, _, _) = pool.take(BLOCK / 2, 512, 1, || Some(1)).unwrap();
    pool.give_fenced(piece, 42);
    assert!(!pool.reclaim_fenced(41));
    assert_eq!(pool.fenced.len(), 1);
    assert!(pool.reclaim_fenced(42));
    assert!(pool.blocks[0].as_ref().unwrap().free.whole(BLOCK));
    assert_eq!(pool.trim_above_capacity(0), BLOCK);
    let (next, _, _) = pool.take(BLOCK / 2, 512, 2, || Some(2)).unwrap();
    assert_eq!(piece.block, next.block);
    assert_ne!(piece.generation, next.generation);
    assert!(!pool.release_piece(piece));
    assert!(!pool.blocks[0].as_ref().unwrap().free.whole(BLOCK));
}

#[test]
fn fence_reuse_vs_time_quarantine_same_workload() {
    let run = |fenced: bool| {
        let mut pool = Pool::new(8);
        let mut peak = 0;
        for i in 1..=32u64 {
            let (piece, _, _) = pool.take(BLOCK / 4, 512, i, || Some(i)).unwrap();
            peak = peak.max(pool.blocks());
            if fenced {
                pool.give_fenced(piece, i);
                assert!(!pool.blocks[piece.block].as_ref().unwrap().free.whole(BLOCK));
                pool.reclaim_fenced(i);
            } else {
                pool.give(piece, i);
            }
        }
        peak
    };
    assert_eq!(run(false), 8);
    assert_eq!(run(true), 1);
}

#[test]
fn fenced_returns_out_of_order_do_not_block_completed_ranges() {
    let mut pool = Pool::new(2);
    let (a, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(1)).unwrap();
    let (b, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(2)).unwrap();
    pool.give_fenced(a, 100);
    pool.give_fenced(b, 20);
    pool.reclaim_fenced(20);
    assert_eq!(pool.fenced.len(), 1);
    let free = &pool.blocks[b.block].as_ref().unwrap().free;
    assert_eq!(free.entries().values().sum::<u64>(), b.len);
    assert!(pool.reclaim_fenced(100));
}

#[test]
fn emergency_trim_preserves_held_and_unfinished_ranges() {
    let mut pool = Pool::new(8);
    let (held, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(1)).unwrap();
    let (timed, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(2)).unwrap();
    pool.give(timed, 0);
    pool.add(3, 0);
    let (fenced, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(4)).unwrap();
    pool.give_fenced(fenced, u64::MAX);
    pool.add(5, 0);
    assert_eq!(pool.trim_empty(REST - 1), BLOCK);
    assert_eq!(pool.blocks(), 2);
    assert_eq!(pool.resting.len(), 1);
    assert_eq!(pool.fenced.len(), 1);
    assert_eq!(
        pool.blocks[held.block].as_ref().unwrap().generation,
        held.generation
    );
    assert_eq!(pool.trim_empty(REST), 0);
    assert_eq!(pool.blocks(), 2);
}

#[test]
fn staging_retention_override_survives_allocation_path() {
    let mut pool = Pool::new(STAGING_KEPT);
    for i in 0..4 {
        pool.add(i, 0);
    }
    pool.idle_override = Some(1);
    pool.rested(1);
    assert_eq!(pool.blocks(), 1);
    let (piece, _, _) = pool.take(BLOCK / 2, 512, 2, || Some(5)).unwrap();
    pool.give(piece, 2);
    pool.idle_override = Some(0);
    pool.rested(3);
    assert_eq!(pool.blocks(), 1);
    pool.rested(2 + REST);
    assert_eq!(pool.blocks(), 0);
}

#[test]
fn a_failed_block_is_not_retried_for_each_small_upload() {
    let mut pool: Pool<u32> = Pool::new(2);
    let calls = std::cell::Cell::new(0);
    let refuse = || {
        calls.set(calls.get() + 1);
        None
    };
    for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
        assert!(pool.take(size, 512, 12, refuse).is_none());
    }
    assert_eq!(calls.get(), 1);
    assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
}

#[test]
fn staging_reuse_failed_fragmented_request_keeps_quota_for_smaller_uploads() {
    use windows::Win32::Foundation::E_FAIL;
    const MIB: u64 = 1 << 20;

    for native_error in [false, true] {
        let mut pool: Pool<u32> = Pool::new(2);
        pool.take(BLOCK / 2, 512, 0, || Some(7)).unwrap();
        let (first, _, _) = pool
            .take(2 * MIB, 512, 0, || panic!("use existing block"))
            .unwrap();
        pool.take(BLOCK / 2 - 4 * MIB, 512, 0, || panic!("use existing block"))
            .unwrap();
        let (second, _, _) = pool
            .take(2 * MIB, 512, 0, || panic!("use existing block"))
            .unwrap();
        pool.give_fenced(first, 0);
        pool.give_fenced(second, 0);
        pool.reclaim_fenced(0);
        let free = &pool.blocks[0].as_ref().unwrap().free.entries();
        assert_eq!(free.len(), 2);
        assert_eq!(free.values().sum::<u64>(), 4 * MIB);

        let _reuse = crate::residency::staging_reuse_scope(4 * MIB);
        let failed = pool.take_staging(3 * MIB, 512, 1, || {
            assert!(!crate::residency::allow_speculative_allocation(BLOCK));
            if native_error {
                Err(windows::core::Error::from_hresult(E_FAIL))
            } else {
                Ok(None)
            }
        });
        if native_error {
            assert_eq!(failed.unwrap_err().code(), E_FAIL);
        } else {
            assert!(failed.unwrap().is_none());
        }
        for _ in 0..2 {
            let (piece, memory, _) = pool
                .take_staging(2 * MIB, 512, 2, || panic!("reuse must not grow the pool"))
                .unwrap()
                .expect("failed attempts must not consume reuse quota");
            assert_eq!(piece.block, first.block);
            assert_eq!(memory, 7);
        }
        assert!(
            pool.take_staging(512, 512, 3, || {
                panic!("successful uploads must consume the entire reuse slice")
            })
            .unwrap()
            .is_none()
        );
        assert_eq!(pool.blocks(), 1);
    }
}

#[test]
fn native_staging_failure_is_retained_until_growth_recovers() {
    use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};

    for code in [E_FAIL, E_OUTOFMEMORY] {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        for tick in [12, 13, 511] {
            let result = pool.take_fallible(512, 512, tick, || {
                calls.set(calls.get() + 1);
                Err(windows::core::Error::from_hresult(code))
            });
            assert_eq!(result.unwrap_err().code(), code);
        }
        assert_eq!(calls.get(), 1, "no allocation retry during backoff");
        assert_eq!(pool.blocks(), 0);

        let (_, memory, _) = pool
            .take_fallible(512, 512, 512, || {
                calls.set(calls.get() + 1);
                Ok(Some(7))
            })
            .unwrap()
            .unwrap();
        assert_eq!(memory, 7);
        assert_eq!(calls.get(), 2);
        assert_eq!(pool.growth_error, None);
    }
}

#[test]
fn native_staging_failure_does_not_block_existing_ranges() {
    use windows::Win32::Foundation::E_FAIL;

    let mut pool: Pool<u32> = Pool::new(2);
    let (first, _, _) = pool.take(BLOCK / 2, 512, 0, || Some(7)).unwrap();
    pool.take(BLOCK / 4, 512, 0, || panic!("use the existing block"))
        .unwrap();

    assert_eq!(
        pool.take_fallible(BLOCK / 2, 512, 12, || {
            Err(windows::core::Error::from_hresult(E_FAIL))
        })
        .unwrap_err()
        .code(),
        E_FAIL
    );

    let (piece, memory, _) = pool
        .take_fallible(BLOCK / 4, 512, 13, || {
            panic!("reuse must not allocate during backoff")
        })
        .unwrap()
        .unwrap();
    assert_eq!(piece.block, first.block);
    assert_eq!(memory, 7);
    assert_eq!(
        pool.take_fallible(512, 512, 14, || { panic!("growth must still be paused") })
            .unwrap_err()
            .code(),
        E_FAIL
    );
}

#[test]
fn native_staging_failure_preserves_legitimate_standalone_fallback() {
    use windows::Win32::Foundation::E_FAIL;

    let mut pool: Pool<u32> = Pool::new(2);
    assert_eq!(
        pool.take_fallible(512, 512, 12, || {
            Err(windows::core::Error::from_hresult(E_FAIL))
        })
        .unwrap_err()
        .code(),
        E_FAIL
    );

    for len in [0, BLOCK] {
        assert!(
            pool.take_fallible(len, 512, 13, || {
                panic!("ineligible requests must not allocate")
            })
            .unwrap()
            .is_none()
        );
    }
    assert_eq!(
        pool.take_fallible(512, 512, 14, || {
            panic!("ineligible requests must not clear the previous failure")
        })
        .unwrap_err()
        .code(),
        E_FAIL
    );

    // A new attempt denied by the budget is not a failed native allocation.
    assert!(
        pool.take_fallible(512, 512, 512, || Ok(None))
            .unwrap()
            .is_none()
    );
    assert_eq!(pool.growth_error, None);
    assert!(
        pool.take_fallible(512, 512, 513, || {
            panic!("the soft refusal still pauses block growth")
        })
        .unwrap()
        .is_none()
    );
}

#[test]
fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
    let mut pool = Pool::new(STAGING_KEPT);
    let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
    let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
    pool.give(resting, 0);
    for i in 0..12 {
        pool.add(i, 0);
    }
    pool.reclaim(0, SPARE_KEPT, true);
    assert_eq!(pool.blocks(), STAGING_KEPT + 1);
    pool.reclaim(REST - 1, SPARE, true);
    assert_eq!(pool.blocks(), SPARE + 1);
    assert_eq!(pool.resting.len(), 1);
    pool.reclaim(REST, 0, true);
    assert_eq!(pool.blocks(), 1);
    assert!(pool.resting.is_empty());
    pool.give(held, REST);
    pool.reclaim(2 * REST, 0, true);
    assert_eq!(pool.blocks(), 0);
}

#[test]
fn pieces_never_overlap_and_rest_before_they_are_used_again() {
    let mut pool: Pool<u32> = Pool::new(SPARE);
    let made = std::cell::Cell::new(0);
    let make = || {
        made.set(made.get() + 1);
        Some(made.get())
    };
    let mut taken: Vec<Piece> = Vec::new();
    for i in 0..500u64 {
        let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
        assert!(!again);
        assert!(taken.iter().all(|q| q.block != p.block
            || p.start + p.len <= q.start
            || q.start + q.len <= p.start));
        taken.push(p);
    }
    let blocks = pool.blocks();
    assert!(blocks >= 2);
    // Given back at 10: not used again before 10 + REST.
    let first = taken[0];
    pool.give(first, 10);
    let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
    assert_ne!((p.block, p.start), (first.block, first.start));
    let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
    assert_eq!((q.block, q.start, again), (first.block, first.start, true));
    // Everything back: the empty blocks past the spare ones go.
    for p in taken.drain(1..).chain([p, q]) {
        pool.give(p, 20);
    }
    pool.rested(20 + REST);
    assert_eq!(pool.blocks(), blocks.min(SPARE));
    // Too big for a block, and a block that cannot be made.
    assert!(pool.take(BLOCK, 65536, 30, make).is_none());
    let mut none: Pool<u32> = Pool::new(SPARE);
    assert!(none.take(65536, 65536, 0, || None).is_none());
}

#[test]
fn pieces_come_from_blocks_older_than_the_lists_that_run() {
    let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
    let made = std::cell::Cell::new(0);
    let make = || {
        made.set(made.get() + 1);
        Some(made.get())
    };
    let at = |started, finished| Ripe {
        started,
        finished,
        ahead: 2,
    };
    let take =
        |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
    // Nothing runs: at once, and two are made ahead, one a time.
    assert_eq!(take(&mut pool, at(0, 0)), 1);
    assert_eq!(made.get(), 2);
    assert_eq!(take(&mut pool, at(0, 0)), 1);
    assert_eq!(made.get(), 3);
    // 4 is made while submission 5 runs.
    assert_eq!(take(&mut pool, at(5, 4)), 2);
    assert_eq!(made.get(), 4);
    assert_eq!(take(&mut pool, at(5, 4)), 2);
    assert_eq!(take(&mut pool, at(6, 4)), 3);
    assert_eq!(take(&mut pool, at(6, 4)), 3);
    // None is ripe: the oldest; it is ripe once 5 has finished.
    assert_eq!(take(&mut pool, at(7, 4)), 4);
    assert_eq!(take(&mut pool, at(7, 5)), 4);
    // A whole block's worth too.
    assert_eq!(
        pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1,
        5
    );
    // Off: the first with room, whatever its age, none ahead.
    let n = made.get();
    assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
    assert_eq!(made.get(), n);
    assert!(pool.take(BLOCK, 65536, 0, make).is_none());
}

/// A pooled texture's piece comes back when its last reference goes, not
/// before; its staging piece begins as zeros.
#[test]
fn a_texture_gives_its_piece_back_when_it_goes() {
    let Some(host) = crate::host::host() else {
        return;
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    // SAFETY: a valid description.
    let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else {
        return;
    };
    assert_eq!(
        crate::host::references(&t),
        1,
        "what the texture holds is no reference to it"
    );
    let resting = || lock(&TEXTURES).resting.len();
    let before = resting();
    let other = t.clone();
    drop(t);
    assert_eq!(resting(), before);
    drop(other);
    assert_eq!(resting(), before + 1);
    // SAFETY: the piece's mapping, 4096 bytes of it ours.
    unsafe {
        let (piece, _, at, data) = staging(host, 4096).unwrap().unwrap();
        assert!(at.is_multiple_of(512));
        std::ptr::write_bytes(data, 0xAB, 4096);
        drop(piece);
        lock(&STAGING).rested(u64::MAX);
        let (_piece, _, _, data) = staging(host, 4096).unwrap().unwrap();
        assert!((0..4096).all(|i| *data.add(i) == 0));
        // SAFETY: plain query.
        assert!(host.device.GetDeviceRemovedReason().is_ok());
    }
}

#[test]
fn prewarm_empty_threshold_matches_full_census() {
    let mut p = Pool::new_texture_pool(64);
    for i in 0..256 {
        let b = p.add(i, 0);
        if i % 3 == 0 {
            p.blocks[b].as_mut().unwrap().free.take(512, 512).unwrap();
        }
    }
    let count = p
        .blocks
        .iter()
        .flatten()
        .filter(|b| b.free.whole(b.capacity))
        .count();
    for needed in 0..=257 {
        assert_eq!(p.has_empty_blocks(needed), count >= needed);
    }
}

#[test]
fn native_texture_ranges_need_final_owner_cooldown_and_completed_frontier() {
    let mut pool = Pool::new_texture_pool(2);
    let (a, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(7u64)).unwrap();
    let (b, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(8u64)).unwrap();
    assert_ne!(a.allocation, b.allocation);
    assert!(pool.give_after(a, 0, Some(42)));
    assert!(!pool.give_after(a, 0, Some(1)));
    assert!(pool.give_after(b, 0, Some(42)));
    assert!(!pool.reclaim_ranges_at(REST - 1, 42));
    assert!(!pool.reclaim_ranges_at(REST, 41));
    assert!(!pool.reclaim_ranges_at(REST, u64::MAX));
    pool.trim_spares(0, true);
    assert_eq!(pool.capacity(), BLOCK);
    assert_eq!(pool.resting.len(), 2);
    assert!(pool.reclaim_ranges_at(REST, 42));
    assert!(pool.resting.is_empty());
    let (next, _, again) = pool.take(BLOCK / 2, 1, REST, || Some(9u64)).unwrap();
    assert_ne!(a.allocation, next.allocation);
    assert!(again);
    assert!(!pool.give_after(a, REST, Some(42)));
    assert!(pool.give_after(next, REST, Some(43)));
    assert!(!pool.reclaim_ranges_at(REST * 2, 42));
    assert!(pool.reclaim_ranges_at(REST * 2, 43));
    pool.trim_spares(0, true);
    assert_eq!(pool.capacity(), 0);
}
