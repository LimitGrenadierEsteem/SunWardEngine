use super::*;
#[test]
fn stripes_preserve_order_and_snapshot_isolation() {
    let mut p = ShardedPages::new();
    let pages = [0, 255, 256, 16384, 16385, 2_000_000];
    for (i, &page) in pages.iter().enumerate() {
        p.note(page, 1, (i + 1) as u64, true);
    }
    let old = p.clone();
    p.note(256, 2, 10, true);
    assert_eq!(
        History::Sharded(&old).entries(0, usize::MAX),
        pages
            .iter()
            .enumerate()
            .map(|(i, &p)| (p, (i + 1) as u64))
            .collect::<Vec<_>>()
    );
    assert_eq!(old.parts_since(256, 0), 1);
    assert_eq!(p.parts_since(256, 3), 2);
    assert_eq!(
        History::Sharded(&p).entries(255, 257),
        [(255, 2), (256, 10)]
    );
}
#[test]
fn publication_rejects_in_progress_and_previous_revision() {
    let p = Publication::new();
    assert!(p.valid(0));
    p.begin();
    assert!(!p.valid(0));
    assert!(!p.valid(1));
    p.finish(None);
    assert!(p.valid(2));
    assert!(!p.valid(0));
}
#[test]
fn sharded_history_matches_ordered_reference() {
    let mut pages = ShardedPages::new();
    let mut expected = BTreeMap::new();
    let mut seed = 17u64;
    for generation in 1..=4096 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let page = ((seed >> 32) % 40000) as usize;
        assert_eq!(
            pages.note(page, WHOLE, generation, true),
            expected.insert(page, generation).unwrap_or(0)
        );
    }
    for first in (0..40000).step_by(117) {
        let last = first + 513;
        let reference: Vec<_> = expected.range(first..last).map(|(&p, &g)| (p, g)).collect();
        assert_eq!(History::Sharded(&pages).entries(first, last), reference);
    }
}

#[test]
fn concurrent_publications_never_accept_a_mixed_generation() {
    let publication = Publication::new();
    let mut pages = ShardedPages::new();
    let mut ahead = Ahead::from(vec![(0, 257)]);
    ahead.seal((0, 0));
    publication.begin();
    pages.note(0, WHOLE, 1, true);
    pages.note(256, WHOLE, 1, true);
    publication.finish(Some(Snapshot {
        pages: pages.clone(),
        ahead: ahead.clone(),
        asking: 1,
    }));
    let barrier = std::sync::Barrier::new(5);
    let accepted = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let epoch = publication.revision.load(SeqCst);
                let initial = publication.current.read().unwrap().clone().unwrap();
                assert!(publication.valid(epoch));
                assert_eq!(
                    History::Sharded(&initial.pages).entries(0, 257),
                    [(0, 1), (256, 1)]
                );
                accepted.fetch_add(1, SeqCst);
                barrier.wait();
                for _ in 0..4000 {
                    let epoch = publication.revision.load(SeqCst);
                    if epoch & 1 != 0 {
                        std::thread::yield_now();
                        continue;
                    }
                    let snapshot = publication.current.read().unwrap().clone().unwrap();
                    let entries = History::Sharded(&snapshot.pages).entries(0, 257);
                    if publication.valid(epoch) {
                        assert_eq!(entries, [(0, snapshot.asking), (256, snapshot.asking)]);
                        accepted.fetch_add(1, SeqCst);
                    }
                }
            });
        }
        barrier.wait();
        for generation in 2..=1024 {
            publication.begin();
            pages.note(0, WHOLE, generation, true);
            std::thread::yield_now();
            pages.note(256, WHOLE, generation, true);
            publication.finish(Some(Snapshot {
                pages: pages.clone(),
                ahead: ahead.clone(),
                asking: generation,
            }));
        }
    });
    let final_snapshot = publication.current.read().unwrap().clone().unwrap();
    assert_eq!(final_snapshot.asking, 1024);
    assert!(publication.valid(publication.revision.load(SeqCst)));
    assert_eq!(
        History::Sharded(&final_snapshot.pages).entries(0, 257),
        [(0, 1024), (256, 1024)]
    );
    assert!(accepted.load(SeqCst) >= 4);
}
fn installed(
    batch: PreparedBatch,
    pages: &mut ShardedPages,
    writes: &[(usize, u16)],
    now: u64,
) -> Vec<u64> {
    let (mut before, _) = batch.install(pages, writes, now);
    resolve_previous(&mut before, now);
    before
}
#[test]
fn disjoint_preparations_install_without_lost_updates() {
    let mut live = ShardedPages::new();
    live.note(0, WHOLE, 1, true);
    live.note(BLOCK, WHOLE, 1, true);
    let a = [(0, 1), (0, 4)];
    let b = [(BLOCK, 2)];
    let (one, two) = std::thread::scope(|s| {
        let left = live.clone();
        let right = live.clone();
        let x = s.spawn(move || PreparedBatch::prepare(left, &a, true, true));
        let y = s.spawn(move || PreparedBatch::prepare(right, &b, true, true));
        (x.join().unwrap(), y.join().unwrap())
    });
    assert!(one.matches(&live));
    assert_eq!(installed(one, &mut live, &a, 2), [1, 2]);
    assert!(two.matches(&live));
    assert_eq!(installed(two, &mut live, &b, 3), [1]);
    assert_eq!(
        History::Sharded(&live).entries(0, BLOCK + 1),
        [(0, 2), (BLOCK, 3)]
    );
    assert_eq!(live.parts_since(0, 1), 5);
    assert_eq!(live.parts_since(BLOCK, 1), 2);
}
#[test]
fn overlapping_preparation_rebases_and_preserves_every_subpage() {
    let mut live = ShardedPages::new();
    live.note(0, WHOLE, 1, true);
    let a = [(0, 1)];
    let b = [(0, 2), (BLOCK, 8)];
    let one = PreparedBatch::prepare(live.clone(), &a, true, false);
    let stale = PreparedBatch::prepare(live.clone(), &b, true, true);
    let old = live.clone();
    one.install(&mut live, &a, 2);
    assert!(!stale.matches(&live));
    assert_eq!(History::Sharded(&live).entries(0, BLOCK + 1), [(0, 2)]);
    let rebased = PreparedBatch::prepare(live.clone(), &b, true, true);
    assert_eq!(installed(rebased, &mut live, &b, 3), [2, 0]);
    assert_eq!(live.parts_since(0, 1), 3);
    assert_eq!(live.parts_since(0, 2), 2);
    assert_eq!(live.parts_since(BLOCK, 0), 8);
    assert_eq!(History::Sharded(&old).entries(0, BLOCK + 1), [(0, 1)]);
}
#[test]
fn prepared_whole_page_and_disabled_subpages_match_reference() {
    let mut live = ShardedPages::new();
    live.note(17, WHOLE, 1, true);
    let writes = [(17, 1), (17, WHOLE), (17, 2), (17, 4)];
    let mut reference = live.clone();
    let expected: Vec<_> = writes
        .iter()
        .map(|&(p, m)| reference.note(p, m, 2, true))
        .collect();
    let batch = PreparedBatch::prepare(live.clone(), &writes, true, true);
    assert_eq!(installed(batch, &mut live, &writes, 2), expected);
    for since in 0..=3 {
        assert_eq!(
            live.parts_since(17, since),
            reference.parts_since(17, since)
        );
    }
    let writes = [(17, 1)];
    let batch = PreparedBatch::prepare(live.clone(), &writes, false, true);
    assert_eq!(installed(batch, &mut live, &writes, 3), [2]);
    assert_eq!(live.parts_since(17, 2), WHOLE);
}

#[test]
fn leaf_batch_preserves_duplicate_and_cross_leaf_observations() {
    let mut baseline = ShardedPages::new_mode(true);
    let mut batch = ShardedPages::new_mode(true);
    for p in (0..512).filter(|p| p % 7 != 0) {
        baseline.note(p, WHOLE, 1, true);
        batch.note(p, WHOLE, 1, true);
    }
    let old = batch.clone();
    let mut writes: Vec<_> = (0..128).map(|p| (p, 1u16 << (p % 16))).collect();
    writes.extend([
        (5, WHOLE),
        (5, 4),
        (2, 8),
        (63, 4),
        (64, 8),
        (300, 1),
        (5, 16),
    ]);
    for generation in 2..=10 {
        let a = PreparedBatch::prepare_leaf_mode(
            baseline.clone(),
            &writes,
            true,
            true,
            generation % 2 == 0,
            false,
        );
        let b = PreparedBatch::prepare_leaf_mode(
            batch.clone(),
            &writes,
            true,
            true,
            generation % 2 == 0,
            true,
        );
        assert_eq!(
            installed(a, &mut baseline, &writes, generation),
            installed(b, &mut batch, &writes, generation)
        );
        assert_eq!(
            History::Sharded(&batch).entries(0, 512),
            History::Sharded(&baseline).entries(0, 512)
        );
        let mut query: Vec<_> = (0..192).map(|p| (p, generation - 1)).collect();
        query.extend([
            (5, 0),
            (5, generation),
            (63, 1),
            (64, 1),
            (usize::MAX, 0),
            (2, 1),
        ]);
        let mut result = Vec::new();
        batch.parts_since_batch_mode(&query, &mut result, true);
        assert_eq!(
            result,
            query
                .iter()
                .map(|&(p, g)| baseline.parts_since(p, g))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(old.parts_since(5, 1), WHOLE);
    assert!(
        History::Sharded(&old)
            .entries(0, 512)
            .iter()
            .all(|&(_, g)| g == 1)
    );
}
#[test]
fn stamp_commit_resolves_generations_without_page_walk() {
    let mut live = ShardedPages::new();
    live.note(0, WHOLE, 1, true);
    let writes = [(0, 1), (0, 4), (BLOCK, 2)];
    let old = live.clone();
    let batch = PreparedBatch::prepare_mode(live.clone(), &writes, true, true, true);
    let token = batch.stamp.as_ref().unwrap().clone();
    assert!(token.get().is_none());
    let (mut previous, retired) = batch.install(&mut live, &[], 2);
    resolve_previous(&mut previous, 2);
    assert_eq!(previous, [1, 2, 0]);
    assert_eq!(token.get(), Some(&2));
    assert_eq!(
        History::Sharded(&live).entries(0, BLOCK + 1),
        [(0, 2), (BLOCK, 2)]
    );
    assert_eq!(live.parts_since(0, 1), 5);
    assert_eq!(live.parts_since(BLOCK, 0), 2);
    assert_eq!(History::Sharded(&old).entries(0, BLOCK + 1), [(0, 1)]);
    drop(retired);
    live.note(0, 8, 3, true);
    assert_eq!(live.parts_since(0, 1), 13);
    assert_eq!(live.parts_since(0, 2), 8);
}
#[test]
fn stamped_and_eager_commits_match_mixed_subpage_history() {
    let mut stamped = ShardedPages::new_mode(true);
    let mut eager = ShardedPages::new_mode(false);
    let mut seed = 9127u64;
    for generation in 1..=512u64 {
        let mut writes = Vec::new();
        for _ in 0..24 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let page = ((seed >> 32) % 23) as usize * BLOCK + ((seed >> 16) % 8) as usize;
            let mask = if seed & 7 == 0 {
                WHOLE
            } else {
                1u16 << ((seed >> 8) % 16)
            };
            writes.push((page, mask));
        }
        writes.push(writes[0]);
        let parts_on = generation % 17 != 0;
        let old = stamped.clone();
        let old_entries = History::Sharded(&old).entries(0, 24 * BLOCK);
        let expected: Vec<_> = writes
            .iter()
            .map(|&(p, m)| eager.note(p, m, generation, parts_on))
            .collect();
        let batch = PreparedBatch::prepare_mode(
            stamped.clone(),
            &writes,
            parts_on,
            true,
            generation % 5 != 0,
        );
        assert_eq!(
            installed(batch, &mut stamped, &writes, generation),
            expected
        );
        assert_eq!(
            History::Sharded(&stamped).entries(0, 24 * BLOCK),
            History::Sharded(&eager).entries(0, 24 * BLOCK)
        );
        assert_eq!(History::Sharded(&old).entries(0, 24 * BLOCK), old_entries);
        for &(page, _) in &writes {
            for since in [0, generation / 2, generation.saturating_sub(1), generation] {
                assert_eq!(
                    stamped.parts_since(page, since),
                    eager.parts_since(page, since)
                );
            }
        }
    }
}

#[test]
fn same_shard_batches_preserve_sparse_masks_and_duplicate_order() {
    let mut seed = 17u64;
    for radix in [false, true] {
        for lazy in [false, true] {
            for group in [false, true] {
                let mut live = ShardedPages::new_mode(radix);
                let mut reference = ShardedPages::new_mode(radix);
                for now in 1..=16u64 {
                    let mut writes = Vec::new();
                    for i in 0..768usize {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let page = ((i / 48) % 5) * BLOCK + ((seed >> 32) as usize % 128);
                        let mask = match i % 7 {
                            0 => WHOLE,
                            1 => 0,
                            _ => 1 << (seed % 16),
                        };
                        writes.push((page, mask));
                    }
                    let prior = live.clone();
                    let before = History::Sharded(&prior).entries(0, 8 * BLOCK);
                    let want = now % 3 != 0;
                    let parts = now % 5 != 0;
                    let expected: Vec<_> = writes
                        .iter()
                        .map(|&(p, m)| reference.note(p, m, now, parts))
                        .collect();
                    let prepared = PreparedBatch::prepare_leaf_mode(
                        live.clone(),
                        &writes,
                        parts,
                        want,
                        lazy,
                        group,
                    );
                    let actual = installed(prepared, &mut live, &writes, now);
                    assert_eq!(actual, if want { expected } else { Vec::new() });
                    assert_eq!(
                        History::Sharded(&live).entries(0, 8 * BLOCK),
                        History::Sharded(&reference).entries(0, 8 * BLOCK)
                    );
                    assert_eq!(History::Sharded(&prior).entries(0, 8 * BLOCK), before);
                    for &(p, _) in &writes {
                        assert_eq!(
                            live.parts_since(p, now - 1),
                            reference.parts_since(p, now - 1)
                        );
                    }
                }
            }
        }
    }
}
