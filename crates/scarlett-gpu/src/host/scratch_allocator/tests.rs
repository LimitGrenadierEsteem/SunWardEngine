use super::*;

#[test]
#[ignore = "requires a fresh process with SCARLETT_D3D12_WARP=1 and SCARLETT_SCRATCH_POOL=1"]
fn warp_scratch_reservation_modes() {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(made_host().is_none());
    assert_eq!(std::env::var("SCARLETT_D3D12_WARP").as_deref(), Ok("1"));
    assert_eq!(std::env::var("SCARLETT_SCRATCH_POOL").as_deref(), Ok("1"));
    let host = host().expect("WARP host");
    let list = host.new_list().expect("scratch list");

    let (gpu0, ptr0) = list.scratch(0).expect("minimum range");
    let (held, gpu1, ptr1) = list.scratch_held(257).expect("held range");
    let (copy, at, ptr2) = list.scratch_at(1).expect("copy range");
    let base = unsafe { held.GetGPUVirtualAddress() };
    assert_eq!(gpu0, base);
    assert_eq!(gpu1, base + 256);
    assert_eq!(at, 768);
    assert_eq!(held.as_raw(), copy.as_raw());
    assert_eq!(ptr1 as usize - ptr0 as usize, 256);
    assert_eq!(ptr2 as usize - ptr0 as usize, 768);

    let (last, last_ptr) = list
        .scratch(SCRATCH_FIRST - 1024)
        .expect("fill first chunk");
    assert_eq!(last, base + 1024);
    assert_eq!(last_ptr as usize - ptr0 as usize, 1024);
    assert_eq!(list.scratch_kept(), SCRATCH_FIRST);

    let (next, offset, _) = list.scratch_at(1).expect("rollover");
    assert_eq!(offset, 0);
    assert_ne!(next.as_raw(), held.as_raw());
    assert_eq!(list.scratch_kept(), SCRATCH_FIRST + SCRATCH_CHUNK);

    let (large, large_gpu, _) = list.scratch_held(SCRATCH_CHUNK + 1).expect("standalone");
    assert_eq!(large_gpu, unsafe { large.GetGPUVirtualAddress() });
    assert!(unsafe { large.GetDesc().Width } >= SCRATCH_CHUNK + 256);
    assert_eq!(list.scratch_kept(), SCRATCH_FIRST + SCRATCH_CHUNK);
    assert!(list.scratch(u64::MAX).is_none());
    assert!(list.scratch_held(u64::MAX).is_none());
    assert!(list.scratch_at(u64::MAX).is_none());

    // The large and failed requests must not advance the pooled cursor.
    let (after, after_at, _) = list.scratch_at(1).expect("pooled cursor unchanged");
    assert_eq!(after.as_raw(), next.as_raw());
    assert_eq!(after_at, 256);

    list.close();
    host.execute(&[&list]);
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    list.reset();
    assert_eq!(list.scratch_kept(), 0);
    list.close();
}

#[test]
#[ignore = "fresh D3D12 process; optional native adapter and warm-pool rounds"]
fn warp_parallel_scratch_disjoint_ranges() {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(made_host().is_none());
    let native = std::env::var("SCARLETT_SCRATCH_TEST_NATIVE").as_deref() == Ok("1");
    assert_eq!(
        std::env::var("SCARLETT_D3D12_WARP").as_deref(),
        Ok(if native { "0" } else { "1" })
    );
    let host = host().expect("D3D12 host");
    if native {
        let adapter = host.adapter.as_ref().expect("native DXGI adapter");
        let desc = unsafe { adapter.GetDesc() }.expect("adapter description");
        eprintln!(
            "native_adapter={}",
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0')
        );
    }
    let list = host.new_list().expect("scratch list");
    let worker_count: usize = std::env::var("SCARLETT_SCRATCH_TEST_WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    assert!((1..=16).contains(&worker_count));
    let rounds: usize = std::env::var("SCARLETT_SCRATCH_TEST_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    assert!((1..=16).contains(&rounds));
    const PER_WORKER: usize = 4096;
    for round in 0..rounds {
        let start = std::time::Instant::now();
        let barrier = std::sync::Barrier::new(worker_count);
        let arena = &list.scratch;
        let ranges = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for worker in 0..worker_count {
                let arena = arena;
                let barrier = &barrier;
                workers.push(scope.spawn(move || {
                    let mut ranges = Vec::with_capacity(PER_WORKER);
                    barrier.wait();
                    for i in 0..PER_WORKER {
                        let len = (1 + (i % 5)) as u64 * 256;
                        let (gpu, ptr) = match i % 3 {
                            0 => arena
                                .reserve(
                                    len,
                                    crate::prep_profile::counters(),
                                    |_, base, at, ptr| (base + at, ptr),
                                )
                                .unwrap(),
                            1 => {
                                let (resource, gpu, ptr) = arena
                                    .reserve(
                                        len,
                                        crate::prep_profile::counters(),
                                        |r, base, at, ptr| (r.clone(), base + at, ptr),
                                    )
                                    .unwrap();
                                assert!(gpu >= unsafe { resource.GetGPUVirtualAddress() });
                                (gpu, ptr)
                            }
                            _ => {
                                let (resource, at, ptr) = arena
                                    .reserve(
                                        len,
                                        crate::prep_profile::counters(),
                                        |r, _, at, ptr| (r.clone(), at, ptr),
                                    )
                                    .unwrap();
                                (unsafe { resource.GetGPUVirtualAddress() } + at, ptr)
                            }
                        };
                        assert_eq!(gpu % 256, 0);
                        let marker = (worker + 1) as u8;
                        // SAFETY: disjoint ranges reserved by the allocator.
                        unsafe { std::ptr::write_bytes(ptr, marker, len as usize) };
                        ranges.push((gpu, ptr as usize, len, marker));
                    }
                    ranges
                }));
            }
            workers
                .into_iter()
                .flat_map(|w| w.join().unwrap())
                .collect::<Vec<_>>()
        });
        let elapsed = start.elapsed();
        assert_eq!(ranges.len(), worker_count * PER_WORKER);
        let mut gpu_order = ranges.clone();
        gpu_order.sort_unstable_by_key(|r| r.0);
        assert!(
            gpu_order
                .windows(2)
                .all(|pair| pair[0].0 + pair[0].2 <= pair[1].0)
        );
        let mut cpu_order = ranges;
        cpu_order.sort_unstable_by_key(|r| r.1);
        assert!(
            cpu_order
                .windows(2)
                .all(|pair| pair[0].1 + pair[0].2 as usize <= pair[1].1)
        );
        for (_, ptr, len, marker) in cpu_order {
            let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
            assert!(bytes.iter().all(|&b| b == marker));
        }
        let kept = list.scratch_kept();
        assert!(kept >= (worker_count * PER_WORKER * 256) as u64);
        list.close();
        host.execute(&[&list]);
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        list.reset();
        if scratch_pool() {
            assert_eq!(list.scratch_kept(), 0);
        }
        eprintln!(
            "round={} parallel_scratch={} workers={} requests={} elapsed_us={} retained_bytes={}",
            round,
            std::env::var("SCARLETT_PARALLEL_SCRATCH").unwrap_or_default(),
            worker_count,
            worker_count * PER_WORKER,
            elapsed.as_micros(),
            kept
        );
    }
    assert!(list.scratch(256).is_some());
    list.close();
}

#[test]
#[ignore = "fresh D3D12 process with SCARLETT_INDIRECT_SCRATCH_POOL=1"]
fn native_retired_indirect_scratch_reused_only_after_closed_reset() {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(made_host().is_none());
    assert!(batch_pool());
    let host = host().expect("D3D12 host");
    if let Some(adapter) = host.adapter.as_ref() {
        let desc = unsafe { adapter.GetDesc() }.expect("adapter description");
        eprintln!(
            "retired_scratch_adapter={}",
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0')
        );
    }
    assert!(!crate::residency::pressured());
    let list = host.new_list().expect("first list");
    let other = host.new_list().expect("second list");
    let small = 64 << 10;
    let first = list.indirect_scratch(small).expect("first scratch");
    let identity = first.as_raw() as usize;
    // Record a state change. Growing must restore the replaced buffer
    // to COMMON before it becomes eligible for reuse after retirement.
    unsafe {
        list.list.ResourceBarrier(&[transition(
            &first,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        )]);
    }
    list.indirect_readable(&first);
    let bigger = list.indirect_scratch(2 * small).expect("grown scratch");
    assert_ne!(bigger.as_raw() as usize, identity);
    assert_eq!(super::retired::cached(small), 0);
    let not_retired = other.indirect_scratch(small).expect("concurrent recording");
    assert_ne!(not_retired.as_raw() as usize, identity);
    assert!(list.indirect_scratch(u64::MAX).is_none());
    drop(first);
    list.close();
    host.execute(&[&list]);
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    // Closing/executing alone does not return the resource to the cache.
    assert_eq!(super::retired::cached(small), 0);
    list.reset();
    assert_eq!(super::retired::cached(small), 1);
    let consumer = host.new_list().expect("consumer list");
    let reused = consumer.indirect_scratch(small).expect("recycled scratch");
    assert_eq!(reused.as_raw() as usize, identity);
    assert_eq!(super::retired::cached(small), 0);
    // Verify that the high-water buffer remains local to the original list.
    assert_eq!(
        list.indirect_scratch(2 * small).unwrap().as_raw(),
        bigger.as_raw()
    );
    for x in [&list, &other, &consumer] {
        x.close();
    }
    host.execute(&[&list, &other, &consumer]);
    unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
    eprintln!(
        "RETIRED_INDIRECT_PASS: closed_reset=true exact_size_reuse=true no_early_reuse=true high_water_retained=true"
    );
}
