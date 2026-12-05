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


#[test]
#[ignore="actual native DIRECT queue; recorded before submission; real GPU readback"]
fn native_direct_scratch_shared_generations_and_ordered_readback(){
    use super::direct;
    let version=std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path=std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version,&path).unwrap();
    scarlett_core::logging::init("info");
    assert_eq!(crate::device::enable_pc_capabilities(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(),crate::object::S_OK);
    let host=host().unwrap();
    assert!(direct::enabled());
    assert_eq!(crate::resource::pc_native_profile::unified_memory(),Some(false));
    assert_eq!(direct::stats(),(0,0));
    const N:usize=96;
    const STRIDE:usize=32;
    let (src,src_data)=host.shared_buffer((N*16) as u64).unwrap();
    let (dst,dst_data)=host.shared_buffer((N*STRIDE) as u64).unwrap();
    let fill=crate::indirect::make_from(&host.device,r#"
#define RS "RootConstants(num32BitConstants=1,b0), UAV(u0)"
cbuffer C:register(b0){uint value;}
RWByteAddressBuffer scratch:register(u0);
[RootSignature(RS)]
[numthreads(1,1,1)] void main(){scratch.Store(0,value);}
"#).unwrap();
    unsafe{
        std::ptr::write_bytes(dst_data,0xcd,N*STRIDE);
        for i in 0..N{
            let record=[3u32,1,i as u32*3,0x51000000|i as u32];
            std::ptr::copy_nonoverlapping(record.as_ptr(),src_data.cast::<u32>().add(i*4),4);
        }
    }
    let mut runs=Vec::new();
    let mut ids=[[0usize;4];2];
    let mut private_bytes=0u64;
    let started=std::time::Instant::now();
    for i in 0..N{
        let list=host.new_list().unwrap();
        let phase=usize::from(i>=N/2);
        let geometry_size=if phase==0{1<<20}else{32<<20};
        let argument_size=if phase==0{64<<10}else{128<<10};
        let plan_size=argument_size;
        private_bytes+=geometry_size+argument_size+plan_size+(64<<10);
        let geometry=list.mesh_scratch_buffer(false,geometry_size).unwrap();
        let plan=list.mesh_scratch_buffer(true,plan_size).unwrap();
        let args=list.indirect_scratch(argument_size).unwrap();
        let bounded=crate::indirect::bound(&list,(&src,(i*16) as u64),None,(0,16,1)).unwrap();
        assert_eq!(bounded.as_raw(),args.as_raw());
        let card=list.card_budget.get().unwrap().as_ref().expect("card work budget");
        let here=[geometry.as_raw() as usize,plan.as_raw() as usize,args.as_raw() as usize,card.as_raw() as usize];
        if i==0||i==N/2{ids[phase]=here;}
        assert_eq!(here,ids[phase],"no per-list physical allocation");
        assert_eq!(here.into_iter().collect::<std::collections::BTreeSet<_>>().len(),4);
        for r in [&geometry,&plan,&args,card]{
            assert_eq!(crate::resource::pc_native_profile::domain(r),crate::resource::pc_native_profile::Domain::Local);
        }
        let base=(i*STRIDE) as u64;
        unsafe{
            list.list.ResourceBarrier(&[transition(&bounded,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&dst,base,&bounded,0,16);
            list.list.ResourceBarrier(&[transition(&bounded,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
            for (j,r) in [&geometry,&plan].into_iter().enumerate(){
                list.list.ResourceBarrier(&[transition(r,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.list.SetComputeRootSignature(&fill.root);
                list.list.SetPipelineState(&fill.pso);
                list.list.SetComputeRoot32BitConstant(0,0x52000000|((j as u32)<<16)|i as u32,0);
                list.list.SetComputeRootUnorderedAccessView(1,r.GetGPUVirtualAddress());
                list.list.Dispatch(1,1,1);
                list.list.ResourceBarrier(&[transition(r,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyBufferRegion(&dst,base+16+(j*4) as u64,r,0,4);
                list.list.ResourceBarrier(&[transition(r,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_COMMON)]);
            }
            // The clamp must start from a zero work budget for every list,
            // even though all use one local UAV. Copy its actual cost out.
            list.list.ResourceBarrier(&[transition(card,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&dst,base+24,card,0,4);
            list.list.ResourceBarrier(&[transition(card,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        }
        list.keep(&src);list.keep(&dst);list.keep(&fill.root);list.keep(&fill.pso);
        list.close();
        runs.push(list);
    }
    assert_eq!(ids[0][3],ids[1][3]);
    for i in 0..3{assert_ne!(ids[0][i],ids[1][i]);}
    let (created,live)=direct::stats();
    assert_eq!(created,7);
    assert_eq!(live,(32<<20)+(5<<16));
    // Record all 96 lists before any are submitted. Submit in reverse
    // order, so the first generation must still be valid after growth.
    let reversed:Vec<_>=runs.iter().rev().collect();
    host.execute(&reversed);
    unsafe{
        host.device.GetDeviceRemovedReason().unwrap();
        for i in 0..N{
            let out=std::slice::from_raw_parts(dst_data.cast::<u32>().add(i*STRIDE/4),7);
            assert_eq!(out,[3,1,i as u32*3,0x51000000|i as u32,0x52000000|i as u32,0x52010000|i as u32,3],"GPU readback list {i}");
        }
    }
    for list in &runs{list.reset();}
    let after=host.new_list().unwrap();
    assert_eq!(after.mesh_scratch_buffer(false,1<<20).unwrap().as_raw() as usize,ids[1][0]);
    assert_eq!(after.indirect_scratch(64<<10).unwrap().as_raw() as usize,ids[1][2]);
    after.close();
    host.execute(&[&after]);
    assert_eq!(direct::stats(),(created,live));
    println!("PASS51_DIRECT_SCRATCH_GPU lists={N} checked_words={} generations={created} current_local_bytes={live} exclusive_payload_bytes={private_bytes} reverse_submission=true retained_growth=true budget_reset=true elapsed_ms={}",N*7,started.elapsed().as_millis());
}
