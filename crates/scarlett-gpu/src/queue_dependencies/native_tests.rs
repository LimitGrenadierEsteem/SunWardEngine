//! A real COPY -> COMPUTE -> DIRECT dependency chain. No CPU wait between
//! producer and consumer submissions. Known test-owned resources only.
use super::*;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

#[test]
fn native_copy_compute_direct_gpu_wait_chain() {
    const N: u64 = 256;
    let host = crate::host::host().expect("native D3D12 device required");
    let device = host.device();
    let debug = std::env::var_os("SCARLETT_D3D12_DEBUG").is_some_and(|v| v == "1");
    if debug {
        assert!(
            device.cast::<ID3D12InfoQueue>().is_ok(),
            "D3D12 Debug Layer unavailable"
        );
        assert!(host.log_messages().is_none(), "D3D12 initialization error");
    }
    let shader = crate::host::compile(
        r#"
#define RS "SRV(t0), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    dst.Store(tid.x * 4, src.Load(tid.x * 4) ^ 0x5a5a1234u);
}
"#,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .unwrap();

    // SAFETY: all objects, descriptors, queue/fence identities and resources
    // are owned by this test. Only the final fence is waited on by the CPU.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &shader).unwrap();
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: shader.as_ptr().cast(),
                    BytecodeLength: shader.len(),
                },
                ..Default::default()
            })
            .unwrap();
        let (upload, ptr) = host.upload_buffer(N).expect("test upload");
        assert!(!ptr.is_null());
        for i in 0..64u32 {
            ptr.cast::<u32>()
                .add(i as usize)
                .write(i.wrapping_mul(1234567));
        }
        let readback = host.read_back_buffer(N).expect("test readback");
        let make_buffer = |flags| {
            let mut out: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: N,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: flags,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap();
            out.unwrap()
        };
        let src = make_buffer(D3D12_RESOURCE_FLAG_NONE);
        let dst = make_buffer(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

        let kinds = [D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT];
        let queues: Vec<ID3D12CommandQueue> = kinds
            .iter()
            .map(|&kind| {
                device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: kind,
                        ..Default::default()
                    })
                    .unwrap()
            })
            .collect();
        let fences: Vec<ID3D12Fence> = kinds
            .iter()
            .map(|_| device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap())
            .collect();
        let allocators: Vec<ID3D12CommandAllocator> = kinds
            .iter()
            .map(|&kind| device.CreateCommandAllocator(kind).unwrap())
            .collect();
        let lists: Vec<ID3D12GraphicsCommandList> = kinds
            .iter()
            .zip(&allocators)
            .map(|(&kind, alloc)| device.CreateCommandList(0, kind, alloc, None).unwrap())
            .collect();
        let mut pool = crate::compute_pool::ComputePool::new(device).unwrap();
        lists[0].CopyBufferRegion(&src, 0, &upload, 0, N);
        lists[0].Close().unwrap();
        lists[1].CopyBufferRegion(&readback, 0, &dst, 0, N);
        lists[1].Close().unwrap();

        let k1 = ResourceKey {
            backing: 1,
            generation: 1,
        };
        let k2 = ResourceKey {
            backing: 2,
            generation: 1,
        };
        let mut registry = DependencyRegistry::default();
        registry.register(k1, N, true).unwrap();
        registry.register(k2, N, true).unwrap();
        let access = |key, mode| Access {
            key,
            range: 0..N,
            mode,
        };
        let f = |queue, value| FencePoint {
            queue: QueueId(queue),
            value,
        };
        let copy = [access(k1, Mode::Write)];
        let compute = [access(k1, Mode::Read), access(k2, Mode::Write)];
        let direct = [access(k2, Mode::Read)];
        assert!(registry.plan(f(0, 1), &copy).unwrap().is_empty());
        queues[0].ExecuteCommandLists(&[Some(lists[0].cast::<ID3D12CommandList>().unwrap())]);
        queues[0].Signal(&fences[0], 1).unwrap();
        registry.record_signalled(f(0, 1), &copy).unwrap();
        assert_eq!(registry.plan(f(1, 1), &compute).unwrap(), vec![f(0, 1)]);
        let leases = vec![
            src.cast().unwrap(),
            dst.cast().unwrap(),
            root.cast().unwrap(),
            pso.cast().unwrap(),
        ];
        let value = pool
            .try_submit(&[(&fences[0], 1)], leases, |list| {
                list.ResourceBarrier(&[
                    crate::host::transition(
                        &src,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ),
                    crate::host::transition(
                        &dst,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
                list.SetPipelineState(&pso);
                list.SetComputeRootSignature(&root);
                list.SetComputeRootShaderResourceView(0, src.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(1, dst.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[
                    crate::host::transition(
                        &src,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                    crate::host::transition(
                        &dst,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
            })
            .unwrap()
            .unwrap();
        assert_eq!(value, 1);
        registry.record_signalled(f(1, value), &compute).unwrap();
        assert_eq!(registry.plan(f(2, 1), &direct).unwrap(), vec![f(1, value)]);
        queues[1].Wait(pool.fence(), value).unwrap();
        queues[1].ExecuteCommandLists(&[Some(lists[1].cast::<ID3D12CommandList>().unwrap())]);
        queues[1].Signal(&fences[1], 1).unwrap();
        registry.record_signalled(f(2, 1), &direct).unwrap();

        fences[1]
            .SetEventOnCompletion(1, HANDLE::default())
            .unwrap();
        for (i, fence) in [&fences[0], pool.fence(), &fences[1]]
            .into_iter()
            .enumerate()
        {
            let value = fence.GetCompletedValue();
            assert_eq!(value, 1, "fence for queue {i}");
            registry.retire(f(i as u64, value)).unwrap();
        }
        pool.retire();
        device.GetDeviceRemovedReason().unwrap();
        let mut mapped = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut mapped)).unwrap();
        assert!(!mapped.is_null());
        let words = std::slice::from_raw_parts(mapped.cast::<u32>(), 64);
        for (i, &word) in words.iter().enumerate() {
            assert_eq!(word, (i as u32).wrapping_mul(1234567) ^ 0x5a5a1234);
        }
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        if debug {
            assert!(
                host.log_messages().is_none(),
                "D3D12 debug layer reported an error"
            );
            eprintln!("VALIDATED: D3D12 InfoQueue: no ERROR/CORRUPTION messages");
        }
        eprintln!(
            "VALIDATED: COPY -> COMPUTE dispatch -> DIRECT readback; 64 words; 2 GPU queue waits"
        );
    }
}
