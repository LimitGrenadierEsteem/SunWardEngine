use super::super::{
    allocator,
    lease::Pending,
    scheduler,
    snapshot_flight::{self, Recording},
};
use super::*;
use windows::{
    Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC},
    core::Interface,
};
fn ready(mut p: Pending) -> Ready {
    let start = std::time::Instant::now();
    loop {
        if let Some(r) = p.poll().unwrap() {
            return r;
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_async_arena_snapshot_recycling() {
    let host = crate::host::host().expect("native host required");
    let d = &host.device;
    let baseline = allocator::live_heap_bytes();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let a = Arc::new(ready(
        Pending::start(host, desc, [1.0, 0.0, 0.0, 1.0]).unwrap(),
    ));
    let b = Arc::new(ready(
        Pending::start(host, desc, [0.0, 1.0, 0.0, 1.0]).unwrap(),
    ));
    let table = Table::new(d).unwrap();
    let old = unsafe { table.replace(&a) }.unwrap();
    let physical = old.physical();
    let weak = Arc::downgrade(&old);
    let weak_ready = Arc::downgrade(&a);
    const HLSL: &str = r#"
Texture2D<float4> tex : register(t0);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(1,1,1)]
void main(){ result.Store4(0,asuint(tex.Load(int3(0,0,0)))); }
"#;
    let code =
        crate::host::compile(HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let root: ID3D12RootSignature = unsafe { d.CreateRootSignature(0, &code) }.unwrap();
    let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { d.CreateComputePipelineState(&pso_desc) }.unwrap();
    unsafe {
        std::mem::ManuallyDrop::drop(&mut pso_desc.pRootSignature);
    }
    let (output, data) = host.shared_buffer(256).unwrap();
    let mut recording = Recording::new(d).unwrap();
    recording.keep(&output).unwrap();
    recording.keep(&root).unwrap();
    recording.keep(&pso).unwrap();
    unsafe {
        recording.bind(&old).unwrap();
        std::ptr::write_bytes(data, 0xee, 16);
        let l = recording.list();
        l.SetComputeRootSignature(&root);
        l.SetPipelineState(&pso);
        l.SetComputeRootDescriptorTable(0, old.gpu());
        l.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        l.ResourceBarrier(&[
            crate::host::transition(
                old.resource(),
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&[
            crate::host::transition(
                old.resource(),
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            ),
            crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ]);
    }
    struct Gate(ID3D12Fence);
    impl Drop for Gate {
        fn drop(&mut self) {
            unsafe {
                if self.0.Signal(1).is_err() {
                    std::process::abort();
                }
            }
        }
    }
    let gate = Gate(unsafe { d.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap());
    unsafe {
        scheduler::SHARED
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .queue
            .Wait(&gate.0, 1)
    }
    .unwrap();
    let ticket = unsafe { recording.submit() }.unwrap();
    let new = unsafe { table.replace(&b) }.unwrap();
    assert_eq!(new.heap().as_raw(), old.heap().as_raw());
    assert_ne!(new.physical().0, physical.0);
    drop(old);
    drop(a);
    snapshot_flight::pump();
    assert!(!ticket.complete());
    assert!(weak.upgrade().is_some() && weak_ready.upgrade().is_some());
    drop(ticket);
    drop(gate);
    let start = std::time::Instant::now();
    while weak.upgrade().is_some() {
        snapshot_flight::pump();
        if start.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(weak_ready.upgrade().is_none());
    let result = unsafe { std::ptr::read_unaligned(data.cast::<[f32; 4]>()) };
    assert_eq!(result, [1.0, 0.0, 0.0, 1.0]);
    let recycled = unsafe { table.copy(&new) }.unwrap();
    assert_eq!(recycled.physical().0, physical.0);
    assert!(recycled.physical().1 > physical.1);
    let weak_failed = Arc::downgrade(&recycled);
    let mut failed = Recording::new(d).unwrap();
    unsafe {
        failed.bind(&recycled).unwrap();
    }
    scheduler::INJECT.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(unsafe { failed.submit() }.is_err());
    table.clear();
    drop(recycled);
    drop(new);
    drop(b);
    assert!(weak_failed.upgrade().is_some());
    let start = std::time::Instant::now();
    while weak_failed.upgrade().is_some() {
        snapshot_flight::pump();
        if start.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(allocator::live_heap_bytes(), baseline);
    eprintln!(
        "RT_ALIAS_ASYNC_ARENA_PASS: shared heap, gated shader, abandoned ticket, generation-safe slot reuse, signal recovery"
    );
}

#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_arena_exhaustion_and_rollback() {
    let host = crate::host::host().expect("native host required");
    let d = &host.device;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let resource = Arc::new(ready(
        Pending::start(host, desc, [1.0, 0.0, 0.0, 1.0]).unwrap(),
    ));
    let table = Table::new(d).unwrap();
    let current = unsafe { table.replace(&resource) }.unwrap();
    let arena = arena::shared(d).unwrap();
    let mut held = Vec::new();
    for _ in 1..arena::CAPACITY {
        held.push(arena.allocate().unwrap());
    }
    assert!(matches!(
        unsafe { table.replace(&resource) },
        Err(Error::Registry(RegistryError::Busy))
    ));
    assert_eq!(table.snapshot().unwrap().physical(), current.physical());
    let last = held.pop().unwrap();
    let expected = (last.index, last.generation);
    drop(last);
    let next = unsafe { table.copy(&current) }.unwrap();
    assert_eq!(next.physical(), (expected.0, expected.1 + 1));
    assert_ne!(next.physical().0, current.physical().0);
    table.clear();
    drop(current);
    drop(next);
    drop(held);
    assert_eq!(Arc::strong_count(&resource), 1);
    eprintln!(
        "RT_ALIAS_ARENA_EXHAUSTION_PASS: 256 slots, rollback, recycled generation, no leaked allocation pins"
    );
}
