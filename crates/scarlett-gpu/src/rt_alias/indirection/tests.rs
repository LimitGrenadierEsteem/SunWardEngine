use super::super::{
    arena,
    lease::{Pending, Ready},
    scheduler,
    snapshot_flight::{self, Recording},
    transaction::Table,
};
use super::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
fn ready(host: &crate::host::Host, color: [f32; 4]) -> Arc<Ready> {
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
    let mut p = Pending::start(host, desc, color).unwrap();
    let start = std::time::Instant::now();
    loop {
        if let Some(r) = p.poll().unwrap() {
            return Arc::new(r);
        }
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_versioned_mapping_shader() {
    let host = crate::host::host().expect("native host required");
    let d = &host.device;
    let a = ready(host, [1.0, 0.0, 0.0, 1.0]);
    let b = ready(host, [0.0, 1.0, 0.0, 1.0]);
    let table = Table::new(d).unwrap();
    let red = unsafe { table.replace(&a) }.unwrap();
    let green = unsafe { table.replace(&b) }.unwrap();
    let aid = a.backing().0;
    let bid = b.backing().0;
    assert_ne!(aid, bid);
    assert_eq!(red.backing(), a.backing());
    assert_eq!(green.backing(), b.backing());
    assert!(super::super::backing::contains(aid) && super::super::backing::contains(bid));
    let m = Mapping::new();
    let old = m
        .replace(
            0,
            37,
            Some(Entry {
                main: red.clone(),
                twin: Some(green.clone()),
            }),
        )
        .unwrap();
    let new = m
        .replace(
            old.epoch,
            37,
            Some(Entry {
                main: green.clone(),
                twin: Some(red.clone()),
            }),
        )
        .unwrap();
    assert!(matches!(
        m.replace(old.epoch, 37, None),
        Err(Error::Registry(RegistryError::Stale))
    ));
    assert!(m.replace(new.epoch, LOGICAL_LIMIT, None).is_err());
    assert_eq!(m.snapshot().unwrap().epoch, new.epoch);
    const HLSL: &str = r#"
Texture2D<float4> tex[256] : register(t0);
ByteAddressBuffer mapping : register(t256);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(SRV(t0,numDescriptors=256,flags=DESCRIPTORS_VOLATILE)), SRV(t256), UAV(u0)")]
[numthreads(1,1,1)]
void main(){
    uint slot=mapping.Load(37*8);
    uint twin=mapping.Load(37*8+4);
    uint missing=mapping.Load(38*8);
    if(slot>=256 || twin>=256 || missing!=0xffffffff){result.Store4(0,uint4(0,0,0,0));return;}
    result.Store4(0,asuint(tex[slot].Load(int3(0,0,0))));
    result.Store4(16,asuint(tex[twin].Load(int3(0,0,0))));
}
"#;
    let code =
        crate::host::compile(HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let root: ID3D12RootSignature = unsafe { d.CreateRootSignature(0, &code) }.unwrap();
    let mut pd = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { d.CreateComputePipelineState(&pd) }.unwrap();
    unsafe {
        std::mem::ManuallyDrop::drop(&mut pd.pRootSignature);
    }
    for (snap, expected) in [
        (&old, [[1., 0., 0., 1.], [0., 1., 0., 1.]]),
        (&new, [[0., 1., 0., 1.], [1., 0., 0., 1.]]),
    ] {
        let words = snap.words();
        let (mapping, ptr) = host.shared_buffer((words.len() * 4) as u64).unwrap();
        let (output, data) = host.shared_buffer(256).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                ptr.cast::<u8>(),
                words.len() * 4,
            );
        }
        let mut r = Recording::new(d).unwrap();
        r.keep(&mapping).unwrap();
        r.keep(&output).unwrap();
        r.keep(&root).unwrap();
        r.keep(&pso).unwrap();
        unsafe {
            r.bind_mapping(snap).unwrap();
            let l = r.list();
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pso);
            l.SetComputeRootDescriptorTable(
                0,
                snap.page().unwrap().GetGPUDescriptorHandleForHeapStart(),
            );
            l.SetComputeRootShaderResourceView(1, mapping.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
            l.ResourceBarrier(&[
                crate::host::transition(
                    a.native(),
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
                crate::host::transition(
                    b.native(),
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
                    a.native(),
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ),
                crate::host::transition(
                    b.native(),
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
        let ticket = unsafe { r.submit() }.unwrap();
        let start = std::time::Instant::now();
        while !ticket.complete() {
            if start.elapsed() > std::time::Duration::from_secs(10) {
                std::process::abort();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        snapshot_flight::pump();
        assert_eq!(
            unsafe { std::ptr::read_unaligned(data.cast::<[[f32; 4]; 2]>()) },
            expected
        );
    }
    // Full base page forces a new page. A mapping cannot mix both pages.
    let base = arena::shared(d).unwrap();
    let mut held = Vec::new();
    while base.free_slots() > 0 {
        held.push(base.allocate().unwrap());
    }
    let extra = arena::page(d, 1).unwrap();
    let weak = Arc::downgrade(&extra);
    let other = Table::new_on(d, extra.clone()).unwrap();
    let p = unsafe { other.copy(&red) }.unwrap();
    assert_ne!(p.identity().0, red.identity().0);
    assert!(
        m.replace(
            new.epoch,
            38,
            Some(Entry {
                main: p.clone(),
                twin: None
            })
        )
        .is_err()
    );
    assert_eq!(m.snapshot().unwrap().epoch, new.epoch);
    let mut r = Recording::new(d).unwrap();
    unsafe {
        r.bind(&p).unwrap();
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
    let ticket = unsafe { r.submit() }.unwrap();
    drop(p);
    drop(other);
    drop(extra);
    snapshot_flight::pump();
    assert!(weak.upgrade().is_some());
    assert!(!ticket.complete());
    drop(gate);
    let start = std::time::Instant::now();
    while weak.upgrade().is_some() {
        snapshot_flight::pump();
        if start.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    drop(held);
    eprintln!(
        "RT_ALIAS_INDIRECTION_PASS: logical index 37, main/twin snapshots, shader lookup, page growth and fence retirement"
    );
}

#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_bounded_snapshot_flights() {
    let host = crate::host::host().expect("native host required");
    let d = &host.device;
    let a = ready(host, [1., 0., 0., 1.]);
    let table = Table::new(d).unwrap();
    let p = unsafe { table.replace(&a) }.unwrap();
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
    let mut tickets = Vec::new();
    for _ in 0..32 {
        let mut r = Recording::new(d).unwrap();
        unsafe {
            r.bind(&p).unwrap();
            tickets.push(r.submit().unwrap());
        }
    }
    let mut r = Recording::new(d).unwrap();
    unsafe {
        r.bind(&p).unwrap();
    }
    assert!(matches!(
        unsafe { r.submit() },
        Err(Error::Registry(RegistryError::Busy))
    ));
    snapshot_flight::pump();
    assert!(tickets.iter().all(|t| !t.complete()));
    drop(gate);
    let start = std::time::Instant::now();
    while tickets.iter().any(|t| !t.complete()) {
        if start.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    snapshot_flight::pump();
    let mut r = Recording::new(d).unwrap();
    unsafe {
        r.bind(&p).unwrap();
    }
    let t = unsafe { r.submit() }.unwrap();
    let start = std::time::Instant::now();
    while !t.complete() {
        if start.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    snapshot_flight::pump();
    eprintln!(
        "RT_ALIAS_BOUNDED_FLIGHTS_PASS: 32 accepted, 33rd rejected, admission restored after fence"
    );
}

#[test]
#[ignore = "explicit native hardware acceptance with selected Agility SDK"]
fn native_mapping_with_debug_layer() {
    assert_eq!(std::env::var("SCARLETT_D3D12_DEBUG").as_deref(), Ok("1"));
    let version: u32 = std::env::var("SUNWARD_TEST_SDK_VERSION")
        .unwrap()
        .parse()
        .unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config).unwrap();
        let factory: ID3D12DeviceFactory = config
            .unwrap()
            .CreateDeviceFactory(version, windows::core::PCSTR(path.as_ptr().cast()))
            .unwrap();
        let debug: ID3D12Debug = factory
            .GetConfigurationInterface(&CLSID_D3D12Debug)
            .expect("selected SDK debug interface unavailable");
        debug.EnableDebugLayer();
        factory.ApplyToGlobalState().unwrap();
    }
    let host = crate::host::host().expect("native host required");
    assert!(
        host.device.cast::<ID3D12InfoQueue>().is_ok(),
        "requested debug layer unavailable"
    );
    native_versioned_mapping_shader();
    native_bounded_snapshot_flights();
    assert!(
        host.log_messages().is_none(),
        "D3D12 validation reported error"
    );
    eprintln!(
        "RT_ALIAS_AGILITY_DEBUG_PASS: native mapping and bounded flights, zero reported debug errors"
    );
}
