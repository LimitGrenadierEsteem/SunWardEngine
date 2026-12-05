use super::super::{
    lease::{Pending, Ready},
    scheduler,
    snapshot_flight::{self, Recording},
    transaction::Table,
};
use super::*;
use gpu_buffer::MappingBuffer;
use scarlett_shader::emit::{ROOT_CBV_SPACE, bindless_mapping_probe};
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
fn native_emitter_mapping_abi() {
    let host = crate::host::host().expect("native host required");
    let d = &host.device;
    let a = ready(host, [1., 0., 0., 1.]);
    let b = ready(host, [0., 1., 0., 1.]);
    let table = Table::new(d).unwrap();
    let red = unsafe { table.replace(&a) }.unwrap();
    let green = unsafe { table.replace(&b) }.unwrap();
    let mapping = Mapping::new();
    let first = mapping
        .replace(
            0,
            37,
            Some(Entry {
                main: red.clone(),
                twin: Some(green.clone()),
            }),
        )
        .unwrap();
    let old = mapping
        .replace(
            first.epoch,
            38,
            Some(Entry {
                main: green.clone(),
                twin: None,
            }),
        )
        .unwrap();
    let current = mapping
        .replace(
            old.epoch,
            37,
            Some(Entry {
                main: green.clone(),
                twin: Some(red.clone()),
            }),
        )
        .unwrap();
    let code = bindless_mapping_probe();
    let params = [
        MappingBuffer::root_parameter(),
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
        },
    ];
    let (root, _) = crate::pipeline::host::root_signature(d, &params, &[], true).unwrap();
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
        (
            old,
            [
                [[1., 0., 0., 1.], [0., 1., 0., 1.]],
                [[0., 1., 0., 1.], [0.; 4]],
                [[0.; 4]; 2],
                [[0.; 4]; 2],
            ],
        ),
        (
            current,
            [
                [[0., 1., 0., 1.], [1., 0., 0., 1.]],
                [[0., 1., 0., 1.], [0.; 4]],
                [[0.; 4]; 2],
                [[0.; 4]; 2],
            ],
        ),
    ] {
        let upload = MappingBuffer::new(host, snap).unwrap();
        let weak = Arc::downgrade(&upload);
        let (output, data) = host.shared_buffer(256).unwrap();
        let mut r = Recording::new(d).unwrap();
        r.keep(&output).unwrap();
        r.keep(&root).unwrap();
        r.keep(&pso).unwrap();
        unsafe {
            r.list().SetComputeRootSignature(&root);
            r.bind_mapping_buffer(&upload, 0).unwrap();
            let l = r.list();
            l.SetPipelineState(&pso);
            l.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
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
        drop(upload);
        snapshot_flight::pump();
        assert!(weak.upgrade().is_some());
        assert!(!ticket.complete());
        drop(gate);
        let start = std::time::Instant::now();
        while !ticket.complete() {
            if start.elapsed() > std::time::Duration::from_secs(10) {
                std::process::abort();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        snapshot_flight::pump();
        assert!(weak.upgrade().is_none());
        assert_eq!(
            unsafe { std::ptr::read_unaligned(data.cast::<[[[f32; 4]; 2]; 4]>()) },
            expected
        );
    }
    eprintln!(
        "RT_ALIAS_EMITTER_ABI_PASS: actual emitter DXIL, 4 nonuniform lanes, main/twin, missing/out-of-range null, immutable upload retired by fence"
    );
}
