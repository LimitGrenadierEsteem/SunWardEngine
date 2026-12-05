//! Isolated native placed-RT allocator/activation acceptance fixture.
//! No title resources enter this allocator. Production remains committed.
use super::allocator::{self, RtHeap};
use super::registry::Timeline;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};
use windows::core::Interface;

struct Pass {
    _allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    _rtv: ID3D12DescriptorHeap,
    readback: ID3D12Resource,
}
impl Pass {
    fn record(
        device: &ID3D12Device,
        before: Option<&ID3D12Resource>,
        target: &ID3D12Resource,
        colour: [f32; 4],
    ) -> Self {
        // SAFETY: isolated direct list, one RTV, and live resources.
        unsafe {
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let rtv: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let handle = rtv.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(Some(target), None, handle);
            let mut readback: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        CreationNodeMask: 1,
                        VisibleNodeMask: 1,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
            let readback = readback.unwrap();
            allocator::activate(&list, before, target, handle, &colour);
            list.ResourceBarrier(&[crate::host::transition(
                target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.Close().unwrap();
            Self {
                _allocator: allocator,
                list,
                _rtv: rtv,
                readback,
            }
        }
    }
    fn send(&self, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
        // SAFETY: closed list, allocator and all resources retained by caller.
        unsafe {
            queue.ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().unwrap())]);
            if let Err(e) = queue.Signal(fence, value) {
                eprintln!("GPU test signal failed: {e}");
                // Only this explicit isolated test process; avoid releasing
                // potentially in-flight resources after a failed signal.
                std::process::abort();
            }
        }
    }
    fn verify(&self, expected: [u8; 4]) {
        let mut p = std::ptr::null_mut();
        // SAFETY: caller has confirmed the GPU fence; map is 1024 bytes.
        unsafe {
            self.readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut p),
                )
                .unwrap();
            assert!(!p.is_null());
            let bytes = std::slice::from_raw_parts(p.cast::<u8>(), 1024);
            let valid = (0..4)
                .all(|y| (0..4).all(|x| bytes[y * 256 + x * 4..y * 256 + x * 4 + 4] == expected));
            self.readback
                .Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert!(
                valid,
                "unexpected pixels after placed RT activation: {expected:?}"
            );
        }
    }
}
fn wait(device: &ID3D12Device, fence: &ID3D12Fence, expected: u64) -> u64 {
    let start = std::time::Instant::now();
    loop {
        // SAFETY: test owns live device and fence.
        let done = unsafe { fence.GetCompletedValue() };
        if done == u64::MAX
            || unsafe { device.GetDeviceRemovedReason() }.is_err()
            || start.elapsed() > std::time::Duration::from_secs(10)
        {
            eprintln!("GPU test fence failure or timeout: expected {expected}, completed {done}");
            std::process::abort();
        }
        if done >= expected {
            return done;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
#[ignore = "explicit native GPU acceptance; run in a separate process"]
fn native_placed_rt_aliasing_readback() {
    let host = crate::host::host().expect("D3D12 device required");
    let device = &host.device;
    // SAFETY: identify the actual D3D12 adapter, not merely installed GPUs.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
        let d = adapter.GetDesc1().unwrap();
        let n = d
            .Description
            .iter()
            .position(|&v| v == 0)
            .unwrap_or(d.Description.len());
        eprintln!(
            "RT_ALIAS_ADAPTER: {} vendor={:#x} device={:#x}",
            String::from_utf16_lossy(&d.Description[..n]),
            d.VendorId,
            d.DeviceId
        );
        assert_eq!(
            d.Flags & 2,
            0,
            "software adapter is not hardware acceptance"
        );
    }
    // SAFETY: independent queue and fence on the selected device.
    let (queue, fence): (ID3D12CommandQueue, ID3D12Fence) = unsafe {
        (
            device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
        )
    };
    let timeline = Timeline {
        device: 1,
        queue: 1,
        fence_epoch: 1,
    };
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
    let heap = unsafe { RtHeap::new_private(host, desc) }.unwrap();
    let (old, a) = unsafe { heap.first() }.unwrap();
    let recording = heap.registry.begin_recording(old).unwrap();
    let readback = heap.registry.begin_readback(old).unwrap();
    let first = Pass::record(device, None, &a, [1.0, 0.0, 0.0, 1.0]);
    first.send(&queue, &fence, 1);
    heap.registry.submit(old, recording, timeline, 1).unwrap();
    heap.registry
        .observe(timeline, wait(device, &fence, 1))
        .unwrap();
    first.verify([255, 0, 0, 255]);
    drop(first); // actual list/RTV/readback retired before owner seal
    heap.registry.end_recording(old, recording).unwrap();
    heap.registry.end_readback(old, readback).unwrap();
    heap.registry.seal(old).unwrap();
    heap.registry.retire_descriptors(old).unwrap();
    let (new, b) = unsafe { heap.successor(old) }.unwrap();
    let second = Pass::record(device, Some(&a), &b, [0.0, 1.0, 0.0, 1.0]);
    second.send(&queue, &fence, 2);
    heap.registry
        .activate_submitted(new, timeline, 2, true)
        .unwrap();
    let _ = wait(device, &fence, 2);
    assert!(allocator::poll_activation(device, &fence, &heap.registry, new, timeline, 2).unwrap());
    second.verify([0, 255, 0, 255]);
    drop(second);
    // Previous native resource and shared heap survived the activation fence.
    drop(a);
    drop(b);
    let fallback = unsafe { allocator::allocate_private(host, desc, false) }.unwrap();
    let allocator::PrivateAllocation::Committed { resource: c } = fallback else {
        panic!("disabled path must be committed");
    };
    assert_eq!(unsafe { c.GetDesc() }.Width, 4);
    drop(c);
    eprintln!("RT_ALIAS_COMMITTED_FALLBACK_CREATED");
    // In a diagnostics process require actual debug layer availability when requested.
    let debug = device.cast::<ID3D12InfoQueue>().is_ok();
    eprintln!("RT_ALIAS_DEBUG_LAYER: {debug}");
    if std::env::var_os("SCARLETT_D3D12_DEBUG").is_some_and(|v| v == "1") {
        assert!(debug, "requested D3D12 debug layer is unavailable");
        assert!(
            host.log_messages().is_none(),
            "D3D12 debug layer reported an error"
        );
        eprintln!("RT_ALIAS_DEBUG_ERRORS: 0");
    }
    eprintln!(
        "RT_ALIAS_NATIVE_PASS: two generations, two verified 4x4 RGBA8 readbacks, one heap of {} bytes",
        heap.layout.size
    );
}
