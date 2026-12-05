//! Explicit native acceptance of the full guest namespace and GPU lifetime.
use super::*;
use std::cell::Cell;
use std::sync::Arc;
use windows::core::Interface;

/// A texture UAV belongs to neither of the ordinary buffer/texture sweep
/// queues. Its failed publication must therefore be retried from the failed
/// guest set, even when write-watch has already consumed its guest bytes.
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_guest_heap_retry_recovers_after_snapshot_retirement() {
    use crate::descriptor::{HEAP_IIDS, HeapDesc, Placement};
    use crate::object::{S_OK, This, slot};
    let _turn = crate::indirect::tests::warp_turn();
    let native = host().expect("native descriptor retry acceptance requires a D3D12 device");
    let mut host_heap = HostHeap::new(false, 3).expect("native retry heap");
    // Restrict only this fixture's resident allocator. The real physical
    // heap, null slot, descriptor writers and map uploads are unchanged.
    host_heap.residency = Some(Mutex::new(
        GuestResidency::new(3, 2, host_heap.null_slot).unwrap(),
    ));
    let host_heap = Arc::new(host_heap);
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let desc = Extended(
        HeapDesc {
            kind: 0,
            count: 3,
            flags: 1,
            nodes: 1,
        },
        Placement {
            address: 0,
            size: 0,
        },
    );
    let mut title: This = std::ptr::null();
    assert_eq!(
        crate::descriptor::create_heap(std::ptr::null(), &desc.0, &HEAP_IIDS[0], &mut title),
        S_OK
    );
    struct TitleHeap(This);
    impl Drop for TitleHeap {
        fn drop(&mut self) {
            slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
        }
    }
    let _title = TitleHeap(title);
    let guest = crate::descriptor::heap(title);
    assert!(guest.host.set(Some(Arc::clone(&host_heap))).is_ok());
    let handle = |index| guest.handle(index).expect("guest record in fixture");
    // Explicit null texture UAVs still require real native descriptors of
    // the correct class. They do not enqueue a buffer or texture refresh.
    let view = || View::Unordered(0, 0, Some([28, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    let write = |index| crate::descriptor::record(handle(index), view());
    let clear = |index| {
        // SAFETY: this live guest heap owns three 32-byte records.
        unsafe { (handle(index) as *mut [u32; 3]).write_unaligned([0; 3]) };
        host_heap.mirror(index, handle(index), false);
    };
    write(0);
    let first = host_heap
        .guest_mapping()
        .expect("first pinned descriptor version");
    clear(0);
    write(1);
    let second = host_heap
        .guest_mapping()
        .expect("second pinned descriptor version");
    clear(1);
    write(2);
    assert_eq!(host_heap.failed_guest_indices(), vec![2]);
    assert!(!host_heap.made(2));
    assert!(host_heap.buffer_slots().is_empty());
    assert!(host_heap.texture_slots_all_due(u64::MAX).is_empty());
    let degraded = host_heap
        .guest_mapping()
        .expect("failed guest descriptor is represented by a null mapping");
    assert!(
        host_heap.kept_guest(2).is_none(),
        "failed guest must not expose the stale native descriptor"
    );
    let unchanged = crate::descriptor::record_at(handle(2)).unwrap();
    let list = native.new_list().expect("retry recording");
    host_heap.retry_failed_guests(guest, &list);
    assert_eq!(
        host_heap.failed_guest_indices(),
        vec![2],
        "retry must not forget a still-exhausted descriptor"
    );
    assert!(
        Arc::ptr_eq(&degraded, &host_heap.guest_mapping().unwrap()),
        "repeated exhaustion keeps the already-safe null mapping"
    );
    drop(first);
    host_heap.retry_failed_guests(guest, &list);
    assert!(host_heap.failed_guest_indices().is_empty());
    assert!(
        host_heap.made(2),
        "the unchanged UAV record must be materialized after retirement"
    );
    assert_eq!(crate::descriptor::record_at(handle(2)), Some(unchanged));
    let recovered = host_heap
        .guest_mapping()
        .expect("binding recovers without another guest write");
    host_heap.retry_failed_guests(guest, &list);
    assert!(
        Arc::ptr_eq(&recovered, &host_heap.guest_mapping().unwrap()),
        "an empty retry set preserves the cached map"
    );

    // A native writer can fail while made/quick still carry the current
    // record key (for example a texture remake). Recovery must bypass both
    // caches, publish a fresh descriptor and advance the mapping epoch.
    drop(second);
    assert!(!host_heap.publish_guest(2, 0, |_| None));
    assert!(host_heap.made(2));
    let degraded_again = host_heap
        .guest_mapping()
        .expect("failed rewrite must fall back to a safe null mapping");
    assert!(host_heap.kept_guest(2).is_none());
    drop(degraded_again);
    host_heap.retry_failed_guests(guest, &list);
    assert!(host_heap.failed_guest_indices().is_empty());
    let remade = host_heap
        .guest_mapping()
        .expect("same-key failure is really republished");
    assert!(remade.epoch > recovered.epoch);
    assert_ne!(remade.gpu, recovered.gpu);
    assert_eq!(crate::descriptor::record_at(handle(2)), Some(unchanged));

    // Reproduce exhaustion while rewriting an already-resident guest slot.
    // The failed update must invalidate only the current map; both older GPU
    // snapshots keep their leases until they are explicitly retired.
    drop(recovered);
    write(0);
    assert!(host_heap.mirror(0, handle(0), false).is_some());
    let pinned_pair = host_heap
        .guest_mapping()
        .expect("both resident descriptors are represented");
    assert!(!host_heap.publish_guest(2, 0, |_| Some(None)));
    assert!(host_heap.made(2));
    assert_eq!(host_heap.failed_guest_indices(), vec![2]);
    assert!(host_heap.kept_guest(2).is_none());
    let null_fallback = host_heap
        .guest_mapping()
        .expect("failed rewrite must preserve a usable null-mapped heap");
    assert!(host_heap.kept_guest(2).is_none());
    let degraded_epoch = null_fallback.epoch;
    drop(null_fallback);
    drop(remade);
    drop(pinned_pair);
    host_heap.retry_failed_guests(guest, &list);
    assert!(host_heap.failed_guest_indices().is_empty());
    let recovered_after_pressure = host_heap
        .guest_mapping()
        .expect("retired snapshots return a slot for the pending rewrite");
    assert!(recovered_after_pressure.epoch > degraded_epoch);
    drop(recovered_after_pressure);

    unsafe { native.device.GetDeviceRemovedReason() }
        .expect("native retry leaves the device valid");
    eprintln!(
        "GUEST_HEAP_RETRY_PASS: unchanged_texture_uav=true exhaustion_retirement_recovery=true same_key_republication=true"
    );
}

#[test]
#[ignore = "explicit native hardware acceptance"]
fn completed_recording_releases_only_its_guest_mappings() {
    let _turn = crate::indirect::tests::warp_turn();
    let host = host().expect("native D3D12 device");
    let mut heap = HostHeap::new(false, 3).unwrap();
    heap.residency = Some(Mutex::new(
        GuestResidency::new(3, 2, heap.null_slot).unwrap(),
    ));
    let mut finished = host.new_list().unwrap();
    let replayable = host.new_list().unwrap();
    let publish = |index| {
        assert!(heap.publish_guest(index, 0, |physical| {
            heap.make_null(physical);
            Some(None)
        }));
        heap.guest_mapping().unwrap()
    };
    let one = publish(0);
    finished.keep_guest_mapping(&one);
    let first = Arc::downgrade(&one);
    drop(one);
    heap.clear_guest(0);
    let two = publish(1);
    replayable.keep_guest_mapping(&two);
    let second = Arc::downgrade(&two);
    drop(two);
    heap.clear_guest(1);
    assert!(!heap.publish_guest(2, 0, |_| Some(None)));
    // Neither test list was submitted. Model only the fence-completed
    // detached list; a separate, replayable recording still owns its map.
    finished.close();
    finished.release_completed_guest_mappings();
    assert!(first.upgrade().is_none());
    assert!(second.upgrade().is_some());
    let _restored = publish(2);
    assert!(heap.failed_guest_indices().is_empty());
    assert!(second.upgrade().is_some());
    replayable.close();
    replayable.reset();
    assert!(second.upgrade().is_none());
}

fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, code: &[u8]) -> ID3D12PipelineState {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: the root signature and shader bytes stay live for creation.
    let result = unsafe { device.CreateComputePipelineState(&desc) };
    unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
    result.expect("native acceptance compute pipeline")
}

fn complete(device: &ID3D12Device, fence: &ID3D12Fence, target: u64) {
    let began = std::time::Instant::now();
    loop {
        // SAFETY: a live native fence, queried without mutating resources.
        let value = unsafe { fence.GetCompletedValue() };
        if value == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
            eprintln!(
                "native descriptor acceptance fence failed: completed={value}, target={target}"
            );
            // This isolated acceptance process must not release GPU-visible
            // resources while a hung queue might still be reading them.
            std::process::abort();
        }
        if value >= target {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    unsafe { device.GetDeviceRemovedReason() }
        .expect("device remains valid after descriptor reads");
}

/// Optional app-local SDK selection for this isolated acceptance process.
/// Uses the documented device-factory API; never installs or changes an OS
/// component. A missing runtime/debug prerequisite fails the requested gate.
fn test_sdk_factory() -> Option<ID3D12DeviceFactory> {
    let mut directory = std::env::var("SCARLETT_TEST_D3D12_SDK_DIR").ok()?;
    if !directory.ends_with('\\') {
        directory.push('\\');
    }
    let version: u32 = std::env::var("SCARLETT_TEST_D3D12_SDK_VERSION")
        .expect("explicit test SDK version")
        .parse()
        .expect("numeric test SDK version");
    let path = std::ffi::CString::new(directory).expect("SDK path without NUL");
    // Keep the original strict debug-layer acceptance by default. An
    // explicit opt-out lets the same SDK be tested on a machine without
    // the matching graphics-tools component; it is not debug validation.
    let debug_enabled = std::env::var_os("SCARLETT_D3D12_DEBUG").is_none_or(|value| value != "0");
    // SAFETY: this test calls the factory before creating any D3D12 device;
    // the configured directory contains a matching installed SDK DLL pair.
    let factory = unsafe {
        let mut config: Option<ID3D12SDKConfiguration1> = None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config)
            .expect("SDK configuration API");
        let factory: ID3D12DeviceFactory = config
            .unwrap()
            .CreateDeviceFactory(version, windows::core::PCSTR(path.as_ptr().cast()))
            .expect("app-local test SDK device factory");
        if debug_enabled {
            let debug: ID3D12Debug1 = factory
                .GetConfigurationInterface(&CLSID_D3D12Debug)
                .expect("requested app-local SDK debug layer");
            debug.EnableDebugLayer();
            debug.SetEnableGPUBasedValidation(true);
        }
        factory
            .ApplyToGlobalState()
            .expect("test-only SDK global state");
        factory
    };
    eprintln!(
        "GUEST_HEAP_TEST_SDK: version={version} debug_layer={debug_enabled} gpu_validation={debug_enabled}"
    );
    Some(factory)
}

fn assert_no_debug_errors(info: &ID3D12InfoQueue, phase: &str) {
    let mut errors = Vec::new();
    let mut warnings = 0;
    // SAFETY: each aligned buffer has the size reported by the native
    // queue. Message description pointers remain valid while it is held.
    unsafe {
        for index in 0..info.GetNumStoredMessages() {
            let mut size = 0;
            info.GetMessage(index, None, &mut size)
                .expect("debug message size");
            assert!(size >= std::mem::size_of::<D3D12_MESSAGE>());
            let mut bytes = vec![0u64; size.div_ceil(8)];
            let message = bytes.as_mut_ptr().cast::<D3D12_MESSAGE>();
            info.GetMessage(index, Some(message), &mut size)
                .expect("debug message contents");
            let message = &*message;
            if message.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                let description =
                    std::slice::from_raw_parts(message.pDescription, message.DescriptionByteLength);
                errors.push(format!(
                    "{}: {}",
                    message.ID.0,
                    String::from_utf8_lossy(description).trim_end_matches('\0')
                ));
            } else if message.Severity == D3D12_MESSAGE_SEVERITY_WARNING {
                warnings += 1;
            }
        }
        info.ClearStoredMessages();
    }
    assert!(
        errors.is_empty(),
        "D3D12 errors during {phase}: {errors:#?}"
    );
    eprintln!("GUEST_HEAP_DEBUG: phase={phase} errors=0 warnings={warnings}");
}

#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_nvidia_guest_heap_cow_snapshots_bounds_and_fence_retirement() {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory4,
    };
    const GUESTS: u32 = 1_245_184;
    const LAST: u32 = GUESTS - 1;
    const NATIVE: u32 = 1_000_000;
    const NULL: u32 = NATIVE - 1;
    const A: u32 = 0x1357_9bdf;
    const B: u32 = 0x2468_ace0;

    let _turn = crate::indirect::tests::warp_turn();
    let _sdk = test_sdk_factory();
    let host = host().expect("NVIDIA hardware is required; this acceptance test must not skip");
    let device = &host.device;
    // Verify the actual adapter, rather than inferring it from a setting.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).unwrap();
        let description = adapter.GetDesc1().unwrap();
        let length = description
            .Description
            .iter()
            .position(|&word| word == 0)
            .unwrap_or(description.Description.len());
        let name = String::from_utf16_lossy(&description.Description[..length]);
        eprintln!(
            "GUEST_HEAP_ADAPTER: description={name:?} vendor_id={:#06x} device_id={:#06x}",
            description.VendorId, description.DeviceId
        );
        assert_eq!(
            description.VendorId, 0x10de,
            "this acceptance fixture requires the NVIDIA adapter"
        );
        assert_eq!(description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    }
    // Capability detection intentionally probes unsupported larger heaps.
    // Isolate those expected API refusals before checking the real fixture.
    probe_view_limit();
    let info = device.cast::<ID3D12InfoQueue>().ok();
    if std::env::var_os("SCARLETT_D3D12_DEBUG").is_some_and(|value| value == "1") {
        assert!(info.is_some(), "requested D3D12 debug layer is unavailable");
    }
    if let Some(info) = &info {
        unsafe { info.ClearStoredMessages() };
    }
    let heap = Arc::new(HostHeap::new(false, GUESTS).expect("full guest descriptor heap"));
    assert!(heap.is_virtualized());
    assert_eq!(heap.count(), GUESTS);
    assert_eq!(heap.physical_size, NATIVE);
    assert_eq!(heap.null_slot, NULL);
    assert_eq!(heap.raw, 0);
    assert_eq!(
        heap.null_bank_start,
        NATIVE - scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT
    );
    assert_eq!(
        heap.dynamic_base.checked_add(heap.dynamic),
        Some(heap.null_bank_start)
    );
    assert_eq!(unsafe { heap.heap.GetDesc() }.NumDescriptors, NATIVE);

    // Native address formation validates the actual heap, including the end
    // of a bulk copy. Null is readable/initializable but never writable.
    assert!(heap.cpu_range(0, NATIVE).is_some());
    assert!(heap.cpu_range(NULL, 1).is_some());
    assert!(heap.cpu_range(NULL, 2).is_none());
    assert!(heap.cpu_range(1, u32::MAX).is_none());
    assert!(heap.at(NULL).is_none());
    assert!(heap.gpu_handle(NULL).is_some());
    for physical in heap.null_bank_start..=NULL {
        assert!(heap.at(physical).is_none(), "every typed null is immutable");
        assert!(heap.cpu(physical).is_some() && heap.gpu_handle(physical).is_some());
    }
    for physical in [NATIVE, LAST, GUESTS, u32::MAX] {
        assert!(heap.cpu(physical).is_none());
        assert!(heap.at(physical).is_none());
        assert!(heap.gpu_handle(physical).is_none());
    }
    for guest in [GUESTS, u32::MAX] {
        let called = Cell::new(false);
        assert!(!heap.publish_guest(guest, 0, |_| {
            called.set(true);
            Some(None)
        }));
        assert!(
            !called.get(),
            "invalid guest must not reach a native descriptor writer"
        );
    }

    let (a, a_data) = host.upload_buffer(256).expect("first native source");
    let (b, b_data) = host.upload_buffer(256).expect("second native source");
    // SAFETY: the two CPU mappings cover 256 bytes and are not submitted yet.
    unsafe {
        a_data.cast::<u32>().write(A);
        b_data.cast::<u32>().write(B);
    }
    let publish = |guest: u32, resource: &ID3D12Resource| {
        let physical = Cell::new(u32::MAX);
        assert!(heap.publish_guest(guest, 1, |slot| {
            physical.set(slot);
            heap.raw_at(slot, resource, 0, 4);
            Some(Some(resource.clone()))
        }));
        assert!(physical.get() < heap.dynamic_base);
        physical.get()
    };
    let physical_a = publish(LAST, &a);
    let mapping_a = heap.guest_mapping().expect("first immutable GPU mapping");
    assert!(
        Arc::ptr_eq(&mapping_a, &heap.guest_mapping().unwrap()),
        "unchanged epoch reuses its upload"
    );
    let weak_a = Arc::downgrade(&mapping_a);
    let canary = heap
        .dynamic(1)
        .expect("one isolated dynamic canary descriptor");
    assert!(canary >= heap.dynamic_base && canary < heap.null_bank_start);
    heap.raw_at(canary, &a, 0, 4);

    let root_parameter = |kind, register| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: scarlett_shader::emit::ROOT_CBV_SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
    };
    let (probe_root, _) = crate::pipeline::host::root_signature(
        device,
        &[
            root_parameter(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_parameter(
                D3D12_ROOT_PARAMETER_TYPE_SRV,
                u32::from(scarlett_shader::emit::GUEST_VIEW_MAPPING_SLOT),
            ),
        ],
        &[],
        true,
    )
    .expect("mapping probe root signature");
    let mut probe_code = scarlett_shader::emit::guest_view_mapping_probe(NULL);
    let mut null_code = scarlett_shader::emit::guest_view_null_probe(NULL);
    if let Ok(mut validator) = scarlett_shader::emit::validator::Validator::load(
        scarlett_shader::emit::validator::Validator::default_path().as_deref(),
    ) {
        validator
            .validate(&mut probe_code)
            .expect("mapping probe DXIL validation");
        validator
            .validate(&mut null_code)
            .expect("typed-null probe DXIL validation");
    }
    let probe_pipeline = pipeline(device, &probe_root, &probe_code);
    let null_pipeline = pipeline(device, &probe_root, &null_code);

    const READ: &str = r#"
ByteAddressBuffer value : register(t0);
ByteAddressBuffer canary : register(t1);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    result.Store(32, value.Load(0));
    result.Store(36, canary.Load(0));
}
"#;
    let read_code =
        crate::host::compile(READ, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("descriptor-content shader");
    let read_root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, &read_code) }.unwrap();
    let read_pipeline = pipeline(device, &read_root, &read_code);

    let record = |mapping: &Arc<GuestMapping>, physical: u32| {
        let list = host.new_list().expect("native command list");
        let (output, data) = host.shared_buffer(256).expect("mapped GPU output");
        list.keep_descriptor_heap(&heap);
        let references = Arc::strong_count(mapping);
        for _ in 0..32 {
            list.keep_guest_mapping(mapping);
        }
        assert_eq!(
            Arc::strong_count(mapping),
            references + 1,
            "one pin per mapping epoch per recording"
        );
        list.keep(&output);
        list.keep(&probe_root);
        list.keep(&probe_pipeline);
        list.keep(&null_pipeline);
        list.keep(&read_root);
        list.keep(&read_pipeline);
        // SAFETY: all descriptors are bounded and their versions/resources
        // remain retained by this recording through its completion/reset.
        unsafe {
            std::ptr::write_bytes(data, 0xee, 96);
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.ResourceBarrier(&[crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&probe_root);
            list.list.SetPipelineState(&probe_pipeline);
            list.list
                .SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
            list.list.SetComputeRootShaderResourceView(1, mapping.gpu);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[
                crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            list.list.SetComputeRootSignature(&read_root);
            list.list.SetPipelineState(&read_pipeline);
            list.list
                .SetComputeRootDescriptorTable(0, heap.gpu_handle(physical).unwrap());
            list.list
                .SetComputeRootDescriptorTable(1, heap.gpu_handle(canary).unwrap());
            list.list
                .SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[
                crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                crate::host::transition(
                    &output,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            list.list.SetComputeRootSignature(&probe_root);
            list.list.SetPipelineState(&null_pipeline);
            list.list
                .SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress() + 64);
            list.list.SetComputeRootShaderResourceView(1, mapping.gpu);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        list.close();
        (list, output, data)
    };
    // Record A first, then replace the last guest descriptor before either
    // command list executes. In-place descriptor or map writes fail this.
    let (list_a, output_a, data_a) = record(&mapping_a, physical_a);
    let physical_b = publish(LAST, &b);
    assert_ne!(physical_a, physical_b);
    let mapping_b = heap
        .guest_mapping()
        .expect("replacement immutable GPU mapping");
    assert_ne!(
        mapping_a.gpu, mapping_b.gpu,
        "old upload must not be overwritten"
    );
    assert!(mapping_b.epoch > mapping_a.epoch);
    let weak_b = Arc::downgrade(&mapping_b);
    assert_eq!(heap.kept_guest(LAST).unwrap().as_raw(), b.as_raw());
    assert_eq!(heap.kept_in(physical_a).unwrap().as_raw(), a.as_raw());
    let (list_b, output_b, data_b) = record(&mapping_b, physical_b);

    // Invalid native writes must leave both old versions and the dynamic
    // canary untouched. The test subsequently reads all three on the GPU.
    for physical in (heap.null_bank_start..=NULL).chain([NATIVE, LAST, u32::MAX]) {
        heap.raw_at(physical, &b, 0, 4);
        heap.make_null(physical);
    }
    heap.clear_guest(LAST);
    assert!(heap.kept_guest(LAST).is_none());
    drop((mapping_a, mapping_b));
    assert!(weak_a.upgrade().is_some() && weak_b.upgrade().is_some());
    let physical_c = publish(0, &b);
    assert!(
        ![physical_a, physical_b, canary, NULL].contains(&physical_c),
        "recorded snapshots still pin both old physical slots"
    );
    if let Some(info) = &info {
        assert_no_debug_errors(info, "heap_creation_and_recording");
    }

    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let completed: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    struct Gate(ID3D12Fence);
    impl Drop for Gate {
        fn drop(&mut self) {
            if unsafe { self.0.Signal(1) }.is_err() {
                std::process::abort();
            }
        }
    }
    let gate = Gate(unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap());
    let native_a: ID3D12CommandList = list_a.list.cast().unwrap();
    let native_b: ID3D12CommandList = list_b.list.cast().unwrap();
    unsafe {
        queue.Wait(&gate.0, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(native_a.clone()), Some(native_b)]);
        queue.Signal(&completed, 1).unwrap();
        assert_eq!(
            completed.GetCompletedValue(),
            0,
            "GPU work is deliberately still in flight"
        );
    }
    assert!(weak_a.upgrade().is_some() && weak_b.upgrade().is_some());
    drop(gate);
    complete(device, &completed, 1);
    let expected_a = [NULL, NULL, NULL, NULL, physical_a, NULL, NULL, NULL, A, A];
    let expected_b = [NULL, NULL, NULL, NULL, physical_b, NULL, NULL, NULL, B, A];
    // SAFETY: the actual queue fence completed before either CPU read.
    assert_eq!(
        unsafe { data_a.cast::<[u32; 10]>().read_unaligned() },
        expected_a
    );
    assert_eq!(
        unsafe { data_b.cast::<[u32; 10]>().read_unaligned() },
        expected_b
    );
    let expected_nulls = [NULL, 0, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        unsafe { data_a.add(64).cast::<[u32; 8]>().read_unaligned() },
        expected_nulls
    );
    assert_eq!(
        unsafe { data_b.add(64).cast::<[u32; 8]>().read_unaligned() },
        expected_nulls
    );

    // Completed recordings remain replayable until reset; completion alone
    // must not discard their snapshot or make their descriptor reusable.
    unsafe {
        queue.ExecuteCommandLists(&[Some(native_a)]);
        queue.Signal(&completed, 2).unwrap();
    }
    complete(device, &completed, 2);
    assert_eq!(
        unsafe { data_a.cast::<[u32; 10]>().read_unaligned() },
        expected_a
    );
    assert_eq!(
        unsafe { data_a.add(64).cast::<[u32; 8]>().read_unaligned() },
        expected_nulls
    );
    assert!(weak_a.upgrade().is_some() && weak_b.upgrade().is_some());
    list_a.reset();
    assert!(
        weak_a.upgrade().is_none(),
        "completed/reset recording releases its old map"
    );
    assert!(weak_b.upgrade().is_some());
    list_b.reset();
    assert!(weak_b.upgrade().is_none());
    let recycled = publish(1, &a);
    assert!(
        [physical_a, physical_b].contains(&recycled),
        "old slots become reusable only after both fence completion and reset"
    );
    list_a.close();
    list_b.close();
    heap.release(heap.id(), canary, 1);
    unsafe { device.GetDeviceRemovedReason() }.unwrap();
    if let Some(info) = &info {
        assert_no_debug_errors(info, "gpu_execution_replay_and_reset");
    }
    eprintln!(
        "GUEST_HEAP_NATIVE_PASS: guest_count={GUESTS} physical_count={NATIVE} last_guest={LAST} versions={physical_a},{physical_b} recycled={recycled} immutable_maps=true old_descriptor_preserved=true bounds=true typed_null_reads=true typed_null_writes_discarded=true null_bank_slots={} resident_capacity={} in_flight_pins=true replay=true fence_reset_retirement=true debug_layer={}",
        scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT,
        heap.dynamic_base,
        info.is_some()
    );
    drop((output_a, output_b));
}
