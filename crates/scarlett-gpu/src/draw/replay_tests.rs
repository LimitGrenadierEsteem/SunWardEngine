use super::*;

/// Real descriptor reads across two separately completed submissions.
/// Resetting the prefix deliberately returns its scratch to the pool;
/// a third list must reacquire that exact allocation and overwrite it.
/// The old table remains live, while replay must rebuild the suffix's
/// mixed CBV/SRV table and capture its own constants at submission.
#[test]
#[ignore = "fresh WARP process; explicit scratch pool/slot holds and synchronous test settings"]
fn warp_replay_rebuilds_constant_tables_after_scratch_reuse() {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory4,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };

    let _turn = crate::indirect::tests::warp_turn();
    assert!(
        crate::host::made_host().is_none(),
        "one ignored test in a fresh process"
    );
    for (name, value) in [
        ("SCARLETT_D3D12_WARP", "1"),
        ("SCARLETT_SCRATCH_POOL", "1"),
        ("SCARLETT_SLOT_HOLDS", "1"),
        ("SCARLETT_RELAY", "0"),
        ("SCARLETT_CARD_STEPS", "0"),
        ("SCARLETT_WINDOW_KB", "4096"),
        ("SCARLETT_HEAP_SYNC", "0"),
        ("SCARLETT_GPU_PROFILE", "0"),
        ("SCARLETT_CARD_SPANS", "0"),
        ("SCARLETT_INPLACE", "0"),
        ("SCARLETT_CARD_BUFFERS", "0"),
    ] {
        assert_eq!(std::env::var(name).as_deref(), Ok(value), "{name}");
    }
    let host = crate::host::host().expect("a WARP device is required");
    // SAFETY: queries of the live host device's adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .unwrap();
        assert_ne!(
            adapter.GetDesc1().unwrap().Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32,
            0
        );
    }

    const LEN: usize = 64 << 10;
    const BEFORE: u32 = 0x51a7_c0de;
    const AFTER: u32 = 0x7654_3210;
    const POISON: u32 = 0xbadc_0ffe;
    const ORDINARY: u32 = 0x2345_6789;
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    // The fresh test process retains these title bytes and its small
    // title heap until exit, after all native submissions complete.
    let memory = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            LEN,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        )
    }
    .cast::<u8>();
    assert!(!memory.is_null());
    let constants = memory as u64;
    let ordinary = constants + 4096;
    unsafe {
        memory.cast::<u32>().write(BEFORE);
        (ordinary as *mut u32).write(ORDINARY);
    }
    crate::shadow::register(0xcbc1, constants, LEN as u64);

    // HeapDesc is four u32s, followed by the supported Placement pair;
    // its fields are private to descriptor.rs, so use that exact ABI.
    #[repr(C)]
    struct HeapInput {
        desc: [u32; 4],
        placement: [u64; 2],
    }
    let input = HeapInput {
        desc: [0, 4, 1, 0],
        placement: [0, 0],
    };
    let iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    let mut title = std::ptr::null();
    assert_eq!(
        crate::descriptor::create_heap(
            std::ptr::null(),
            (&raw const input.desc).cast(),
            &iid,
            &mut title
        ),
        crate::object::S_OK
    );
    assert!(!title.is_null());
    let heap = crate::descriptor::heap(title);
    let cbv = [constants as u32, (constants >> 32) as u32, 256, 0];
    crate::descriptor::create_cbv(std::ptr::null(), &cbv, heap.handle(0).unwrap());
    // A raw SRV of real title memory, once in the mixed table and once
    // in an ordinary table which does not need dynamic snapshot slots.
    let resource = [1, 0, 0, 0, LEN as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
    let mut view = [0u32; 16];
    view[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 1, 0, 1, 0]);
    view[10] = ordinary as u32;
    view[11] = (ordinary >> 32) as u32;
    crate::descriptor::create_placed_srv(
        std::ptr::null(),
        &resource,
        &view,
        heap.handle(1).unwrap(),
    );
    crate::descriptor::create_placed_srv(
        std::ptr::null(),
        &resource,
        &view,
        heap.handle(2).unwrap(),
    );
    let native = heap.host().expect("the fixture's native view heap");

    let used = |slot, dword, kind| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: dword,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    };
    let plan = TablePlan::new(
        &[
            used(0, 0, ResourceType::Cbv),
            used(0, 8, ResourceType::Srv),
            used(1, 0, ResourceType::Srv),
        ],
        &[],
    );
    let mut state = State::default();
    state.set_heaps(&[title]);
    state.set_table(true, 0, heap.handle(0).unwrap());
    state.set_table(true, 1, heap.handle(2).unwrap());
    let table_index = |made: &Few<(u8, u32), 16>| {
        let byte = made
            .iter()
            .find(|(slot, _)| *slot == 0)
            .expect("mixed table")
            .1;
        assert_ne!(byte, u32::MAX, "dynamic descriptor allocation failed");
        assert_eq!(byte % 32, 0);
        byte / 32
    };

    const SOURCE: &str = r#"
cbuffer C : register(b0) { uint value; };
ByteAddressBuffer mixed : register(t0);
ByteAddressBuffer ordinary : register(t1);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(CBV(b0), SRV(t0)), DescriptorTable(SRV(t1)), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
result.Store(0, value);
result.Store(4, mixed.Load(0));
result.Store(8, ordinary.Load(0));
}
"#;
    let code = crate::host::compile(
        SOURCE,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .unwrap();
    let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code) }.unwrap();
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let made = unsafe {
        host.device
            .CreateComputePipelineState::<ID3D12PipelineState>(&desc)
    };
    // SAFETY: release only the extra reference placed in the descriptor.
    unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pipeline = made.unwrap();
    let record = |list: &HostList, mixed: u32, direct: u32| {
        let (output, data) = host.shared_buffer(256).expect("mapped native output");
        list.keep(&output);
        list.keep(&native.heap);
        list.keep(&root);
        list.keep(&pipeline);
        // SAFETY: open recording, allocated descriptors and retained
        // resources. Output transitions are explicit in both directions.
        unsafe {
            std::ptr::write_bytes(data, 0xee, 12);
            list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pipeline);
            list.list
                .SetComputeRootDescriptorTable(0, native.gpu_handle(mixed).unwrap());
            list.list
                .SetComputeRootDescriptorTable(1, native.gpu_handle(direct).unwrap());
            list.list
                .SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
            list.list.ResourceBarrier(&[crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        (output, data)
    };
    let completed = |list: &HostList, data: *mut u8| {
        list.close();
        // execute() takes the production synchronous path and verifies
        // its submission fence/device status before returning.
        host.execute(&[list]);
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        // SAFETY: the checked native completion above precedes this read.
        unsafe { std::ptr::read_unaligned(data.cast::<[u32; 3]>()) }
    };

    let prefix = host.new_list().unwrap();
    let (old_buffer, first_gpu, _) = prefix.scratch_held(256).unwrap();
    let old_base = unsafe { old_buffer.GetGPUVirtualAddress() };
    let old_bytes = unsafe { old_buffer.GetDesc().Width };
    assert_eq!(
        first_gpu, old_base,
        "fixture must start at its first scratch byte"
    );
    let first = table_index(&state.tables(&prefix, &plan, true));
    assert_eq!(
        table_index(&state.tables(&prefix, &plan, true)),
        first,
        "within-part cache reuse remains"
    );
    let direct = state.user_value(true, 1, RootType::Table, 0) / 32;
    assert_eq!(direct, 2);
    let owned_before = state.dynamic.clone();
    assert_eq!(
        owned_before.len(),
        1,
        "only the mixed table needs a snapshot"
    );
    assert_eq!(
        prefix.scratch_kept(),
        old_bytes,
        "all prefix constants must lie in the one retained chunk"
    );
    let (before_output, before_data) = record(&prefix, first, direct);

    // As with a recorded guest cut, the suffix is recorded before the
    // prefix executes. It is submitted separately after the value wait.
    let suffix = host.new_list().unwrap();
    state.replay(&suffix);
    assert_eq!(
        state.dynamic, owned_before,
        "replay must retain prior descriptor ownership"
    );
    let second = table_index(&state.tables(&suffix, &plan, true));
    assert_eq!(table_index(&state.tables(&suffix, &plan, true)), second);
    assert!(
        state.dynamic.starts_with(&owned_before),
        "old slots remain allocated for earlier commands"
    );
    let (after_output, after_data) = record(&suffix, second, direct);
    let before_values = completed(&prefix, before_data);
    assert_eq!(before_values, [BEFORE, ORDINARY, ORDINARY]);

    // Returning the finished prefix's scratch is safe for its commands,
    // but a cached suffix CBV must not continue reading those bytes.
    prefix.reset();
    let recycler = host.new_list().unwrap();
    let (reused, reused_gpu, reused_data) = recycler.scratch_held(old_bytes).unwrap();
    assert_eq!(
        reused_gpu, old_base,
        "the exact old scratch range must be reused"
    );
    assert_eq!(
        reused.as_raw(),
        old_buffer.as_raw(),
        "COM retention does not prohibit byte reuse"
    );
    assert!(old_bytes.is_multiple_of(4));
    unsafe {
        std::slice::from_raw_parts_mut(reused_data.cast::<u32>(), old_bytes as usize / 4)
            .fill(POISON)
    };
    let (poison_output, poison_data) = record(&recycler, first, direct);
    let poison_values = completed(&recycler, poison_data);
    assert_eq!(
        poison_values,
        [POISON, ORDINARY, ORDINARY],
        "the old live descriptor must expose actual scratch reuse"
    );

    unsafe { memory.cast::<u32>().write(AFTER) };
    let after_values = completed(&suffix, after_data);
    // Without replay invalidation this reads POISON through the cached
    // prefix CBV, despite unchanged and still-live descriptor words.
    assert_eq!(
        after_values,
        [AFTER, ORDINARY, ORDINARY],
        "suffix constants must be captured by its own submission"
    );
    assert_ne!(
        second, first,
        "the old dynamic table must not be overwritten"
    );
    assert_eq!(state.dynamic.len(), owned_before.len() + 1);
    state.tables_done();
    assert!(state.dynamic.is_empty());
    eprintln!(
        "CBV replay WARP: reused=true retained_old_slots=true within_part_reuse=true before={before_values:x?} old_after_reuse={poison_values:x?} suffix={after_values:x?}"
    );
    drop((
        before_output,
        poison_output,
        after_output,
        reused,
        old_buffer,
    ));
}
