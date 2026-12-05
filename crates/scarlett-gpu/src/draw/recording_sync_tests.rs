//! Native regression for raw guest writes before immutable map capture.
use super::*;

const GUEST: u32 = 1_245_184;
const RAW: u32 = GUEST - 2;
const CONSTANT: u32 = GUEST - 1;

struct Memory(*mut std::ffi::c_void);
impl Memory {
    fn new(bytes: usize) -> Self {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe { VirtualAlloc(std::ptr::null(), bytes,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!memory.is_null(), "write-watched guest memory");
        Self(memory)
    }
    fn address(&self) -> u64 { self.0 as u64 }
}
impl Drop for Memory {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
    }
}

struct GuestHeap(This);
impl Drop for GuestHeap {
    fn drop(&mut self) {
        crate::object::slot::<extern "system" fn(This) -> u32>(self.0, 0x10)(self.0);
    }
}

fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, code: &[u8]) -> ID3D12PipelineState {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
        ..Default::default()
    };
    let result = unsafe { device.CreateComputePipelineState(&desc) };
    unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
    result.expect("native recording-sync compute pipeline")
}

fn raw_records(destination: u64, source: u64) {
    // Generate records outside the shader heap: no descriptor API publication
    // sees the destination. Only the raw 64-byte copy dirties its watched page.
    let mut records = [0u64; 8];
    let at = records.as_mut_ptr() as u64;
    let mut resource = [0u32; 14];
    resource[0] = 1; // buffer
    resource[4] = 64 << 10;
    let mut view = [0u32; 16];
    view[0] = 39; // R32_TYPELESS
    view[1] = 1; // buffer SRV
    view[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    view[6] = 1; // one dword
    view[8] = 1; // raw
    view[10] = source as u32;
    view[11] = (source >> 32) as u32;
    crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &view, at);
    let constant = source + 256;
    crate::descriptor::create_cbv(std::ptr::null(),
        &[constant as u32, (constant >> 32) as u32, 256, 0], at + 32);
    unsafe { std::ptr::copy_nonoverlapping(records.as_ptr().cast::<u8>(), destination as *mut u8, 64) };
}

#[test]
#[ignore = "explicit NVIDIA raw descriptor recording acceptance"]
fn native_raw_writes_refresh_high_guest_buffer_and_cbv_in_the_same_recording() {
    use windows::Win32::Graphics::Dxgi::*;
    let _turn = crate::indirect::tests::warp_turn();
    let host = crate::host::host().expect("native descriptor recording host");
    let device = &host.device;
    let adapter = unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI factory");
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).expect("actual adapter");
        adapter.GetDesc1().expect("actual adapter description")
    };
    let end = adapter.Description.iter().position(|&x| x == 0).unwrap_or(adapter.Description.len());
    eprintln!("GUEST_RECORDING_SYNC_ADAPTER: name={:?} vendor_id={:#06x} device_id={:#06x}",
        String::from_utf16_lossy(&adapter.Description[..end]), adapter.VendorId, adapter.DeviceId);
    assert_eq!(adapter.VendorId, 0x10de, "acceptance requires NVIDIA");
    assert_eq!(adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);

    let records = Memory::new(GUEST as usize * 32);
    let a = Memory::new(64 << 10);
    let b = Memory::new(64 << 10);
    const A: [u32; 2] = [0x1357_2468, 0x1122_3344];
    const B: [u32; 2] = [0xCAFE_BABE, 0x5566_7788];
    for (memory, values) in [(&a, A), (&b, B)] {
        unsafe {
            memory.0.cast::<u32>().write(values[0]);
            memory.0.cast::<u8>().add(256).cast::<u32>().write(values[1]);
        }
    }
    #[repr(C)]
    struct HeapInput { desc: [u32; 4], placement: [u64; 2] }
    let input = HeapInput { desc: [0, GUEST, 1, 0], placement: [records.address(), u64::from(GUEST) * 32] };
    let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut title = std::ptr::null();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null(), (&raw const input.desc).cast(), &iid, &mut title), crate::object::S_OK);
    let title = GuestHeap(title);
    let guest = crate::descriptor::heap(title.0);
    let heap = guest.host_lease().expect("virtual guest heap");
    assert!(heap.is_virtualized());
    assert_eq!(heap.count(), GUEST);
    let physical = unsafe { heap.heap.GetDesc() }.NumDescriptors;
    assert_eq!(physical, 1_000_000);

    let parameter = |kind, register| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 { Descriptor: D3D12_ROOT_DESCRIPTOR1 {
            ShaderRegister: register, RegisterSpace: scarlett_shader::emit::ROOT_CBV_SPACE,
            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
        } },
    };
    let (mapped_root, _) = crate::pipeline::host::root_signature(device, &[
        parameter(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        parameter(D3D12_ROOT_PARAMETER_TYPE_SRV, u32::from(scarlett_shader::emit::GUEST_VIEW_MAPPING_SLOT)),
    ], &[], true).expect("directly indexed mapping root");
    let mut mapped_code = scarlett_shader::emit::guest_view_buffer_probe(physical - 1, RAW, CONSTANT);
    let path = scarlett_shader::emit::validator::Validator::default_path();
    let mut validator = scarlett_shader::emit::validator::Validator::load(path.as_deref())
        .expect("required DXIL validator for native descriptor acceptance");
    validator.validate(&mut mapped_code).expect("mapped raw/CBV probe DXIL");
    let mapped_pipeline = pipeline(device, &mapped_root, &mapped_code);
    const TABLE_READ: &str = r#"
ByteAddressBuffer source_values : register(t0);
cbuffer Data : register(b0) { uint constant_value; };
RWByteAddressBuffer results : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(CBV(b0)), UAV(u0)")]
[numthreads(1,1,1)]
void main() { results.Store(0, source_values.Load(0)); results.Store(4, constant_value); }
"#;
    let table_code = crate::host::compile(TABLE_READ, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .expect("table SRV/CBV probe compilation");
    let table_root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &table_code) }.expect("table probe root");
    let table_pipeline = pipeline(device, &table_root, &table_code);
    let list = host.new_list().expect("native recording");
    list.keep_descriptor_heap(heap);
    for object in [&mapped_root, &table_root] { list.keep(object); }
    for object in [&mapped_pipeline, &table_pipeline] { list.keep(object); }
    let (output, output_data) = host.shared_buffer(256).expect("native output/readback");
    list.keep(&output);
    unsafe {
        std::ptr::write_bytes(output_data, 0xee, 256);
        list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
    }
    let output_gpu = unsafe { output.GetGPUVirtualAddress() };
    let mut state = State::default();
    state.set_heaps(&[title.0]);
    let table = guest.handle(RAW).unwrap();
    state.set_table(true, 0, table);
    let plan = TablePlan::new(&[
        UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0,
            lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 },
        UsedResource { kind: ResourceType::Cbv, root: RootType::Table, table_offset_dwords: 8,
            lower_bound: 0, stride: 0, dwords: 4, user_data: 0, slot: 0 },
    ], &[]);
    let prepare = |state: &mut State| {
        // Same order as State::bind: raw observation precedes both table
        // materialization and the bindless sweep/map capture.
        state.sync_guest_records();
        let made = state.tables(&list, &plan, true);
        let dynamic = made.iter().find(|m| m.0 == 0).expect("table relocation").1;
        assert_ne!(dynamic, u32::MAX);
        assert!(state.heap_buffers(&list).is_some());
        let mapping = heap.guest_mapping().expect("complete recording snapshot");
        list.keep_guest_mapping(&mapping);
        (dynamic / 32, mapping)
    };
    let read = |mapping: &std::sync::Arc<crate::descriptor::host::GuestMapping>, dynamic: u32, offset: u64| unsafe {
        list.list.SetComputeRootSignature(&mapped_root);
        list.list.SetPipelineState(&mapped_pipeline);
        list.list.SetComputeRootUnorderedAccessView(0, output_gpu + offset);
        list.list.SetComputeRootShaderResourceView(1, mapping.gpu);
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
        list.list.SetComputeRootSignature(&table_root);
        list.list.SetPipelineState(&table_pipeline);
        list.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(dynamic).unwrap());
        list.list.SetComputeRootDescriptorTable(1, heap.gpu_handle(dynamic + 1).unwrap());
        list.list.SetComputeRootUnorderedAccessView(2, output_gpu + offset + 8);
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
    };

    let frame = crate::frame::current();
    raw_records(table, a.address());
    let (table_a, map_a) = prepare(&mut state);
    assert!(heap.buffer_slots().contains(&RAW));
    assert!(heap.buffer_slots().contains(&CONSTANT), "CBVs must join bindless refresh");
    read(&map_a, table_a, 0);
    raw_records(table, b.address());
    let (table_b, map_b) = prepare(&mut state);
    assert_eq!(crate::frame::current(), frame, "the two bindings are in the same frame");
    assert!(map_b.epoch > map_a.epoch);
    assert_ne!(map_b.gpu, map_a.gpu);
    assert_ne!(table_b, table_a);
    read(&map_b, table_b, 16);
    // The old snapshot and dynamic table are still pinned by the recording.
    // Reading them AFTER B was prepared must still yield A on the actual GPU.
    read(&map_a, table_a, 32);
    unsafe { list.list.ResourceBarrier(&[crate::host::transition(&output,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]) };
    list.close();
    host.execute_sync_internal(&list);
    unsafe { device.GetDeviceRemovedReason() }.expect("device valid after high guest reads");
    let expected = [A[0], A[1], A[0], A[1], B[0], B[1], B[0], B[1], A[0], A[1], A[0], A[1]];
    assert_eq!(unsafe { output_data.cast::<[u32; 12]>().read_unaligned() }, expected,
        "Table and ResourceHeap must read current raw/CBV records, while old snapshots retain A");
    eprintln!("GUEST_RECORDING_SYNC_PASS: guest_count={GUEST} physical_count={physical} high_guest_raw=true high_guest_cbv=true raw_cpu_writes=true table_and_bindless=true same_list_same_frame=true old_snapshot_preserved=true");
}
