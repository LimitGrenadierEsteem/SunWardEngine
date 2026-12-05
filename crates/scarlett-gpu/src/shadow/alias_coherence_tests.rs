use super::*;
use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::s;

const INITIAL: u32 = 0x1234_5678;
const WRITTEN: u32 = 0x51a7_c0de;
const BOUNDED_BYTES: u64 = 64 << 10;
const WRITE_CS: &str = r#"
RWByteAddressBuffer target : register(u0);
[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(1, 1, 1)]
void main() { target.Store(0, 0x51a7c0de); }
"#;
const READ_CS: &str = r#"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer result : register(u0);
[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() { result.Store(0, source.Load(0)); }
"#;

fn pipeline(device: &ID3D12Device, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: the HLSL source and entry-point strings outlive compilation;
    // the compiled blob stays live until pipeline creation completes.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("loose-alias-regression"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("the alias regression shader must compile");
        let code = code.expect("compiled shader");
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
        let pso = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })
            .unwrap();
        (root, pso)
    }
}

/// Keep an entire aligned 4 MiB cell alive and unregistered. Remove only
/// this fixture's loose copies before its backing allocation is dropped.
struct GuestCell {
    _bytes: Vec<u8>,
    cell: u64,
}

impl GuestCell {
    fn new() -> Self {
        let mut bytes = vec![0u8; (2 * WINDOW) as usize];
        let base = bytes.as_mut_ptr() as u64;
        let cell = base.next_multiple_of(WINDOW);
        assert!(cell + WINDOW <= base + bytes.len() as u64);
        Self {
            _bytes: bytes,
            cell,
        }
    }
}

impl Drop for GuestCell {
    fn drop(&mut self) {
        LOOSE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, shadow| !(self.cell <= shadow.start && shadow.start < self.cell + WINDOW));
    }
}

/// Run this one ignored test in a fresh process with WARP=1 and
/// SCARLETT_WINDOW_KB unset (the default), 4096 (the control), or 256.
/// Explicit 256 is a known stale-read reproducer until alias copies
/// have coherent GPU writes; its visibility assertion currently fails.
/// It uses the production lookup, refresh/write declarations and
/// HostList submission, not a comparison of lookup keys. A bounded UAV
/// writes a word which a later unsized root SRV reads in the same list.
/// Both resource states are explicitly ordered; a stale read cannot be
/// attributed to a missing UAV-to-SRV transition in the fixture.
#[test]
#[ignore = "fresh-process WARP regression; set SCARLETT_D3D12_WARP=1 and leave SCARLETT_WINDOW_KB unset, or set 4096 or 256"]
fn warp_bounded_write_is_visible_to_unsized_read_same_submission() {
    let _turn = crate::indirect::tests::warp_turn();
    assert!(
        crate::host::made_host().is_none(),
        "run this test alone in a fresh process"
    );
    assert_eq!(std::env::var("SCARLETT_D3D12_WARP").as_deref(), Ok("1"));
    let requested_grid = std::env::var_os("SCARLETT_WINDOW_KB");
    assert!(
        requested_grid
            .as_deref()
            .is_none_or(|v| v == "256" || v == "4096"),
        "leave SCARLETT_WINDOW_KB unset or set 4096 or 256 for this regression"
    );
    let grid_kb = window() >> 10;
    let grid_source = if requested_grid.is_some() {
        "explicit"
    } else {
        "default"
    };
    assert!(matches!(grid_kb, 256 | 4096));
    for setting in [
        "SCARLETT_INPLACE",
        "SCARLETT_WINDOWS_BAR_MB",
        "SCARLETT_CARD_WINDOWS_MB",
        "SCARLETT_WINDOW_TAILS",
    ] {
        assert!(
            std::env::var_os(setting).is_none_or(|v| v == "0"),
            "{setting} must be absent or zero for the ordinary-copy regression"
        );
    }
    let host = host().expect("a WARP host device is required");
    // SAFETY: queries of our live device's adapter. Do not silently use
    // a hardware adapter if the WARP environment setting is ignored.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .unwrap();
        let desc = adapter.GetDesc1().unwrap();
        assert_ne!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
    }
    let guest = GuestCell::new();
    let address = guest.cell + (64 << 10);
    // SAFETY: an aligned dword in the live test allocation.
    unsafe { (address as *mut u32).write_volatile(INITIAL) };
    let bounded = find(address, BOUNDED_BYTES).expect("bounded loose lookup");
    let root_copy = find(address, 1).expect("unsized loose lookup");
    assert!(
        bounded.window && root_copy.window,
        "the fixture must exercise loose memory"
    );
    assert!(!bounded.in_place() && !root_copy.in_place());
    assert!(bounded.card.is_none() && root_copy.card.is_none());
    assert!(!bounded.mapped && !root_copy.mapped);
    let same_copy = Arc::ptr_eq(&bounded, &root_copy);
    let (writer_root, writer) = pipeline(&host.device, WRITE_CS);
    let (reader_root, reader) = pipeline(&host.device, READ_CS);
    let (output, output_data) = host.shared_buffer(64 << 10).expect("result buffer");
    let list = host.new_list().expect("host list");
    let heap: ID3D12DescriptorHeap;
    // SAFETY: all views fit their live resources. The descriptor heap,
    // pipelines, root signatures and output survive the synchronous
    // runtime submission below.
    unsafe {
        output_data.cast::<u32>().write_volatile(0xdead_beef);
        heap = host
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: bounded.offset(address) / 4,
                    NumElements: (BOUNDED_BYTES / 4) as u32,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        host.device.CreateUnorderedAccessView(
            &bounded.buffer,
            None::<&ID3D12Resource>,
            Some(&desc),
            heap.GetCPUDescriptorHandleForHeapStart(),
        );
        bounded.refresh(&list, address, BOUNDED_BYTES);
        bounded.gpu_writes(&list, address, BOUNDED_BYTES);
        list.list.ResourceBarrier(&[
            crate::host::transition(
                &bounded.buffer,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&writer_root);
        list.list.SetPipelineState(&writer);
        list.list
            .SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        list.list.Dispatch(1, 1, 1);

        // This is the same lookup/refresh extent used for a root SRV
        // in draw::root_view. The runtime must preserve earlier writes
        // to these guest bytes even if the lookup selected another copy.
        root_copy.refresh(&list, address, root_copy.left(address));
        if same_copy {
            list.list.ResourceBarrier(&[crate::host::transition(
                &bounded.buffer,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        } else {
            list.list.ResourceBarrier(&[
                crate::host::transition(
                    &bounded.buffer,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                crate::host::transition(
                    &root_copy.buffer,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                ),
            ]);
        }
        list.list.SetComputeRootSignature(&reader_root);
        list.list.SetPipelineState(&reader);
        list.list.SetComputeRootShaderResourceView(
            0,
            root_copy
                .checked_gpu_range(address, 4)
                .expect("native root span"),
        );
        list.list
            .SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[
            crate::host::transition(
                &root_copy.buffer,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            ),
        ]);
    }
    list.close();
    host.execute_sync_internal(&list);
    // SAFETY: the production submission has waited for its fence. Each
    // mapping and the guest allocation are still live and large enough.
    let (observed, writer_word, root_word, guest_word) = unsafe {
        (
            output_data.cast::<u32>().read_volatile(),
            bounded
                .data
                .add(bounded.offset(address) as usize)
                .cast::<u32>()
                .read_volatile(),
            root_copy
                .data
                .add(root_copy.offset(address) as usize)
                .cast::<u32>()
                .read_volatile(),
            (address as *const u32).read_volatile(),
        )
    };
    eprintln!(
        "loose-alias WARP: grid_kb={grid_kb} grid_source={grid_source} same_copy={same_copy} bounded={:#x}+{:#x} root={:#x}+{:#x} initial={INITIAL:#010x} written={WRITTEN:#010x} writer={writer_word:#010x} root_word={root_word:#010x} guest={guest_word:#010x} observed={observed:#010x}",
        bounded.start, bounded.len, root_copy.start, root_copy.len,
    );
    // Release command-list owners before GuestCell removes the global
    // loose entries, including when the visibility assertion fails.
    drop(list);
    drop(heap);
    drop(bounded);
    drop(root_copy);
    drop(guest);
    assert_eq!(
        writer_word, WRITTEN,
        "the bounded UAV dispatch must actually write"
    );
    assert_eq!(
        observed, WRITTEN,
        "a root SRV must observe an earlier bounded UAV write to the same guest bytes in one submission"
    );
}
