use super::*;
#[test]
fn native_span_boundary_and_overflow() {
    assert!(span_fits(65536, 65520, 16));
    assert!(!span_fits(65536, 65524, 16));
    assert!(!span_fits(65536, 65536, 4));
    assert!(!span_fits(u64::MAX, u64::MAX - 3, 16));
    assert!(!span_fits(65536, 1, 16));
    assert!(span_fits(65536, 65536, 0));
}
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

struct WarpHarness {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    submitted: u64,
    event: HANDLE,
    clamp: Clamp,
    worker: Clamp,
    /// Last, so given up last.
    _turn: std::sync::MutexGuard<'static, ()>,
}

/// The software adapter is one test's at a time. Two tests that compile
/// and run shaders on it at once (it is one device for the process) make
/// `d3d10warp.dll` (10.0.26100) crash now and then: access violations in
/// its own shader compiler, on its own worker threads, in 12% of runs of
/// all tests and 3% of runs of these alone on two threads; none in 100
/// runs one after the other.
pub(crate) fn warp_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

impl WarpHarness {
    fn new() -> Option<Self> {
        Self::on(true)
    }

    /// On the software adapter, or the first one (for measurements).
    fn on(software: bool) -> Option<Self> {
        let turn = warp_turn();
        // SAFETY: plain DXGI query and D3D12 test harness setup.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = if software {
                factory.EnumWarpAdapter().ok()?
            } else {
                factory.EnumAdapters(0).ok()?
            };
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if software != (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            let device = device?;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            let clamp = make_for(&device).expect("clamp shader must compile on WARP");
            let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
            Some(Self {
                device,
                queue,
                allocator,
                list,
                fence,
                submitted: 0,
                event,
                clamp,
                worker,
                _turn: turn,
            })
        }
    }

    /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
    fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(4),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain buffer creation and persistent CPU mapping.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .unwrap();
            let buffer = buffer.unwrap();
            buffer.Map(0, None, Some(&mut data)).unwrap();
            let gpu = buffer.GetGPUVirtualAddress();
            (buffer, data.cast(), gpu)
        }
    }

    /// Device-local `DEFAULT`-heap UAV scratch buffer.
    fn default_uav(&self, size: u64) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(64 << 10),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain device-local buffer creation.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .unwrap();
        }
        buffer.unwrap()
    }

    fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut sig: Option<ID3D12CommandSignature> = None;
        // SAFETY: valid single-argument command signature description.
        unsafe {
            self.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                .unwrap();
        }
        sig.unwrap()
    }

    fn submit_and_wait(&mut self) {
        self.submitted += 1;
        // SAFETY: closing, executing, waiting on fence, and resetting our list.
        unsafe {
            self.list.Close().unwrap();
            let cmd: ID3D12CommandList = self.list.cast().unwrap();
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.queue.Signal(&self.fence, self.submitted).unwrap();
            self.fence
                .SetEventOnCompletion(self.submitted, self.event)
                .unwrap();
            WaitForSingleObject(self.event, INFINITE);
            self.allocator.Reset().unwrap();
            self.list.Reset(&self.allocator, None).unwrap();
        }
    }
}

fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: source and entry names outlive `D3DCompile`.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("worker"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )?;
        let code = code.unwrap();
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// The compare of copies in the card's memory (`crate::host`), on the
/// software adapter. Told 1 it flags the pieces whose bytes are not
/// what was hashed last and leaves the hashes: a piece a shader changed
/// and a later one changed back then looks untouched, which is right
/// only if the piece was fetched after both. Told 2 (submissions sent
/// ahead with the relay, whose pieces are fetched flight by flight) it
/// stores the hash it made: each compare flags what changed since the
/// compare before it, also a change back.
#[test]
fn warp_card_compare_stores_the_hash_it_made_when_told() {
    let Some(mut warp) = WarpHarness::new() else {
        return;
    };
    let compare = compile_cs(&warp.device, crate::host::CARD_COMPARE)
        .expect("the card compare must compile on WARP");
    const PIECE: usize = 64 << 10;
    const PIECES: u32 = 3;
    let size = PIECE * PIECES as usize;
    let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
    let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
    let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
    let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
    // SAFETY: the mapping holds `size` bytes.
    unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
    // One pass over the three pieces; what it left in `differs` (7s
    // where it stored nothing).
    let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
        // SAFETY: our open list, live buffers, the compare's own root
        // signature; the mappings hold what is read and written.
        unsafe {
            for piece in 0..PIECES as usize {
                differs_ptr.cast::<u32>().add(piece).write_volatile(7);
            }
            warp.list.SetComputeRootSignature(&compare.root);
            warp.list.SetPipelineState(&compare.pso);
            let constants = [0u32, 0, size as u32, PIECES, 0, mode];
            warp.list
                .SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            warp.list.SetComputeRootShaderResourceView(1, now_gpu);
            warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
            warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
            warp.list.Dispatch(PIECES, 1, 1);
        }
        warp.submit_and_wait();
        // SAFETY: as above.
        let found =
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() });
        if mode == 0 {
            return found;
        }
        // Above the flag, the hash: as `host::torn` makes it of the bytes.
        for (piece, d) in found.iter().enumerate() {
            // SAFETY: inside the mapping, which the card has read.
            let bytes = unsafe {
                std::slice::from_raw_parts(now_ptr.add(piece * PIECE).cast_const(), PIECE)
            };
            assert_eq!(d >> 1, crate::host::piece_hash(bytes), "piece {piece}");
        }
        found.map(|d| d & 1)
    };
    let at = PIECE + 1234;
    // SAFETY (each): inside the mapping.
    let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
    // 0: the hashes are stored, nothing is flagged.
    assert_eq!(run(&mut warp, 0), [7, 7, 7]);
    assert_eq!(run(&mut warp, 1), [0, 0, 0]);
    // A change in the second piece: flagged, and with 1 flagged again
    // (the hash stays the old one).
    set(content[at] ^ 0x40);
    assert_eq!(run(&mut warp, 1), [0, 1, 0]);
    assert_eq!(run(&mut warp, 1), [0, 1, 0]);
    // Changed back: with 1 the piece looks untouched.
    set(content[at]);
    assert_eq!(run(&mut warp, 1), [0, 0, 0]);
    // With 2 the change is flagged once, and the hash is the new one.
    set(content[at] ^ 0x40);
    assert_eq!(run(&mut warp, 2), [0, 1, 0]);
    assert_eq!(run(&mut warp, 2), [0, 0, 0]);
    // Changed back: flagged, where 1 saw nothing.
    set(content[at]);
    assert_eq!(run(&mut warp, 2), [0, 1, 0]);
    assert_eq!(run(&mut warp, 2), [0, 0, 0]);
}

/// What the passes over copies in the card's memory cost on the card
/// (ignored: a measurement): rounds of a few passes of some pieces and a
/// wait, as a frame has them. `SCARLETT_BENCH_CS=<file>` times another
/// source of the shader.
#[test]
#[ignore]
fn card_compare_costs() {
    let Some(mut gpu) = WarpHarness::on(false) else {
        return;
    };
    let other = std::env::var("SCARLETT_BENCH_CS")
        .ok()
        .map(|f| std::fs::read_to_string(f).unwrap());
    let source: &'static str =
        other.map_or(crate::host::CARD_COMPARE, |s| Box::leak(s.into_boxed_str()));
    let walked_alone = source.contains("SV_DispatchThreadID");
    let compare = compile_cs(&gpu.device, source).expect("the compare must compile");
    let now = gpu.default_uav(256 << 20);
    let hashes = gpu.default_uav(64 << 10);
    let differs = gpu.default_uav(64 << 10);
    for (rounds, passes, pieces) in [
        (80u32, 5u32, 1u32),
        (80, 5, 5),
        (80, 5, 64),
        (80, 5, 500),
        (1, 1, 4000),
    ] {
        let mut best = f64::MAX;
        for _ in 0..6 {
            // SAFETY: our open list, live buffers, the compare's own
            // root signature; the pieces lie in the buffers.
            unsafe {
                gpu.list.SetComputeRootSignature(&compare.root);
                gpu.list.SetPipelineState(&compare.pso);
                gpu.list
                    .SetComputeRootShaderResourceView(1, now.GetGPUVirtualAddress());
                gpu.list
                    .SetComputeRootUnorderedAccessView(2, hashes.GetGPUVirtualAddress());
                gpu.list
                    .SetComputeRootUnorderedAccessView(3, differs.GetGPUVirtualAddress());
                for _ in 0..rounds {
                    for pass in 0..passes {
                        let first = if pieces * passes < 4096 {
                            pass * pieces
                        } else {
                            0
                        };
                        let constants = [first, 0u32, 256 << 20, pieces, 0, 1];
                        gpu.list
                            .SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        gpu.list.Dispatch(
                            if walked_alone {
                                pieces.div_ceil(64)
                            } else {
                                pieces
                            },
                            1,
                            1,
                        );
                    }
                    gpu.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                        ..Default::default()
                    }]);
                }
            }
            let t = std::time::Instant::now();
            gpu.submit_and_wait();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let mb = f64::from(rounds * passes * pieces) / 16.0;
        println!(
            "{rounds} rounds of {passes} passes of {pieces} pieces: {best:.2} ms ({mb:.0} MB, {:.0} GB/s)",
            mb / best / 1.024
        );
    }
}
mod descriptor_stress;

mod texture_and_sparse_reads;

/// The clamp compiles with the system's compiler and the host takes it.
#[test]
fn argument_clamp_builds() {
    if super::host().is_none() {
        return; // no host GPU here
    }
    assert!(super::clamp().is_some());
}

#[test]
fn rejects_unaligned_or_undersized_layouts() {
    assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
    assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
    assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
    assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
    // Undersized strides for each kind.
    assert_eq!(validate_layout((0, 12, 1), 0, None), None);
    assert_eq!(validate_layout((1, 16, 1), 0, None), None);
    assert_eq!(validate_layout((2, 8, 1), 0, None), None);
    assert_eq!(validate_layout((10, 8, 1), 0, None), None);
    // Unknown kind.
    assert_eq!(validate_layout((3, 16, 1), 0, None), None);
    // Unaligned stride, source offset, or count offset.
    assert_eq!(validate_layout((0, 18, 1), 0, None), None);
    assert_eq!(validate_layout((0, 16, 1), 2, None), None);
    assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
    // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
    assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
}
mod budget_and_scratch;

/// A group charges its records in lane order: with 300 left of the
/// budget, the first draw (100) fits, the second (250) does not and
/// takes the rest, and the ones after it run empty. (Racing for the
/// word record by record, which of them fitted was up to the GPU.)
#[test]
fn warp_a_group_charges_its_records_in_lane_order() {
    let Some((left, out)) = four_records_of_a_group(true) else {
        return;
    };
    assert_eq!(out[0..4], [100, 1, 7, 9], "the first record fits");
    for i in 1..4 {
        assert_eq!(out[i * 4..i * 4 + 4], [0, 0, 7, 9], "record {i} runs empty");
    }
    assert_eq!(left, 0, "the record that did not fit took the rest");
}

/// As above where a record that does not fit takes nothing
/// (`SCARLETT_INDIRECT_REST=0`): those after it that fit run.
#[test]
fn warp_a_record_that_does_not_fit_may_take_nothing() {
    let Some((left, out)) = four_records_of_a_group(false) else {
        return;
    };
    for (i, count) in [100, 0, 50, 100].into_iter().enumerate() {
        assert_eq!(
            out[i * 4..i * 4 + 4],
            [count, count.min(1), 7, 9],
            "record {i}"
        );
    }
    assert_eq!(left, 50);
}

/// Draws of 100, 250, 50 and 100 with 300 left of the budget: what is
/// left then, and the records as clamped.
fn four_records_of_a_group(rest: bool) -> Option<(u32, Vec<u32>)> {
    let mut warp = WarpHarness::new()?;
    let source = SOURCE.replace("REST ?", if rest { "true ?" } else { "false ?" });
    let clamp = make_from(&warp.device, &source).expect("the clamp must compile on WARP");
    const KIND_DRAW: u32 = 0;
    const STRIDE: u32 = 16;
    const BUDGET_CAP: u32 = 1 << 27;
    let counts = [100u32, 250, 50, 100];
    let total = counts.len() * STRIDE as usize;
    let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
    let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
    let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
    let dst_buf = warp.default_uav(total as u64);
    // SAFETY: mapped buffers of these sizes.
    unsafe {
        for (i, &count) in counts.iter().enumerate() {
            let words = [count, 1, 7, 9];
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                src_ptr.add(i * STRIDE as usize),
                16,
            );
        }
        std::ptr::write_bytes(budget_ptr, 0, 256);
        (budget_ptr as *mut u32).write_volatile(BUDGET_CAP - 300);
    }
    assert!(record_clamp_as(
        &clamp,
        &warp.list,
        (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
        budget_gpu,
        (&src_buf, 0),
        None,
        (KIND_DRAW, STRIDE, counts.len() as u32),
        false,
    ));
    // SAFETY: an open list; the clamped records are copied for the check.
    unsafe {
        warp.list.ResourceBarrier(&[transition(
            &dst_buf,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        warp.list
            .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
    }
    warp.submit_and_wait();
    // SAFETY: the work is done; mapped buffers.
    let (spent, out) = unsafe {
        (
            (budget_ptr as *const u32).read_volatile(),
            std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4).to_vec(),
        )
    };
    Some((BUDGET_CAP - spent, out))
}

/// The list's budget starts empty at each submission, wherever it
/// lives (the card's copy is zeroed in the list): a recording whose
/// clamps spend all of it is followed, after the reset, by one whose
/// small record still runs.
#[test]
fn host_list_budget_starts_empty_at_each_submission() {
    let Some(host) = super::host() else {
        return;
    };
    let Ok(list) = host.new_list() else {
        return;
    };
    let _ = host.log_messages();
    let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
    const KIND_DISPATCH: u32 = 2;
    const STRIDE: u32 = 12;
    let signature = {
        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: STRIDE,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut sig: Option<ID3D12CommandSignature> = None;
        // SAFETY: a valid single-argument command signature description.
        unsafe {
            host.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                .unwrap();
        }
        sig.unwrap()
    };
    // Three records of 65,535 x 16 groups, about half the budget each,
    // then one of the 32 groups left after two of them: whether a
    // record that does not fit takes the rest (`SCARLETT_INDIRECT_REST`)
    // or nothing, the budget is spent to the last thread.
    let Some((big, big_ptr)) = host.shared_buffer(4 * u64::from(STRIDE)) else {
        return;
    };
    let Some((small, small_ptr)) = host.shared_buffer(u64::from(STRIDE)) else {
        return;
    };
    let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
        return;
    };
    // SAFETY: mapped buffers of these sizes; nothing runs yet.
    unsafe {
        for i in 0..4 {
            let words = if i < 3 { [65535u32, 16, 1] } else { [32, 1, 1] };
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                big_ptr.add(i * STRIDE as usize),
                12,
            );
        }
        std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr().cast::<u8>(), small_ptr, 12);
        std::ptr::write_bytes(hits_ptr, 0, 256);
    }
    // SAFETY: a live buffer.
    let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
    for round in 0..2 {
        // Spends the budget (clamped, not executed), then one group.
        bound(&list, (&big, 0), None, (KIND_DISPATCH, STRIDE, 4)).unwrap();
        let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1)).unwrap();
        // SAFETY: an open list; the worker's root signature and
        // pipeline; buffers the test holds until the list has run.
        unsafe {
            list.list.SetComputeRootSignature(&worker.root);
            list.list.SetPipelineState(&worker.pso);
            list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            list.list
                .ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: the list has run; a mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        // The small record comes after the big ones spent the budget:
        // it runs empty, in every round alike (none carries over).
        assert_eq!(
            hits, 0,
            "round {round}: the spent budget empties the record after it"
        );
    }
    // A recording with only the small record: the budget is empty
    // again, so it runs.
    let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1)).unwrap();
    // SAFETY: as above.
    unsafe {
        list.list.SetComputeRootSignature(&worker.root);
        list.list.SetPipelineState(&worker.pso);
        list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
        list.list
            .ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
    }
    list.close();
    assert_eq!(host.log_messages(), None, "the debug layer found an error");
    host.execute(&[&list]);
    list.reset();
    // SAFETY: the list has run; a mapped buffer.
    let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
    assert_eq!(hits, 1, "the budget starts empty at the next submission");
}

/// Records the dispatch records `groups` (three words each, `step`
/// bytes apart, the rest of each record ones) into a fresh mapped
/// buffer of `warp`'s device.
fn dispatch_records(warp: &WarpHarness, groups: &[u32], step: u32) -> ID3D12Resource {
    let total = groups.len() * step as usize;
    let (buffer, ptr, _) = warp.shared_buffer(total as u64);
    let mut bytes = vec![0xffu8; total];
    for (i, &g) in groups.iter().enumerate() {
        for (w, word) in [g, 1, 1].into_iter().enumerate() {
            let at = i * step as usize + w * 4;
            bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    // SAFETY: the mapping holds `total` bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
    buffer
}

/// Two windows in one list, as `crate::draw` records them: each clamps
/// its records ahead, then one execution per record reads the scratch
/// buffer with no barrier between them; the second clamp moves the
/// scratch buffer straight from arguments back to unordered access.
/// Every record runs once, with the group count it asked for.
#[test]
fn warp_window_executions_read_their_records_with_no_barrier_between() {
    let Some(mut warp) = WarpHarness::new() else {
        return;
    };
    const KIND_DISPATCH: u32 = 2;
    // The title names 12 bytes and keeps its records 32 apart.
    const STRIDE: u32 = 12;
    const STEP: u32 = 32;
    let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
    let sources: Vec<ID3D12Resource> = windows
        .iter()
        .map(|g| dispatch_records(&warp, g, STEP))
        .collect();
    let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
    let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
    let dst_buf = warp.default_uav(u64::from(STEP) * 4);
    let sig = warp.signature(KIND_DISPATCH, STRIDE);
    // SAFETY: mapped buffers of these sizes.
    unsafe {
        std::ptr::write_bytes(budget_ptr, 0, 256);
        std::ptr::write_bytes(hits_ptr, 0, 256);
    }
    let mut state = D3D12_RESOURCE_STATE_COMMON;
    for (groups, src) in windows.iter().zip(&sources) {
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, state),
            budget_gpu,
            (src, 0),
            None,
            (KIND_DISPATCH, STEP, groups.len() as u32),
            true,
        ));
        state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        // SAFETY: an open list; the worker's root signature and
        // pipeline; the scratch buffer is readable as arguments.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            for i in 0..groups.len() as u64 {
                warp.list
                    .ExecuteIndirect(&sig, 1, &dst_buf, i * u64::from(STEP), None, 0);
            }
        }
    }
    warp.submit_and_wait();
    // SAFETY: the work is done; mapped buffers.
    let (hits, spent) = unsafe {
        (
            (hits_ptr as *const u32).read_volatile(),
            (budget_ptr as *const u32).read_volatile(),
        )
    };
    let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
    assert_eq!(hits, expected, "every record of both windows runs once");
    assert_eq!(spent, expected * 64, "and is charged what it asked for");
}

/// The windows of `warp_window_executions_read_their_records_with_no_barrier_between`
/// through a host list (`bound_ahead`, the list's tracked scratch state,
/// `Host::execute`), twice: on the first recording the scratch buffer
/// starts common, on the second (after the reset) it starts common
/// again. With the debug layer on (`SCARLETT_D3D12_DEBUG=1` in a
/// diagnostics build) no barrier names a state the buffer is not in.
#[test]
fn host_list_window_executions_need_no_barrier_of_their_own() {
    let Some(host) = super::host() else {
        return;
    };
    // What earlier tests left in the debug layer's queue, if it is on.
    let _ = host.log_messages();
    let Ok(list) = host.new_list() else {
        return;
    };
    let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
    const KIND_DISPATCH: u32 = 2;
    const STRIDE: u32 = 12;
    const STEP: u32 = 32;
    let signature = {
        let arg = D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
            ..Default::default()
        };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: STRIDE,
            NumArgumentDescs: 1,
            pArgumentDescs: &arg,
            NodeMask: 0,
        };
        let mut sig: Option<ID3D12CommandSignature> = None;
        // SAFETY: a valid single-argument command signature description.
        unsafe {
            host.device
                .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                .unwrap();
        }
        sig.unwrap()
    };
    let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
    let mut sources = Vec::new();
    for groups in windows {
        let total = groups.len() * STEP as usize;
        let Some((buffer, ptr)) = host.shared_buffer(total as u64) else {
            return;
        };
        let mut bytes = vec![0xffu8; total];
        for (i, &g) in groups.iter().enumerate() {
            for (w, word) in [g, 1, 1].into_iter().enumerate() {
                let at = i * STEP as usize + w * 4;
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the mapping holds `total` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
        sources.push(buffer);
    }
    let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
        return;
    };
    let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
    // SAFETY: a live buffer.
    let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
    for _ in 0..2 {
        // SAFETY: the mapping holds 256 bytes; nothing runs.
        unsafe { std::ptr::write_bytes(hits_ptr, 0, 256) };
        for (groups, src) in windows.iter().zip(&sources) {
            let spec = (KIND_DISPATCH, STEP, groups.len() as u32);
            let scratch = bound_ahead(&list, (src, 0), spec).unwrap();
            assert_eq!(
                list.indirect_state(&scratch),
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            );
            // SAFETY: an open list; the worker's root signature and
            // pipeline; buffers the test holds until the list has run.
            unsafe {
                list.list.SetComputeRootSignature(&worker.root);
                list.list.SetPipelineState(&worker.pso);
                list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                for i in 0..groups.len() as u64 {
                    let at = i * u64::from(STEP);
                    list.list
                        .ExecuteIndirect(&signature, 1, &scratch, at, None, 0);
                }
            }
        }
        list.close();
        // With the debug layer on: nothing it objects to was recorded.
        // Read before the submission, which moves the messages to the log.
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: the list has run; a mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        assert_eq!(hits, expected, "every record of both windows runs once");
    }
}

/// A command signature of one argument of `kind` on `device`.
fn one_argument(device: &ID3D12Device, kind: u32, stride: u32) -> ID3D12CommandSignature {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &arg,
        NodeMask: 0,
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
    // SAFETY: a valid single-argument command signature description.
    unsafe {
        device
            .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
            .unwrap();
    }
    sig.unwrap()
}
mod batch_dispatch;

#[test]
fn native_va_checked_and_dispatch_extent_bounded() {
    assert!(native_address_fits(0x10000, 32, 24));
    assert!(!native_address_fits(0, 0, 24));
    assert!(!native_address_fits(0x10001, 0, 24));
    assert!(!native_address_fits(0x10000, 2, 24));
    assert!(!native_address_fits(u64::MAX - 3, 0, 4));
    assert_eq!(
        validate_layout((2, 12, 65535 * 64), 0, None),
        Some(65535 * 64 * 12)
    );
    assert!(validate_layout((2, 12, 65535 * 64 + 1), 0, None).is_none());
    assert!(validate_layout((2, 8, 1), 0, None).is_none());
}
