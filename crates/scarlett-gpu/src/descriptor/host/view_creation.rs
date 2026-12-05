//! view creation for HostHeap.
use super::*;

impl HostHeap {
    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> bool {
        let Some(at) = self.at(index) else {
            return false;
        };
        let Some(host) = host() else { return false };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return false;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), at)
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_extent(index, [0; 2]);
        self.keep(index, Some(buffer.clone()));
        true
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        let Some(at) = self.at(index) else { return };
        null_buffer_view(at);
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_extent(index, [0; 2]);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
    ) -> bool {
        let Some(at) = self.at(index) else {
            return false;
        };
        let Some(host) = host() else { return false };
        if unsafe { buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            self.null_raw_uav_at(index);
            return false;
        }
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return false;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateUnorderedAccessView(buffer, None::<&ID3D12Resource>, Some(&desc), at)
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.write_extent(index, [0; 2]);
        self.keep(index, Some(buffer.clone()));
        true
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        let Some(at) = self.at(index) else { return };
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                at,
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.write_extent(index, [0; 2]);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let offset = descriptor_range_offset(index, 1, self.physical_size, self.step)?;
        // SAFETY: a live heap; offset validated against its actual size.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        Some(D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start.checked_add(offset)?,
        })
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `SCARLETT_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        let Some(at) = self.at(index) else { return };
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds =
            *HOLDS.get_or_init(|| std::env::var_os("SCARLETT_SLOT_HOLDS").is_none_or(|v| v != "0"));
        let Some(host) = host() else { return };
        if size == 0 {
            null_for(&View::Constant(0,0),at);
            self.put(index);
            self.clear_twin(index);
            self.write_stride(index,scarlett_shader::emit::SLOT_CONSTANTS);
            self.write_extent(index,[0;2]);
            self.keep(index,None);
            return;
        }
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // Validate the rounded CBV extent before constructing either view.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        if !cbv_span_ok(base, width, gpu, desc.SizeInBytes) {
            let rejected = REFUSED_VIEWS.fetch_add(1, Ordering::Relaxed) + 1;
            if rejected.is_power_of_two() {
                tracing::warn!(
                    gpu,
                    size,
                    width,
                    rejected,
                    "constant view outside native allocation"
                );
            }
            null_for(&View::Constant(0, 0), at);
            self.put(index);
            self.clear_twin(index);
            self.write_stride(index, scarlett_shader::emit::SLOT_CONSTANTS);
            self.write_extent(index, [0; 2]);
            self.keep(index, None);
            return;
        }
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            // SAFETY: a live buffer that holds the range.
            let first = (gpu - unsafe { buffer.GetGPUVirtualAddress() }) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe {
                host.device
                    .CreateShaderResourceView(buffer, Some(&raw), twin)
            };
        }
        self.twin_made(index, twin.is_some());
        self.write_stride(index, scarlett_shader::emit::SLOT_CONSTANTS);
        self.write_extent(index, [0; 2]);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep(index, holds.then(|| buffer.clone()));
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    pub(super) fn at(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        if !self.writable(index) {
            return None;
        }
        staged(self.sampler, 0).or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    pub(super) fn put(&self, index: u32) {
        self.copy_to(index, 0);
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    pub(super) fn put_twin(&self, index: u32) {
        if self.twin(index).is_some() {
            if let Some(twin) = self.raw.checked_add(index) {
                self.copy_to(twin, 1);
            }
        }
    }

    pub(super) fn copy_to(&self, to: u32, which: u32) {
        if !self.writable(to) {
            return;
        }
        let Some(destination) = self.cpu(to) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(
                crate::host::coarse_ms() as u32,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe {
            host.device
                .CopyDescriptorsSimple(1, destination, from, kind)
        };
    }

    /// Native handles are formed only after both range and byte arithmetic
    /// have been checked. Initialization may include the reserved null bank.
    pub(super) fn cpu_range(&self, index: u32, n: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let offset = descriptor_range_offset(index, n, self.physical_size, self.step)?;
        let offset = usize::try_from(offset).ok()?;
        Some(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu.checked_add(offset)?,
        })
    }

    pub(super) fn cpu(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        self.cpu_range(index, 1)
    }

    pub(super) fn writable(&self, index: u32) -> bool {
        writable_descriptor_index(
            index,
            self.physical_size,
            self.sampler,
            self.raw,
            self.null_bank_start,
        )
    }
}

/// Both resident and transient writers stop before the immutable null
/// bank. A legacy raw-twin heap has a matching protected tail in its
/// second half; sampler heaps have no reserved view descriptors.
fn writable_descriptor_index(
    index: u32,
    total: u32,
    sampler: bool,
    raw: u32,
    null_bank_start: u32,
) -> bool {
    index < total
        && (sampler
            || index < null_bank_start
            || (raw != 0
                && index
                    .checked_sub(raw)
                    .is_some_and(|twin| twin < null_bank_start)))
}

/// The end of a bulk copy must fit as well as its first descriptor.
fn descriptor_range_offset(index: u32, n: u32, total: u32, step: u32) -> Option<u64> {
    if n == 0 || step == 0 || index.checked_add(n)? > total {
        return None;
    }
    u64::from(index).checked_mul(u64::from(step))
}

#[cfg(test)]
mod bounds_tests {
    use super::descriptor_range_offset as offset;
    use super::writable_descriptor_index as writable;
    #[test]
    fn typed_null_bank_and_native_heap_tail_are_never_writable() {
        const NULL: u32 = 999_999;
        let bank = NULL + 1 - scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT;
        assert_eq!(bank, 998_950);
        assert!(writable(0, 1_000_000, false, 0, bank));
        assert!(writable(bank - 1, 1_000_000, false, 0, bank));
        for index in bank..=NULL {
            assert!(!writable(index, 1_000_000, false, 0, bank));
            assert!(
                offset(index, 1, 1_000_000, 32).is_some(),
                "nulls remain readable and initializable"
            );
        }
        for index in [1_000_000, 1_245_183, u32::MAX] {
            assert!(!writable(index, 1_000_000, false, 0, bank));
        }
        assert!(writable(2047, 2048, true, 0, 0));
        assert!(!writable(2048, 2048, true, 0, 0));
        let raw = 1 << 20;
        assert!(writable(raw - 2, raw * 2, false, raw, raw - 1));
        assert!(!writable(raw - 1, raw * 2, false, raw, raw - 1));
        assert!(writable(raw, raw * 2, false, raw, raw - 1));
        assert!(writable(raw * 2 - 2, raw * 2, false, raw, raw - 1));
        assert!(!writable(raw * 2 - 1, raw * 2, false, raw, raw - 1));
    }
    #[test]
    fn descriptor_native_ranges_never_cross_the_million_slot_heap() {
        assert_eq!(offset(999_999, 1, 1_000_000, 32), Some(31_999_968));
        for (start, count) in [
            (1_000_000, 1),
            (1_245_183, 1),
            (999_999, 2),
            (u32::MAX, 1),
            (1, u32::MAX),
        ] {
            assert_eq!(offset(start, count, 1_000_000, 32), None);
        }
        assert_eq!(offset(0, 1_000_000, 1_000_000, 32), Some(0));
        assert_eq!(offset(0, 0, 1_000_000, 32), None);
        assert_eq!(offset(0, 1, 1_000_000, 0), None);
        for total in [1, 31, 2048, 737_855, 999_999, 1_000_000] {
            for first in [0, 1, total - 1, total, u32::MAX] {
                for n in [1, 2, total, u32::MAX] {
                    if let Some(byte_offset) = offset(first, n, total, 32) {
                        assert!(u64::from(first) + u64::from(n) <= u64::from(total));
                        assert_eq!(byte_offset, u64::from(first) * 32);
                    }
                }
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_native_descriptor_probe() -> Result<(), String> {
    use windows::core::Interface;
    let host = host().ok_or("no native device")?;
    let heap = HostHeap::new(false, 4).ok_or("native view heap")?;
    let first = heap.dynamic(2).ok_or("dynamic descriptors")?;
    let (source, source_data) = host.upload_buffer(4096).ok_or("native SRV source")?;
    let target = host.uav_buffer(4096).ok_or("native UAV target")?;
    let owns = |index, buffer: &ID3D12Resource| {
        heap.kept_in(index)
            .is_some_and(|kept| kept.as_raw() == buffer.as_raw())
    };
    if !heap.raw_at(first, &source, 32, 64)
        || !owns(first, &source)
        || !heap.raw_uav_at(first + 1, &target, 64, 128)
        || !owns(first + 1, &target)
    {
        return Err("native descriptor publication/ownership".into());
    }
    // Execute a real compute shader through the two just-created native
    // descriptors. Distinct resource offsets make a bad base or bias visible.
    const VALUE: u32 = 0x5ad9_31c7;
    const CODE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0))")]
[numthreads(1,1,1)]
void main() { dst.Store(12,src.Load(4)); }
"#;
    let code = crate::host::compile(CODE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .map_err(|e| format!("native descriptor shader: {e}"))?;
    let device = &host.device;
    let readback = host.read_back_buffer(4).ok_or("descriptor readback")?;
    if source_data.is_null() {
        return Err("null descriptor upload".into());
    }
    unsafe {
        source_data.write_bytes(0, 4096);
        source_data.add(36).cast::<u32>().write(VALUE);
    }
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, &code) }.map_err(|e| e.to_string())?;
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pipeline: ID3D12PipelineState = {
        let p = unsafe { device.CreateComputePipelineState(&desc) };
        unsafe {
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
        }
        p.map_err(|e: windows::core::Error| e.to_string())?
    };
    let sr = heap.gpu_handle(first).ok_or("native SRV handle")?;
    let ur = heap.gpu_handle(first + 1).ok_or("native UAV handle")?;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: kind,
            ..Default::default()
        })
    }
    .map_err(|e| e.to_string())?;
    let alloc: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, kind, &alloc, None) }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence =
        unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    unsafe {
        list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.ResourceBarrier(&[crate::host::transition(
            &target,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootDescriptorTable(0, sr);
        list.SetComputeRootDescriptorTable(1, ur);
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &target,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &target, 76, 4);
        list.Close().map_err(|e| e.to_string())?;
        let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() {
            std::process::abort();
        }
    }
    let began = std::time::Instant::now();
    loop {
        let v = unsafe { fence.GetCompletedValue() };
        if v == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        if v >= 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
    let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
    unsafe {
        readback
            .Map(0, None, Some(&mut ptr))
            .map_err(|e| e.to_string())?;
        if ptr.is_null() {
            return Err("null descriptor readback".into());
        }
        let value = ptr.cast::<u32>().read_unaligned();
        readback.Unmap(0, None);
        if value != VALUE {
            return Err(format!(
                "native descriptor shader readback: {value:#x} != {VALUE:#x}"
            ));
        }
    }
    if heap.raw_at(first, &source, 4096, 4)
        || heap.kept_in(first).is_some()
        || heap.raw_uav_at(first + 1, &source, 0, 16)
        || heap.kept_in(first + 1).is_some()
        || heap.raw_at(first, &source, 2, 16)
        || heap.kept_in(first).is_some()
    {
        return Err("native descriptor invalid view was not nulled".into());
    }
    if !heap.raw_at(first, &source, 0, 16) || !owns(first, &source) {
        return Err("descriptor reuse".into());
    }
    let id = heap.id();
    heap.release(id, first, 2);
    if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
        return Err("device removed".into());
    }
    println!(
        "PC_NATIVE_DESCRIPTOR_PROBE PASS: native SRV/UAV, exact keeper, GPU shader readback, rejected invalid views, reuse"
    );
    Ok(())
}

/// Exercise real descriptor creation and copy-on-write publication, not
/// just the shader-side interpretation of synthetic metadata.
#[cfg(feature = "diagnostics")]
fn pc_native_raw_owner_probe(
    original: &std::sync::Arc<crate::shadow::Shadow>,
    base: u64,
    owner: usize,
) -> Result<(), String> {
    use scarlett_shader::emit::{SLOT_EXTENT_BASE, SLOT_EXTENT_BYTES};
    use windows::core::Interface;
    // Initialize the actual device policy before testing it. Previously the
    // probe queried the translator's startup default before the first heap.
    probe_view_limit();
    if !scarlett_shader::emit::guest_view_mapping() {
        if std::env::var_os("SCARLETT_REQUIRE_RAW_OWNER_PROBE").is_some_and(|v| v == "1") {
            return Err("required virtualized descriptor ABI unavailable".into());
        }
        println!("PC_NATIVE_RAW_OWNER_PROBE SKIP: device selected direct heap");
        return Ok(());
    }
    if !scarlett_shader::emit::native_view_extents() {
        return Err("virtualized native heap lacks extent ABI".into());
    }
    let heap = HostHeap::new(false, 4).ok_or("native raw extent heap")?;
    if !heap.is_virtualized() { return Err("raw owner probe heap is not virtualized".into()); }
    let copies_before = crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed);
    let physical = std::cell::Cell::new(None);
    let extent_at = |index: u32| -> Option<[u32; 2]> {
        if index >= heap.extent_slots { return None; }
        let (_, _, data) = heap.strides.as_ref()?;
        let offset = SLOT_EXTENT_BASE as usize + index as usize * SLOT_EXTENT_BYTES as usize;
        // The probe holds all corresponding descriptor leases.
        Some(unsafe { ((*data + offset) as *const [u32; 2]).read_volatile() })
    };
    let publish = |first: u64, count: u32, write: bool, stride: u32, format: DXGI_FORMAT, raw: bool| {
        heap.publish_guest(0, if raw { 1 } else if stride != 0 { stride } else { 4 | scarlett_shader::emit::VIEW_INTEGER }, |slot| {
            let at = heap.at(slot)?;
            let mut extent = [0; 2];
            let kept = if write {
                super::buffer_view_factory::buffer_uav(
                    Some(owner), base, 4096,
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                FirstElement: first, NumElements: count,
                                StructureByteStride: stride,
                                 Flags: if raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                                ..Default::default()
                            },
                        },
                    }, at, None, &mut extent,
                )?
            } else {
                super::buffer_view_factory::buffer_srv(
                    Some(owner), base, 4096,
                    D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: first, NumElements: count,
                                StructureByteStride: stride,
                                 Flags: if raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                                ..Default::default()
                            },
                        },
                    }, at, None, &mut extent,
                )?
            };
            heap.put(slot);
            heap.write_extent(slot, extent);
            physical.set(Some(slot));
            Some(kept)
        })
    };
    let kind = (0, true, DXGI_FORMAT_R32_TYPELESS.0 as u32);
    let home = super::view_shape::view_home_for(original.clone(), base + 4, 64, kind, false)
        .ok_or("biased raw home")?;
    if !std::sync::Arc::ptr_eq(&home, original) {
        return Err("biased raw view allocated a second backing".into());
    }
    if !publish(1, 16, false, 0, DXGI_FORMAT_R32_TYPELESS, true) {
        return Err("biased SRV publication".into());
    }
    let first = physical.get().ok_or("first physical slot")?;
    let old = heap.guest_mapping().ok_or("retained mapping")?;
    if !publish(2, 8, true, 0, DXGI_FORMAT_R32_TYPELESS, true) {
        return Err("biased UAV publication".into());
    }
    let second = physical.get().ok_or("second physical slot")?;
    let new = heap.guest_mapping().ok_or("new mapping")?;
    if first == second
        || extent_at(first) != Some([4, 64])
        || extent_at(second) != Some([8, 32])
        || [first, second].into_iter().any(|slot| {
            heap.kept_in(slot).is_none_or(|b| b.as_raw() != original.buffer.as_raw())
        })
    {
        return Err("biased raw owner or immutable extent mismatch".into());
    }
    // Dword-aligned structured and naturally aligned typed views must
    // retain the same owner too, even when their offset is not 16-aligned.
    if !publish(1, 4, false, 12, DXGI_FORMAT_UNKNOWN, false) {
        return Err("biased structured SRV publication".into());
    }
    let third = physical.get().ok_or("structured SRV slot")?;
    let structured = heap.guest_mapping().ok_or("structured mapping")?;
    if !publish(2, 4, true, 12, DXGI_FORMAT_UNKNOWN, false) {
        return Err("biased structured UAV publication".into());
    }
    let fourth = physical.get().ok_or("structured UAV slot")?;
    let structured_write = heap.guest_mapping().ok_or("structured UAV mapping")?;
    if !publish(1, 16, false, 0, DXGI_FORMAT_R32_UINT, false) {
        return Err("typed SRV publication".into());
    }
    let fifth = physical.get().ok_or("typed SRV slot")?;
    let typed = heap.guest_mapping().ok_or("typed mapping")?;
    if [first, second, third, fourth, fifth].into_iter().collect::<std::collections::BTreeSet<_>>().len() != 5
        || extent_at(first) != Some([4, 64])
        || extent_at(second) != Some([8, 32])
        || extent_at(third) != Some([12, 48])
        || extent_at(fourth) != Some([8, 48])
        || extent_at(fifth) != Some([0, 64])
        || [first, second, third, fourth, fifth].into_iter().any(|slot| {
            heap.kept_in(slot).is_none_or(|b| b.as_raw() != original.buffer.as_raw())
        })
        || crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed) != copies_before
    {
        return Err("native descriptor owners, immutable extents, or exact allocation count".into());
    }
    crate::fence_ownership::pc_game_owner_fence_probe(original, old)?;
    drop((new, structured, structured_write, typed));
    if unsafe { host().ok_or("native device")?.device.GetDeviceRemovedReason() }.is_err() {
        return Err("raw owner probe device removed".into());
    }
    println!("PC_NATIVE_RAW_OWNER_PROBE PASS: raw SRV/UAV, structured SRV/UAV and typed SRV retain original allocation; five immutable extents; zero exact allocations");
    Ok(())
}

/// Verify the same exact backing selection for typed and raw views on a
/// small native heap, independent of global bindless heap capacity.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_portable_twin_probe(
    original: &std::sync::Arc<crate::shadow::Shadow>,
    base: u64,
    owner: usize,
) -> Result<(), String> {
    pc_native_raw_owner_probe(original, base, owner)?;
    let host = host().ok_or("native device")?;
    let start = base.checked_add(4).ok_or("fixture address")?;
    let len = 64;
    let kind = (0, false, DXGI_FORMAT_R32_UINT.0 as u32);
    if crate::resource::pc_native_profile::enabled() {
        let start = base.checked_add(16).ok_or("direct fixture address")?;
        let direct = super::view_shape::view_home_for(original.clone(), start, len, kind, true)
            .ok_or("direct native typed/raw view")?;
        let span = direct.native_span(start, len).ok_or("direct view span")?;
        let plan = super::view_shape::native_primary(
            span.offset, span.len, kind.0, kind.1, kind.2, direct.width(),
        ).ok_or("direct view geometry")?;
        if !std::sync::Arc::ptr_eq(&direct, original)
            || direct.buffer != original.buffer
            || plan.first.checked_mul(4) != Some(span.offset)
            || plan.count != 16
        {
            return Err("direct native view allocated an unnecessary backing".into());
        }
        println!("PC_DIRECT_VIEW_OWNER: aligned typed/raw geometry retains original D3D12 resource");
    }
    if scarlett_shader::emit::native_view_extents() {
        let home = super::view_shape::view_home_for(original.clone(), start, len, kind, true)
            .ok_or("native typed owner")?;
        let span = home.native_span(start, len).ok_or("native typed span")?;
        let typed = super::view_shape::native_primary(
            span.offset, span.len, kind.0, kind.1, kind.2, home.width(),
        ).ok_or("native typed geometry")?;
        let raw = super::view_shape::native_primary(
            span.offset, span.len, 0, true, DXGI_FORMAT_R32_TYPELESS.0 as u32, home.width(),
        ).ok_or("native bounded raw geometry")?;
        if !std::sync::Arc::ptr_eq(&home, original)
            || typed.raw || typed.first.checked_mul(4) != Some(span.offset)
            || !raw.raw || span.offset.checked_sub(raw.first * 4) != Some(4)
            || u64::from(raw.count) * 4 != span.len + 4
        {
            return Err("native typed/raw views require an independent allocation".into());
        }
        // The production virtualized SRV/UAV path was exercised above,
        // including immutable slot extents and actual GPU fence retention.
        println!("PC_PORTABLE_TWIN_PROBE PASS: native slot bounds retain original owner, no compatibility twin allocation");
        return Ok(());
    }
    let home = super::view_shape::view_home_for(original.clone(), start, len, kind, true)
        .ok_or("portable twin backing allocation")?;
    let again = super::view_shape::view_home_for(original.clone(), start, len, kind, true)
        .ok_or("portable twin backing reuse")?;
    let span = home
        .native_span(start, len)
        .ok_or("portable twin backing")?;
    if !std::sync::Arc::ptr_eq(&home, &again)
        || span.offset != 0
        || original
            .native_span(start, len)
            .is_none_or(|s| s.offset.is_multiple_of(16))
    {
        return Err("portable twin selection did not choose stable aligned range".into());
    }
    let heap = HostHeap::new(false, 4).ok_or("portable twin heap")?;
    let first = heap.dynamic(2).ok_or("portable twin slots")?;
    let at = heap.at(first).ok_or("typed native slot")?;
    let twin = heap.at(first + 1).ok_or("raw native slot")?;
    let typed = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: 16,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    };
    unsafe {
        host.device
            .CreateShaderResourceView(&home.buffer, Some(&typed), at);
    }
    heap.keep(first, Some(home.buffer.clone()));
    let (word, count, bias) = super::buffer_view_factory::twin_window(
        DXGI_FORMAT_R32_UINT,
        0,
        16,
        0,
        false,
        home.width(),
    )
    .ok_or("portable twin geometry")?;
    if word != 0 || count != 16 || bias != 0 || !heap.raw_at(first + 1, &home.buffer, 0, len) {
        return Err("portable twin descriptor geometry".into());
    }
    let _ = twin;
    use windows::core::Interface;
    if [first, first + 1].into_iter().any(|slot| {
        heap.kept_in(slot)
            .is_none_or(|b| b.as_raw() != home.buffer.as_raw())
    }) {
        return Err("portable twin backing ownership".into());
    }
    heap.release(heap.id(), first, 2);
    if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
        return Err("portable twin device removed".into());
    }
    println!(
        "PC_PORTABLE_TWIN_PROBE PASS: stable exact backing, typed/raw SRV, no opaque descriptor mutation"
    );
    Ok(())
}


#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_rgb32_srv_retains_original_allocation() {
    use scarlett_shader::emit::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER, SLOT_RAW_PACKED_SHIFT, VIEW_INTEGER, VIEW_SIGNED};
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version, &path).expect("selected Agility SDK");
    assert_eq!(crate::device::enable_pc_capabilities(), crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(), crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(), crate::object::S_OK);
    probe_view_limit();
    assert!(scarlett_shader::emit::native_view_extents());
    let fixture = crate::upload::PendingReserve::new(1 << 16).unwrap();
    let address = fixture.address() as u64;
    let owner = address as usize;
    struct Registration(usize, u64);
    impl Drop for Registration {
        fn drop(&mut self) { crate::shadow::unregister(self.0, self.1); }
    }
    crate::shadow::register(owner, address, 1 << 16);
    let _registration = Registration(owner, address);
    let original = crate::shadow::find_registered(owner, address, 1 << 16).unwrap();
    let heap = HostHeap::new(false, 4).unwrap();
    assert!(heap.is_virtualized());
    let before = crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed);
    let mut retained = Vec::new();
    for (format, kind) in [
        (DXGI_FORMAT_R32G32B32_FLOAT, 0),
        (DXGI_FORMAT_R32G32B32_UINT, VIEW_INTEGER),
        (DXGI_FORMAT_R32G32B32_SINT, VIEW_INTEGER | VIEW_SIGNED),
    ] {
        for bias in [4u64, 8, 16, 20, 28, 32] {
            let at = address + bias;
            let home = super::view_shape::view_home_for_access(
                original.clone(), at, 24, (0, false, format.0 as u32), false, true,
            ).unwrap();
            assert!(std::sync::Arc::ptr_eq(&original, &home));
            let expected = SLOT_RGB32_RAW | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 };
            assert!(heap.publish_guest(0, 12 | kind, |slot| {
                let mut extent = [0; 2];
                let kept = super::buffer_view_factory::buffer_srv(
                    None, at, 24,
                    D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: 0, NumElements: 2, StructureByteStride: 0,
                                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                            },
                        },
                    }, heap.at(slot)?, None, &mut extent,
                )?;
                assert_eq!(extent, [expected | (bias % 16) as u32, 24]);
                assert_eq!(kept.as_ref(), Some(&original.buffer));
                heap.put(slot);
                heap.write_extent(slot, extent);
                Some(kept)
            }));
            retained.push(heap.guest_mapping().unwrap());
        }
    }
    assert_eq!(crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed), before);
    assert!(unsafe { host().unwrap().device.GetDeviceRemovedReason() }.is_ok());
    println!("PC_RGB32_DESCRIPTOR_OWNER PASS: 18 native SRV publications, same DEFAULT resource, zero exact allocations");
    let mut cases = 0;
    for (format, kind, unit) in [
        (DXGI_FORMAT_R32G32_FLOAT, 0, 8u64),
        (DXGI_FORMAT_R32G32_UINT, VIEW_INTEGER, 8),
        (DXGI_FORMAT_R32G32_SINT, VIEW_INTEGER | VIEW_SIGNED, 8),
        (DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16),
        (DXGI_FORMAT_R32G32B32A32_UINT, VIEW_INTEGER, 16),
        (DXGI_FORMAT_R32G32B32A32_SINT, VIEW_INTEGER | VIEW_SIGNED, 16),
        (DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 8),
        (DXGI_FORMAT_R16G16B16A16_UNORM, 0, 8),
        (DXGI_FORMAT_R16G16B16A16_UINT, VIEW_INTEGER, 8),
        (DXGI_FORMAT_R16G16B16A16_SNORM, 0, 8),
        (DXGI_FORMAT_R16G16B16A16_SINT, VIEW_INTEGER | VIEW_SIGNED, 8),
    ] {
        for bias in (4..32u64).step_by(4).filter(|at| at % unit != 0) {
            let at = address + bias;
            let len = unit * 2;
            let packed_tag = if (10..=14).contains(&format.0) { (format.0 as u32) << SLOT_RAW_PACKED_SHIFT } else { 0 };
            let expected = SLOT_RGB32_RAW | packed_tag | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 };
            for srv in [true, false] {
                let home = super::view_shape::view_home_for_access(
                    original.clone(), at, len, (0, false, format.0 as u32), false, srv,
                ).unwrap();
                assert!(std::sync::Arc::ptr_eq(&original, &home));
                assert!(heap.publish_guest(0, unit as u32 | kind, |slot| {
                    let mut extent = [0; 2];
                    let kept = if srv {
                        super::buffer_view_factory::buffer_srv(
                            None, at, len,
                            D3D12_SHADER_RESOURCE_VIEW_DESC {
                                Format: format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_SRV {
                                        FirstElement: 0, NumElements: 2, StructureByteStride: 0,
                                        Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                                    },
                                },
                            }, heap.at(slot)?, None, &mut extent,
                        )?
                    } else {
                        super::buffer_view_factory::buffer_uav(
                            None, at, len,
                            D3D12_UNORDERED_ACCESS_VIEW_DESC {
                                Format: format, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                                    Buffer: D3D12_BUFFER_UAV {
                                        FirstElement: 0, NumElements: 2, StructureByteStride: 0,
                                        CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                                    },
                                },
                            }, heap.at(slot)?, None, &mut extent,
                        )?
                    };
                    assert_eq!(extent, [expected | (bias % 16) as u32, len as u32]);
                    assert_eq!(kept.as_ref(), Some(&original.buffer));
                    heap.put(slot);
                    heap.write_extent(slot, extent);
                    Some(kept)
                }));
                retained.push(heap.guest_mapping().unwrap());
                cases += 1;
            }
        }
    }
    assert_eq!(crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed), before);
    assert!(unsafe { host().unwrap().device.GetDeviceRemovedReason() }.is_ok());
    println!("PC_VECTOR32_PACKED_RGBA16_DESCRIPTOR_OWNER PASS: {cases} native SRV/UAV publications, same DEFAULT resource, zero exact allocations");

    let mut rgb32_uavs = 0;
    for (format, kind) in [
        (DXGI_FORMAT_R32G32B32_FLOAT, 0),
        (DXGI_FORMAT_R32G32B32_UINT, VIEW_INTEGER),
        (DXGI_FORMAT_R32G32B32_SINT, VIEW_INTEGER | VIEW_SIGNED),
    ] {
        for bias in (0..32u64).step_by(4) {
            let at = address + bias;
            let len = 24;
            let expected = SLOT_RGB32_RAW | if kind & VIEW_INTEGER != 0 { SLOT_RGB32_INTEGER } else { 0 };
            let plan = super::view_shape::native_primary_for_access(bias, len, 0, false, format.0 as u32, original.width(), false).unwrap();
            assert!(plan.raw);
            assert!(std::sync::Arc::ptr_eq(&original, &super::view_shape::view_home_for_access(
                original.clone(), at, len, (0, false, format.0 as u32), false, false,
            ).unwrap()));
            assert!(heap.publish_guest(0, 12 | kind, |slot| {
                let mut extent = [0; 2];
                let kept = super::buffer_view_factory::buffer_uav(
                    None, at, len,
                    D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                FirstElement: 0, NumElements: 2, StructureByteStride: 0,
                                CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                            },
                        },
                    }, heap.at(slot)?, None, &mut extent,
                )?;
                assert_eq!(extent, [expected | (bias % 16) as u32, len as u32]);
                assert_eq!(kept.as_ref(), Some(&original.buffer));
                heap.put(slot);
                heap.write_extent(slot, extent);
                Some(kept)
            }));
            retained.push(heap.guest_mapping().unwrap());
            rgb32_uavs += 1;
        }
    }
    assert_eq!(crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed), before);
    assert!(unsafe { host().unwrap().device.GetDeviceRemovedReason() }.is_ok());
    println!("PC_RGB32_RAW_UAV_OWNER PASS: {rgb32_uavs} RAW UAVs on the same local resource, zero exact allocations");

    // The device decides which typed buffer formats it supports. Verify
    // all dword-aligned coordinates previously eligible for an exact copy.
    // The native metadata ABI must express every such legal typed view
    // on the original allocation, not just the vector formats above.
    let device = &host().unwrap().device;
    let mut geometries = 0usize;
    for format in 1..=191u32 {
        let Some((unit, 1)) = crate::resource::element(format) else { continue; };
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: DXGI_FORMAT(format as i32), ..Default::default()
        };
        if unsafe { device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut support).cast(),
            std::mem::size_of_val(&support) as u32,
        ) }.is_err() || support.Support1.0 & D3D12_FORMAT_SUPPORT1_BUFFER.0 == 0 {
            continue;
        }
        let len = 2 * unit;
        for srv in [true, false] {
            let needed = if srv { D3D12_FORMAT_SUPPORT1_SHADER_LOAD } else { D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW };
            if support.Support1.0 & needed.0 == 0 { continue; }
            if !super::buffer_view_factory::buffer_view_ok(DXGI_FORMAT(format as i32), 0, 2, 0, false, original.width()) {
                continue;
            }
            for bias in (0..256u64).step_by(4) {
                let plan = super::view_shape::native_primary_for_access(bias, len, 0, false, format, original.width(), srv);
                assert!(plan.is_some(), "legal native typed view lacks a no-copy representation: format={format}, srv={srv}, bias={bias}, len={len}");
                geometries += 1;
            }
        }
    }
    for stride in (4..=2048u32).step_by(4) {
        for bias in (0..32u64).step_by(4) {
            for srv in [true, false] {
                assert!(super::view_shape::native_primary_for_access(bias, 2 * u64::from(stride), stride, false, 0, original.width(), srv).is_some());
                geometries += 1;
            }
        }
    }
    for bias in (0..256u64).step_by(4) {
        for srv in [true, false] {
            assert!(super::view_shape::native_primary_for_access(bias, 64, 0, true, DXGI_FORMAT_R32_TYPELESS.0 as u32, original.width(), srv).is_some());
            geometries += 1;
        }
    }
    assert_eq!(crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed), before);
    println!("PC_NO_COPY_DESCRIPTOR_GEOMETRY PASS: {geometries} legal typed, structured and raw geometries, no exact allocation");
    // A genuinely unrepresentable descriptor must not allocate a second
    // backing; even a direct request to the old cache must be refused.
    assert!(super::view_shape::view_home_for_access(
        original.clone(), address + 2, 24, (0, false, 6), false, true,
    ).is_none());
    assert!(crate::shadow::exact(&original, address + 4, 24).is_none());
    assert_eq!(crate::shadow::OWN_MADE.load(std::sync::atomic::Ordering::Relaxed), before);
    println!("PC_NATIVE_EXACT_FALLBACK_DISABLED PASS: invalid geometry and legacy allocation request rejected without a copy");
    drop(retained);
}


#[cfg(all(test,feature="diagnostics"))]
#[test]
#[ignore="native GTX bindless constant windows and null texture acceptance"]
fn native_unaligned_constants_and_null_textures_publish_and_execute() {
    use scarlett_shader::emit::{ROOT_CBV_SPACE,SLOT_STRIDES,SLOT_CONSTANTS,GUEST_VIEW_MAPPING_SLOT};
    let version=std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path=std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version,&path).unwrap();
    scarlett_core::logging::init("info");
    assert_eq!(crate::device::enable_pc_capabilities(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(),crate::object::S_OK);
    probe_view_limit();
    assert!(scarlett_shader::emit::native_view_extents());
    let h=host().unwrap();
    let device=&h.device;
    let memory=crate::upload::PendingReserve::new(65536).unwrap();
    let address=memory.address() as u64;
    let owner=address as usize;
    struct Registration(usize,u64);
    impl Drop for Registration {fn drop(&mut self){crate::shadow::unregister(self.0,self.1);}}
    unsafe{
        for i in 0..16384u32 { ((address as *mut u32).add(i as usize)).write(0x12340000|i); }
    }
    crate::shadow::register(owner,address,65536);
    let _reg=Registration(owner,address);
    let original=crate::shadow::find_registered(owner,address,65536).unwrap();
    const GUEST:u32=1_245_184;
    #[repr(C)] struct HeapInput{desc:[u32;4],placement:[u64;2]}
    let input=HeapInput{desc:[0,GUEST,1,0],placement:[0,0]};
    let iid=crate::object::guid(0x8efb471d,0x616c,0x4f49,[0x90,0xf7,0x12,0x7b,0xb7,0x63,0xfa,0x51]);
    let mut title=std::ptr::null();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null(),(&raw const input.desc).cast(),&iid,&mut title),crate::object::S_OK);
    let guest=crate::descriptor::heap(title);
    let heap=guest.host_lease().unwrap();
    assert!(heap.is_virtualized());
    let before=crate::shadow::OWN_MADE.load(Ordering::Relaxed);
    // Stress actual guest record publication, including every dword
    // alignment and the 16/128/480-byte sizes seen in the last crash.
    const BASE:u32=900000;
    for i in 0..4096u32{
        let at=address+4*u64::from(i);
        let size=[16,128,480,3453,15,17,19][i as usize%7];
        let handle=guest.handle(BASE+i).unwrap();
        crate::descriptor::create_cbv(std::ptr::null(),&[at as u32,(at>>32) as u32,size,0],handle);
        assert!(heap.mirror(BASE+i,handle,true).is_some(),"CBV {i} publication");
        assert_eq!(heap.kept_guest(BASE+i).as_ref(),Some(&original.buffer));
    }
    assert!(heap.failed_guest_indices().is_empty());
    assert_eq!(crate::shadow::OWN_MADE.load(Ordering::Relaxed),before);
    let texture_srv=[42,4,5768,0,0,0,0,0,0,0];
    let texture_uav=[42,8,0,0,0,0,0,0,0,0];
    let srv=guest.handle(BASE+4096).unwrap();let uav=guest.handle(BASE+4097).unwrap();
    crate::descriptor::create_srv(std::ptr::null(),std::ptr::null(),&texture_srv,srv);
    crate::descriptor::create_uav(std::ptr::null(),std::ptr::null(),std::ptr::null(),&texture_uav,uav);
    assert!(heap.mirror(BASE+4096,srv,true).is_some());
    assert!(heap.mirror(BASE+4097,uav,true).is_some());
    assert!(heap.failed_guest_indices().is_empty());
    assert!(heap.guest_mapping().is_some());
    // Actual translator's scalar instructions, including bounds checks,
    // execute via the normal virtual mapping and physical metadata.
    let mut shader=scarlett_shader::emit::native_constant_heap_probe();
    assert!(shader.root_cbvs.is_empty() && shader.root_uavs.is_empty());
    assert!(shader.root_srvs.contains(&SLOT_STRIDES));
    assert!(shader.root_srvs.contains(&GUEST_VIEW_MAPPING_SLOT));
    let mut validator=scarlett_shader::emit::validator::Validator::load(
        scarlett_shader::emit::validator::Validator::default_path().as_deref()).unwrap();
    validator.validate(&mut shader.dxil).unwrap();
    let mut params=vec![D3D12_ROOT_PARAMETER1{
        ParameterType:D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        ShaderVisibility:D3D12_SHADER_VISIBILITY_ALL,
        Anonymous:D3D12_ROOT_PARAMETER1_0{Constants:D3D12_ROOT_CONSTANTS{
            ShaderRegister:0,RegisterSpace:0,Num32BitValues:shader.user_data_dwords()}},
    }];
    for &slot in &shader.root_srvs{
        params.push(D3D12_ROOT_PARAMETER1{
            ParameterType:D3D12_ROOT_PARAMETER_TYPE_SRV,ShaderVisibility:D3D12_SHADER_VISIBILITY_ALL,
            Anonymous:D3D12_ROOT_PARAMETER1_0{Descriptor:D3D12_ROOT_DESCRIPTOR1{
                ShaderRegister:u32::from(slot),RegisterSpace:ROOT_CBV_SPACE,Flags:D3D12_ROOT_DESCRIPTOR_FLAG_NONE}},
        });
    }
    let (root,_)=crate::pipeline::host::root_signature(device,&params,&[],true).unwrap();
    let mut desc=D3D12_COMPUTE_PIPELINE_STATE_DESC{
        pRootSignature:std::mem::ManuallyDrop::new(Some(root.clone())),
        CS:D3D12_SHADER_BYTECODE{pShaderBytecode:shader.dxil.as_ptr().cast(),BytecodeLength:shader.dxil.len()},..Default::default()
    };
    let pso:ID3D12PipelineState=unsafe{device.CreateComputePipelineState(&desc)}.unwrap();
    unsafe{std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);}
    let mut tested=0;
    for i in [0u32,3,4,5,6,9,63,66,4095]{
        let (output,data)=h.shared_buffer(256).unwrap();
        let out_slot=GUEST-1;
        assert!(heap.publish_guest(out_slot,1,|slot|{
            if !heap.raw_uav_at(slot,&output,0,256){return None;}
            heap.write_extent(slot,[0,256]);
            Some(Some(output.clone()))
        }));
        let mapping=heap.guest_mapping().unwrap();
        let list=h.new_list().unwrap();
        list.keep_descriptor_heap(&heap);
        list.keep_guest_mapping(&mapping);
        list.keep(&root);list.keep(&pso);list.keep(&output);
        original.refresh(&list,address,65536);
        let mut ud=vec![0u32;shader.user_data_dwords() as usize];
        for u in &shader.user_data{
            ud[u.index as usize]=match (u.root,u.dword){
                (scarlett_shader::native::RootType::Constants,0)=>BASE+i,
                (scarlett_shader::native::RootType::Constants,1)=>out_slot,
                _=>0,
            };
        }
        unsafe{
            std::ptr::write_bytes(data,0xee,256);
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRoot32BitConstants(0,ud.len() as u32,ud.as_ptr().cast(),0);
            for (p,&slot) in shader.root_srvs.iter().enumerate(){
                let gpu=match slot{
                    SLOT_STRIDES=>heap.strides_buffer().unwrap().GetGPUVirtualAddress(),
                    GUEST_VIEW_MAPPING_SLOT=>mapping.gpu,
                    _=>panic!("unexpected root {slot}"),
                };
                list.list.SetComputeRootShaderResourceView(p as u32+1,gpu);
            }
            list.list.Dispatch(1,1,1);
            list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COMMON)]);
        }
        list.close();h.execute_sync_internal(&list);
        let got=unsafe{std::slice::from_raw_parts(data.cast::<u32>(),3)};
        let size=[16u32,128,480,3453,15,17,19][i as usize%7];
        let expected=[0u32,12,16].map(|off|if off+4<=size{0x12340000|(i+off/4)}else{0});
        assert_eq!(got,expected,"real lowered scalar reads, slot {i} size {size}");
        tested+=3;
    }
    assert!(unsafe{device.GetDeviceRemovedReason()}.is_ok());
    // In addition to successful bindless publication, exercise the two
    // exact null texture dimensions from the crash in a real dispatch.
    let first=heap.dynamic(2).unwrap();
    assert!(heap.make_at(first,&View::Shader(0,Some(texture_srv))));
    assert!(heap.make_at(first+1,&View::Unordered(0,0,Some(texture_uav))));
    let code=crate::host::compile(r#"
Texture2D<uint> src : register(t0);
RWTexture3D<uint> dst : register(u0);
RWByteAddressBuffer result : register(u1);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1)")]
[numthreads(1,1,1)] void main(){
    result.Store(0,src.Load(int3(0,0,0)));
    dst[uint3(0,0,0)]=0x12345678;
    DeviceMemoryBarrier();
    result.Store(4,dst[uint3(0,0,0)]);
    result.Store(8,0x46000001);
}
"#,windows::core::s!("main"),windows::core::s!("cs_5_1")).unwrap();
    let null_root:ID3D12RootSignature=unsafe{device.CreateRootSignature(0,&code)}.unwrap();
    let mut desc=D3D12_COMPUTE_PIPELINE_STATE_DESC{
        pRootSignature:std::mem::ManuallyDrop::new(Some(null_root.clone())),
        CS:D3D12_SHADER_BYTECODE{pShaderBytecode:code.as_ptr().cast(),BytecodeLength:code.len()},..Default::default()};
    let null_pso:ID3D12PipelineState=unsafe{device.CreateComputePipelineState(&desc)}.unwrap();
    unsafe{std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);}
    let (output,data)=h.shared_buffer(256).unwrap();
    let list=h.new_list().unwrap();
    list.keep_descriptor_heap(&heap);list.keep(&output);list.keep(&null_root);list.keep(&null_pso);
    unsafe{
        std::ptr::write_bytes(data,0xee,256);
        list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.list.SetComputeRootSignature(&null_root);
        list.list.SetPipelineState(&null_pso);
        list.list.SetComputeRootDescriptorTable(0,heap.gpu_handle(first).unwrap());
        list.list.SetComputeRootDescriptorTable(1,heap.gpu_handle(first+1).unwrap());
        list.list.SetComputeRootUnorderedAccessView(2,output.GetGPUVirtualAddress());
        list.list.Dispatch(1,1,1);
        list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.close();h.execute_sync_internal(&list);
    assert_eq!(unsafe{std::slice::from_raw_parts(data.cast::<u32>(),3)},[0,0,0x46000001]);
    heap.release(heap.id(),first,2);
    assert!(heap.failed_guest_indices().is_empty());
    assert!(unsafe{device.GetDeviceRemovedReason()}.is_ok());
    println!("PASS46_CONSTANT_WINDOWS_GPU published=4096 failed=0 translated_values={tested} texture_nulls=2 no_extra_backing=true");
}


#[cfg(all(test,feature="diagnostics"))]
#[test]
#[ignore="native GTX replay of empty placed records from Pass 46"]
fn native_empty_placed_records_do_not_poison_heap_or_streaming() {
    let version=std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path=std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version,&path).unwrap();
    scarlett_core::logging::init("info");
    assert_eq!(crate::device::enable_pc_capabilities(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(),crate::object::S_OK);
    probe_view_limit();
    assert!(scarlett_shader::emit::native_view_extents());
    let h=host().unwrap();
    let device=&h.device;
    #[repr(C)] struct HeapInput{desc:[u32;4],placement:[u64;2]}
    let input=HeapInput{desc:[0,1_245_184,1,0],placement:[0,0]};
    let iid=crate::object::guid(0x8efb471d,0x616c,0x4f49,[0x90,0xf7,0x12,0x7b,0xb7,0x63,0xfa,0x51]);
    let mut title=std::ptr::null();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null(),(&raw const input.desc).cast(),&iid,&mut title),crate::object::S_OK);
    let guest=crate::descriptor::heap(title);
    let heap=guest.host_lease().unwrap();
    assert!(heap.is_virtualized());
    let before=PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed);
    let copies_before=crate::shadow::OWN_MADE.load(Ordering::Relaxed);
    let texture=|format:u32|{
        View::Placed(false,[3,13,0,0,512,0,256,458753,format,1,0,261,3145728,32764],
            [format,4,5768,0,0,15,0,0,0,0,0,0,0,0,0,3])
    };
    let buffer=View::Placed(true,[1,13,0,0,0,0,1,65537,0,1,0,1,131076,32764],
        [0,1,0,0,0,16,0,0,0,32764,1084210816,0,0,0,0,13]);
    // Exact address-zero, positive-size raw SRV from the world log.
    let unbacked=View::Placed(false,[1,0,0,0,288,0,1,65537,0,1,0,1,0,0],
        [39,1,5768,0,0,0,72,0,1,0,0,0,22,0,0,0]);
    let start=900000;
    let began=std::time::Instant::now();
    for i in 0..4096u32 {
        let v=match i%3 {
            0=>texture([72,78,80,83,98,99][(i/3) as usize%6]),
            1=>buffer.clone(),
            _=>unbacked.clone(),
        };
        assert!(empty_placed_view(&v).is_some());
        assert!(!is_texture_view(&v));
        assert!(buffer_copy(&v).is_none());
        let index=start+i;
        let handle=guest.handle(index).unwrap();
        crate::descriptor::record(handle,v);
        assert!(heap.mirror(index,handle,true).is_some(),"placed placeholder {index}");
        assert!(heap.kept_guest(index).is_none(),"no backing allocation");
    }
    let mapping=heap.guest_mapping().expect("all real descriptors remain eligible for binding");
    assert!(heap.failed_guest_indices().is_empty());
    assert!(heap.buffer_slots().is_empty());
    assert!(heap.texture_slots_all_due(u64::MAX).is_empty());
    assert_eq!(PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),before);
    assert_eq!(crate::shadow::OWN_MADE.load(Ordering::Relaxed),copies_before);
    let list=h.new_list().unwrap();
    for _ in 0..65536 {heap.retry_failed_guests(guest,&list);}
    assert!(std::sync::Arc::ptr_eq(&mapping,&heap.guest_mapping().unwrap()));
    // A real nonempty view must not be reclassified just because it has
    // the same shape as a placeholder or has a misaligned address.
    let mut actual=texture(98);
    if let View::Placed(_,_,ref mut d)=actual{d[10]=0x10000;}
    assert!(empty_placed_view(&actual).is_none());
    assert!(is_texture_view(&actual));
    let mut real_buffer=buffer.clone();
    if let View::Placed(_,ref mut r,_)=real_buffer{r[4]=64;}
    assert!(empty_placed_view(&real_buffer).is_none());
    let mut invalid_nonzero=unbacked.clone();
    if let View::Placed(_,_,ref mut d)=invalid_nonzero{d[10]=7;d[11]=13;}
    assert!(empty_placed_view(&invalid_nonzero).is_none());
    // A real descriptor at the same slot must replace the null when
    // backing becomes available. The old snapshot remains valid.
    let memory=crate::upload::PendingReserve::new(65536).unwrap();
    let addr=memory.address() as u64;
    let owner=addr as usize;
    crate::shadow::register(owner,addr,65536);
    let mut backed=unbacked.clone();
    if let View::Placed(_,_,ref mut d)=backed{d[10]=addr as u32;d[11]=(addr>>32) as u32;}
    assert!(empty_placed_view(&backed).is_none());
    let slot=start+2;let handle=guest.handle(slot).unwrap();
    crate::descriptor::record(handle,backed);
    assert!(heap.mirror(slot,handle,true).is_some());
    assert!(heap.kept_guest(slot).is_some());
    assert!(heap.failed_guest_indices().is_empty());
    assert!(!std::sync::Arc::ptr_eq(&mapping,&heap.guest_mapping().unwrap()));
    crate::descriptor::record(handle,unbacked.clone());
    assert!(heap.mirror(slot,handle,true).is_some());
    crate::shadow::unregister(owner,addr);
    // Use the exact BC7 SRV and structured UAV forms in a physical dispatch.
    // The structured null uses the native RAW representation and zero
    // logical extent, as do the title's translated shaders.
    let first=heap.dynamic(2).unwrap();
    assert!(heap.make_at(first,&texture(98)));
    assert!(heap.make_at(first+1,&buffer));
    let code=crate::host::compile(r#"
Texture2D<float4> src:register(t0);
SamplerState samp:register(s0);
RWByteAddressBuffer dst:register(u0);
RWByteAddressBuffer result:register(u1);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), StaticSampler(s0)")]
[numthreads(1,1,1)] void main() {
    result.Store4(0,asuint(src.SampleLevel(samp,float2(0.5,0.5),0)));
    dst.Store(0,0x12345678);
    DeviceMemoryBarrier();
    result.Store(16,dst.Load(0));
    result.Store(20,0x47000001);
}
"#,windows::core::s!("main"),windows::core::s!("cs_5_1")).unwrap();
    let root:ID3D12RootSignature=unsafe{device.CreateRootSignature(0,&code)}.unwrap();
    let mut desc=D3D12_COMPUTE_PIPELINE_STATE_DESC{
        pRootSignature:std::mem::ManuallyDrop::new(Some(root.clone())),
        CS:D3D12_SHADER_BYTECODE{pShaderBytecode:code.as_ptr().cast(),BytecodeLength:code.len()},..Default::default()
    };
    let pso:ID3D12PipelineState=unsafe{device.CreateComputePipelineState(&desc)}.unwrap();
    unsafe{std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);}
    let (output,data)=h.shared_buffer(256).unwrap();
    list.keep_descriptor_heap(&heap);
    list.keep(&output);list.keep(&root);list.keep(&pso);
    unsafe {
        std::ptr::write_bytes(data,0xee,256);
        list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.list.SetComputeRootSignature(&root);
        list.list.SetPipelineState(&pso);
        list.list.SetComputeRootDescriptorTable(0,heap.gpu_handle(first).unwrap());
        list.list.SetComputeRootDescriptorTable(1,heap.gpu_handle(first+1).unwrap());
        list.list.SetComputeRootUnorderedAccessView(2,output.GetGPUVirtualAddress());
        list.list.Dispatch(1,1,1);
        list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.close();h.execute_sync_internal(&list);
    assert_eq!(unsafe{std::slice::from_raw_parts(data.cast::<u32>(),6)},[0,0,0,0,0,0x47000001]);
    heap.release(heap.id(),first,2);
    assert!(unsafe{device.GetDeviceRemovedReason()}.is_ok());
    println!("PASS47_EMPTY_PLACED_GPU published=4096 failed=0 stream_queue=0 buffer_queue=0 retry_binds=65536 same_mapping=true no_backing=true gpu_readback=true elapsed_ms={}",began.elapsed().as_millis());
}
