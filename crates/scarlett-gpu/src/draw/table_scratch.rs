//! Bounded scratch reservation for multiple inline CBVs in a fresh table.
//! Individual descriptors and deferred fills retain their original ordering.
use super::*;

const MAX_SLOTS: usize = 64;
const MAX_BYTES: u64 = 1 << 20;
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TABLE_SCRATCH_BATCH").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy)]
struct Range {
    words: [u32; 3],
    offset: u64,
}
struct Layout {
    ranges: [Option<Range>; MAX_SLOTS],
    bytes: u64,
    count: u64,
}
impl Layout {
    fn build(n: u32, mut get: impl FnMut(u32) -> Option<[u32; 3]>) -> Option<Self> {
        if !(2..=MAX_SLOTS as u32).contains(&n) {
            return None;
        }
        let mut layout = Self {
            ranges: [None; MAX_SLOTS],
            bytes: 0,
            count: 0,
        };
        for k in 0..n {
            let Some(words) = get(k) else {
                continue;
            };
            if !crate::descriptor::is_constant_record(words) {
                continue;
            }
            let Some(View::Constant(_, size)) = crate::descriptor::view_from_record(words) else {
                continue;
            };
            if size == 0 || size > 65536 {
                continue;
            }
            let offset = layout.bytes;
            layout.bytes = offset.checked_add(u64::from(size).next_multiple_of(256))?;
            if layout.bytes > MAX_BYTES {
                return None;
            }
            layout.ranges[k as usize] = Some(Range { words, offset });
            layout.count += 1;
        }
        (layout.count >= 2).then_some(layout)
    }
    fn offset(&self, k: u32, words: [u32; 3]) -> Option<u64> {
        let r = self.ranges.get(k as usize)?.as_ref()?;
        (r.words == words).then_some(r.offset)
    }
}

pub(super) struct Batch {
    layout: Layout,
    allocation: Option<(ID3D12Resource, u64, *mut u8)>,
    attempted: bool,
}
impl Batch {
    pub(super) fn plan(table: u64, n: u32) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let layout = Layout::build(n, |k| {
            crate::descriptor::record_at(table + u64::from(k) * 32)
        })?;
        Some(Self {
            layout,
            allocation: None,
            attempted: false,
        })
    }

    /// The caller has just captured the current record. If it differs from
    /// the preflight, or reservation failed, use the normal per-slot path.
    pub(super) fn take(
        &mut self,
        list: &HostList,
        k: u32,
        words: [u32; 3],
        profile: crate::prep_profile::Counters,
    ) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let offset = self.layout.offset(k, words)?;
        if !self.attempted {
            self.attempted = true;
            let _span = profile.span(PrepScope::RecordTableScratchBatch);
            self.allocation = list.scratch_held(self.layout.bytes);
            if self.allocation.is_some() {
                profile.add(PrepCounter::TableScratchBatches, 1);
                profile.add(PrepCounter::TableScratchBatchBytes, self.layout.bytes);
            } else {
                profile.add(PrepCounter::TableScratchBatchFailures, 1);
            }
        }
        let (buffer, base, data) = self.allocation.as_ref()?;
        profile.add(PrepCounter::TableScratchBatchSlots, 1);
        // Offsets and extents were validated before reserving this range.
        Some((
            buffer.clone(),
            base + offset,
            data.wrapping_add(offset as usize),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn record(address: u64, size: u32) -> [u32; 3] {
        let code = if size < 16384 {
            u64::from(size)
        } else {
            16384 | u64::from(size / 256)
        };
        let p = (code << 47) | address;
        [
            u32::from_le_bytes(*b"vVIE"),
            p as u32,
            (1 << 30) | (p >> 32) as u32,
        ]
    }
    #[test]
    #[ignore = "native D3D12 mixed table and compute readback"]
    fn native_mixed_scratch_batch() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let h = crate::host::host().expect("native D3D12");
        assert!(crate::prep_profile::enabled(), "enable prep counters");
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                65536,
                MEM_RESERVE | MEM_COMMIT | 0x20_0000,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!mem.is_null());
        let addr = mem as u64;
        unsafe {
            std::ptr::write_bytes(mem, 0, 65536);
            mem.cast::<u32>().write(0x12345678);
            mem.add(256).cast::<u32>().write(0x87654321);
            mem.add(4096).cast::<u32>().write(0x11223344);
        }
        crate::shadow::register(0xcbc3, addr, 65536);
        #[repr(C)]
        struct HeapInput {
            desc: [u32; 4],
            placement: [u64; 2],
        }
        let input = HeapInput {
            desc: [0, 192, 1, 0],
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
        let heap = crate::descriptor::heap(title);
        let native = heap.host().unwrap();
        let resource = [1, 0, 0, 0, 65536, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let ordinary = addr + 4096;
        let mut view = [0u32; 16];
        view[..10].copy_from_slice(&[39, 1, 5768, 0, 0, 0, 1, 0, 1, 0]);
        view[10] = ordinary as u32;
        view[11] = (ordinary >> 32) as u32;
        for i in 0..64 {
            for (slot, source, size) in [(0, addr, 256), (2, addr + 256, 512)] {
                crate::descriptor::create_cbv(
                    std::ptr::null(),
                    &[source as u32, (source >> 32) as u32, size, 0],
                    heap.handle(i * 3 + slot).unwrap(),
                );
            }
            crate::descriptor::create_placed_srv(
                std::ptr::null(),
                &resource,
                &view,
                heap.handle(i * 3 + 1).unwrap(),
            );
        }
        let used = |dword, kind| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: dword,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        let plan = TablePlan::new(
            &[
                used(0, ResourceType::Cbv),
                used(8, ResourceType::Srv),
                used(16, ResourceType::Cbv),
            ],
            &[],
        );
        let mut state = State::default();
        state.set_heaps(&[title]);
        let list = h.new_list().unwrap();
        let allocations = || crate::prep_profile::test_scope_calls(PrepScope::ScratchAllocate);
        let batches = || crate::prep_profile::test_count(PrepCounter::TableScratchBatches);
        let fills = || crate::prep_profile::test_count(PrepCounter::TableCbvFillsQueued);
        let before = (allocations(), batches(), fills());
        let start = std::time::Instant::now();
        let mut slots = Vec::new();
        for i in 0..64 {
            state.set_table(true, 0, heap.handle(i * 3).unwrap());
            let made = state.tables(&list, &plan, true);
            let offset = made.iter().find(|(slot, _)| *slot == 0).unwrap().1;
            assert_ne!(offset, u32::MAX);
            slots.push(offset / 32);
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let actual = (
            allocations() - before.0,
            batches() - before.1,
            fills() - before.2,
        );
        // Other scratch operations (e.g. SRV preparation) may also occur;
        // every CBV still receives its individual fill.
        assert_eq!(actual.1, if enabled() { 64 } else { 0 });
        assert_eq!(actual.2, 128);
        assert_eq!(actual.0, if enabled() { 64 } else { 128 });
        assert_eq!(state.dynamic.len(), 64);
        println!(
            "mixed_scratch enabled={} tables=64 reservations={} batches={} fills={} ms={elapsed:.3}",
            enabled(),
            actual.0,
            actual.1,
            actual.2
        );
        const SOURCE: &str = r#"
cbuffer A : register(b0) { uint a; };
cbuffer B : register(b1) { uint b; };
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer outbuf : register(u0);
[RootSignature("DescriptorTable(CBV(b0), SRV(t0), CBV(b1)), UAV(u0)")]
[numthreads(1,1,1)] void main() { outbuf.Store(0,a); outbuf.Store(4,src.Load(0)); outbuf.Store(8,b); }
"#;
        let code = crate::host::compile(
            SOURCE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .unwrap();
        let root: ID3D12RootSignature = unsafe { h.device.CreateRootSignature(0, &code) }.unwrap();
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let result = unsafe {
            h.device
                .CreateComputePipelineState::<ID3D12PipelineState>(&desc)
        };
        unsafe {
            std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
        }
        let pipeline = result.unwrap();
        let record = |list: &HostList, slot: u32| {
            let (out, data) = h.shared_buffer(256).unwrap();
            list.keep(&out);
            list.keep(&native.heap);
            list.keep(&root);
            list.keep(&pipeline);
            unsafe {
                std::ptr::write_bytes(data, 0, 12);
                list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pipeline);
                list.list
                    .SetComputeRootDescriptorTable(0, native.gpu_handle(slot).unwrap());
                list.list
                    .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.list.ResourceBarrier(&[crate::host::transition(
                    &out,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.list.Dispatch(1, 1, 1);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &out,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            (out, data)
        };
        let outputs: Vec<_> = slots.iter().map(|&slot| record(&list, slot)).collect();
        let suffix = h.new_list().unwrap();
        state.replay(&suffix);
        state.set_table(true, 0, heap.handle(0).unwrap());
        let next = state.tables(&suffix, &plan, true);
        let next = next.iter().find(|(slot, _)| *slot == 0).unwrap().1 / 32;
        assert_ne!(next, slots[0]);
        let after = record(&suffix, next);
        list.close();
        h.execute(&[&list]);
        for (_, ptr) in outputs {
            assert_eq!(
                unsafe { ptr.cast::<[u32; 3]>().read_unaligned() },
                [0x12345678, 0x11223344, 0x87654321]
            );
        }
        unsafe {
            mem.cast::<u32>().write(0xabcdef01);
            mem.add(256).cast::<u32>().write(0xabcdef02);
        }
        suffix.close();
        h.execute(&[&suffix]);
        assert_eq!(
            unsafe { after.1.cast::<[u32; 3]>().read_unaligned() },
            [0xabcdef01, 0x11223344, 0xabcdef02]
        );
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        state.tables_done();
    }

    #[test]
    fn layout_aligns_and_keeps_distinct_ranges() {
        let records = [
            record(0x1000, 1),
            [0; 3],
            record(0x2000, 257),
            record(0x1000, 1),
        ];
        let layout = Layout::build(4, |k| Some(records[k as usize])).unwrap();
        assert_eq!((layout.count, layout.bytes), (3, 1024));
        assert_eq!(layout.offset(0, records[0]), Some(0));
        assert_eq!(layout.offset(2, records[2]), Some(256));
        assert_eq!(layout.offset(3, records[3]), Some(768));
        assert_eq!(layout.offset(1, records[1]), None);
        assert_eq!(layout.offset(2, records[0]), None);
        assert!(Layout::build(1, |_| Some(records[0])).is_none());
        assert!(Layout::build(65, |_| Some(records[0])).is_none());
        assert!(Layout::build(17, |_| Some(record(0x1000, 65536))).is_none());
        assert!(Layout::build(4, |k| (k == 0).then_some(records[0])).is_none());
    }
}
