//! Conservative reuse of single-CBV tables within one recording.
//! No alias is kept across a replay, a changed epoch or an intervening
//! deferred operation. The original slot and its fill remain owned once.
use super::*;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TABLE_CBV_ALIAS").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy)]
pub(super) struct CbvAlias {
    pub(super) heap: u64,
    pub(super) words: [u32; 3],
    pub(super) epoch: u64,
    pub(super) first: u32,
    pub(super) address: u64,
    pub(super) size: u32,
}
impl CbvAlias {
    pub(super) fn matches(&self, heap: u64, words: [u32; 3], epoch: u64) -> bool {
        self.heap == heap && self.words == words && self.epoch == epoch
    }
    pub(super) fn eligible(group: &table_plan::TableGroup, n: u32) -> bool {
        n == 1 && group.single_cbv
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    /// Actual descriptor reads, not just allocator or hash equality.
    #[test]
    #[ignore = "native D3D12, fresh process; SCARLETT_TABLE_CBV_ALIAS=0 or 1"]
    fn native_cbv_alias_tables() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let h = crate::host::host().expect("native D3D12 host");
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                65536,
                MEM_RESERVE | MEM_COMMIT | 0x20_0000,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!memory.is_null());
        let src = memory as u64;
        unsafe {
            std::ptr::write_bytes(memory, 0, 65536);
            memory.cast::<u32>().write(0x12345678);
        }
        crate::shadow::register(0xcbc2, src, 65536);
        #[repr(C)]
        struct HeapInput {
            desc: [u32; 4],
            placement: [u64; 2],
        }
        let input = HeapInput {
            desc: [0, 128, 1, 0],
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
        let cbv = [src as u32, (src >> 32) as u32, 256, 0];
        for i in 0..128 {
            crate::descriptor::create_cbv(std::ptr::null(), &cbv, heap.handle(i).unwrap());
        }
        let plan = TablePlan::new(
            &[UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            }],
            &[],
        );
        let mut state = State::default();
        state.set_heaps(&[title]);
        let list = h.new_list().unwrap();
        let index = |state: &mut State, list: &HostList, i: u32| {
            state.set_table(true, 0, heap.handle(i).unwrap());
            let made = state.tables(list, &plan, true);
            let result = made.iter().find(|(slot, _)| *slot == 0).unwrap().1;
            assert_ne!(result, u32::MAX);
            result / 32
        };
        let start = std::time::Instant::now();
        let first = index(&mut state, &list, 0);
        let mut last = first;
        for i in 1..125 {
            last = index(&mut state, &list, i);
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let expected = if enabled() { 1 } else { 125 };
        assert_eq!(state.dynamic.len(), expected);
        assert_eq!(first == last, enabled());
        println!(
            "cbv_alias enabled={} requests=125 rebuilt={} ms={elapsed:.3}",
            enabled(),
            state.dynamic.len()
        );
        // A different deferred step, even with no epoch change, forces a new table.
        let (_, ptr) = list.scratch(256).unwrap();
        list.defer_fill(ptr, memory, 256);
        let after_fill = index(&mut state, &list, 125);
        assert_ne!(after_fill, last);
        list.changed_something();
        let after_epoch = index(&mut state, &list, 126);
        assert_ne!(after_epoch, after_fill);
        let other = src + 256;
        unsafe {
            (other as *mut u32).write(0x87654321);
        }
        crate::descriptor::create_cbv(
            std::ptr::null(),
            &[other as u32, (other >> 32) as u32, 256, 0],
            heap.handle(127).unwrap(),
        );
        let changed = index(&mut state, &list, 127);
        assert_ne!(changed, after_epoch);
        const SOURCE: &str = r#"
cbuffer C : register(b0) { uint value; };
RWByteAddressBuffer output : register(u0);
[RootSignature("DescriptorTable(CBV(b0)), UAV(u0)")]
[numthreads(1,1,1)] void main() {output.Store(0,value);}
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
                std::ptr::write_bytes(data, 0, 4);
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
        let a = record(&list, first);
        let b = record(&list, last);
        let c = record(&list, changed);
        let suffix = h.new_list().unwrap();
        state.replay(&suffix);
        let suffix_index = index(&mut state, &suffix, 0);
        assert_ne!(suffix_index, first);
        let d = record(&suffix, suffix_index);
        list.close();
        h.execute(&[&list]);
        assert_eq!(unsafe { a.1.cast::<u32>().read_unaligned() }, 0x12345678);
        assert_eq!(unsafe { b.1.cast::<u32>().read_unaligned() }, 0x12345678);
        assert_eq!(unsafe { c.1.cast::<u32>().read_unaligned() }, 0x87654321);
        unsafe {
            memory.cast::<u32>().write(0x10203040);
        }
        suffix.close();
        h.execute(&[&suffix]);
        assert_eq!(unsafe { d.1.cast::<u32>().read_unaligned() }, 0x10203040);
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        state.tables_done();
    }

    #[test]
    fn exact_record_heap_and_epoch_are_required() {
        let a = CbvAlias {
            heap: 7,
            words: [1, 2, 3],
            epoch: 17,
            first: 18,
            address: 0x1000,
            size: 256,
        };
        assert!(a.matches(7, [1, 2, 3], 17));
        assert!(!a.matches(8, [1, 2, 3], 17));
        assert!(!a.matches(7, [1, 2, 4], 17));
        assert!(!a.matches(7, [1, 2, 3], 18));
    }
}
