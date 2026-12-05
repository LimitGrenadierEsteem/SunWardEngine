//! table binding for State.
use super::*;
mod cache;

#[derive(Clone, Copy)]
struct SnapshotInput {
    group: usize,
    table: u64,
    heap: &'static crate::descriptor::Heap,
    host: &'static crate::descriptor::host::HostHeap,
}

impl State {
    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let profile = crate::prep_profile::counters();
        let _tables = profile.span(PrepScope::RecordTables);
        profile.add(PrepCounter::TableGroups, plan.groups.len() as u64);
        let mut made = Few::default();
        let mut fresh = [0u64; 4];
        let mut snapshots: Few<Option<SnapshotInput>, 16> = Few::default();
        let selected_slot =
            |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        let classification = crate::slow_profile::scope(
            "table_stage",
            "classify",
            plan.groups.len() as u64,
            "groups",
        );
        for (g, group) in plan.groups.iter().enumerate() {
            let slot = group.slot;
            // Validate every table before any direct mirror or raw record
            // read. Missing tables must not fall through to guest offsets.
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                once!(slot, compute, "descriptor table binding rejected: missing root table");
                made.push((slot, u32::MAX));
                return made;
            };
            let Some(heap) = self.heap_of(table) else {
                once!(slot, compute, table = format_args!("{table:#x}"), "descriptor table binding rejected: no guest heap");
                made.push((slot, u32::MAX));
                return made;
            };
            let Some(host) = heap.host() else {
                once!(slot, compute, "descriptor table binding rejected: no host heap");
                made.push((slot, u32::MAX));
                return made;
            };
            if group.declared_span(heap, host.count(), table).is_none() {
                once!(
                    slot,
                    "descriptor table is outside its guest heap or misaligned"
                );
                made.push((slot, u32::MAX));
                return made;
            }
            // A virtual guest table has no physical contiguity guarantee,
            // even when all of its guest indices are below one million.
            let needs_snapshot = !heap.samplers()
                && (group.has_cbv || !group.indexed.is_empty() || host.is_virtualized());
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
                snapshots.push(Some(SnapshotInput {
                    group: g,
                    table,
                    heap,
                    host,
                }));
            }
        }
        drop(classification);
        let direct = profile.span(PrepScope::RecordTableDirect);
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if !selected_slot(&fresh, group.slot) {
                profile.add(PrepCounter::TableDirectEntries, 1);
                self.table_entry(list, &group.entries[e], compute);
            }
        }
        drop(direct);
        // The entire declaration was validated before the direct pass.
        // State roots cannot change in table_entry (&self).
        let mut selected = std::mem::take(&mut self.table_selected);
        for input in snapshots.iter().flatten() {
            let SnapshotInput {
                group,
                table,
                heap,
                host,
            } = *input;
            let group = &plan.groups[group];
            let slot = group.slot;
            if !table_plan::selected_slots(&mut selected, &group.indexed, |index| {
                self.user_value(
                    compute,
                    index.constant_slot,
                    RootType::Constants,
                    index.constant_dword,
                )
            }) {
                once!(slot, compute, "descriptor table binding rejected: invalid indexed selection");
                made.push((slot, u32::MAX));
                continue;
            }
            let n = (group.max_dword / 8)
                .max(selected.last().copied().unwrap_or(0))
                .checked_add(1);
            let span = n.and_then(|n| {
                table_plan::checked_table_span(table, heap.start, host.count(), n, 32)
            });
            let (Some(n), Some(span)) = (n, span) else {
                once!(slot, compute, "descriptor table binding rejected: invalid selected span");
                made.push((slot, u32::MAX));
                continue;
            };
            host.observe_title_slot(span.end - 1);
            if n > host.dynamic_capacity() {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                made.push((slot, u32::MAX));
                continue;
            }
            // The table and what its entries hold (record words).
            let single_cbv = table_alias::CbvAlias::eligible(group, n);
            let captured = if single_cbv {
                crate::descriptor::record_at(table)
                    .filter(|&w| crate::descriptor::is_constant_record(w))
            } else {
                None
            };
            let key = {
                let _hash = profile.span(PrepScope::RecordTableHash);
                profile.add(PrepCounter::TableHashSlots, u64::from(n));
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(
                        captured
                            .unwrap_or_else(|| unsafe { (at as *const [u32; 3]).read_unaligned() }),
                    );
                }
                (host.id(), table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.

            if let Some(offset) = self.cached_table(
                list,
                plan,
                group,
                table,
                &key,
                captured.is_some(),
                &selected,
                profile,
            ) {
                made.push((slot, offset));
                continue;
            }
            let alias_words = captured.filter(|_| table_alias::enabled());
            if let Some(words) = alias_words {
                profile.add(PrepCounter::TableCbvAliasProbes, 1);
                if let Some(a) = self.last_cbv_alias
                    && a.matches(host.id(), words, list.epoch())
                    && list.last_constant_fill(
                        a.address,
                        a.size,
                        (std::ptr::from_ref(heap) as usize, a.first),
                    )
                {
                    if let Some(title) = heap.index(table).filter(|&i| i < host.count()) {
                        host.slot_tabled(title);
                    }
                    profile.add(PrepCounter::TableCbvAliasHits, 1);
                    made.push((slot, a.first * 32));
                    continue;
                }
            }
            profile.add(PrepCounter::TableCacheMisses, 1);
            profile.add(PrepCounter::TableDynamicSlotsRequested, u64::from(n));
            let _rebuild = profile.span(PrepScope::RecordTableRebuild);
            let first = {
                let _phase = crate::slow_profile::scope(
                    "table_stage",
                    "allocate_or_recover",
                    u64::from(n),
                    "slots",
                );
                let _allocate = profile.span(PrepScope::RecordDescriptorAllocate);
                host.dynamic(n).or_else(|| {
                    profile.add(PrepCounter::TableAllocationRetries, 1);
                    let _wait = profile.span(PrepScope::RecordDescriptorWait);
                    crate::host::recover_descriptor_slots(host, n)
                })
            };
            let Some(first) = first else {
                once!(slot, compute, n, capacity = host.dynamic_capacity(), "descriptor table binding rejected: dynamic slots unavailable after recovery");
                profile.add(PrepCounter::TableAllocationFailures, 1);
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            profile.add(PrepCounter::TableRebuilds, 1);
            profile.add(PrepCounter::TableRebuildCbv, u64::from(group.has_cbv));
            profile.add(PrepCounter::TableRebuildSingleCbv, u64::from(single_cbv));
            profile.add(PrepCounter::TableDynamicSlotsAllocated, u64::from(n));
            if !self.materialize_table(
                list,
                table_materialization::Materialization {
                    table,
                    heap,
                    host,
                    group,
                    first,
                    n,
                    selected: &selected,
                    alias_words,
                },
                profile,
            ) {
                once!(slot, compute, n, "descriptor table binding rejected: materialization failed");
                // No root table has been bound to this unpublished range.
                // Remove its only deferred slot users before returning the
                // reservation. Keep resource refreshes and scratch storage
                // alive; their lifetime is independent of these slots.
                self.last_cbv_alias = None;
                list.cancel_unbound_table_fills(std::ptr::from_ref(heap) as usize, first, n);
                host.release(host.id(), first, n);
                made.push((slot, u32::MAX));
                continue;
            }
            self.fresh_tables.insert(
                key,
                FreshTable {
                    first,
                    epoch: 0,
                    ready: Vec::new(),
                },
            );
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id(), first, n));
            made.push((slot, first * 32));
        }
        selected.clear();
        if selected.capacity() <= 4096 {
            self.table_selected = selected;
        }
        made
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_index_scratch_survives_reset_without_old_contents() {
        let mut state = State::default();
        state.table_selected.extend(0..128);
        let capacity = state.table_selected.capacity();
        let pointer = state.table_selected.as_ptr();
        state.reset(std::ptr::null());
        assert!(state.table_selected.is_empty());
        assert_eq!(state.table_selected.capacity(), capacity);
        assert_eq!(state.table_selected.as_ptr(), pointer);
        assert!(state.fresh_tables.is_empty() && state.dynamic.is_empty());
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    #[ignore = "native PC descriptor ownership and fence acceptance; fresh Agility process"]
    fn native_completed_cut_releases_only_its_descriptor_slots() {
        let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
        let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
        crate::agility::configure(version, &path).expect("selected Agility SDK");
        scarlett_core::logging::init("info");
        let h = crate::host::host().expect("physical D3D12 adapter");
        assert_eq!(crate::resource::pc_native_profile::enable(), 0);
        assert_eq!(crate::resource::pc_native_profile::unified_memory(), Some(false));
        #[repr(C)]
        struct HeapInput { desc: [u32; 4], placement: [u64; 2] }
        let input = HeapInput { desc: [0, 1_245_184, 1, 0], placement: [0, 0] };
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut title = std::ptr::null();
        assert_eq!(crate::descriptor::create_heap(std::ptr::null(), (&raw const input.desc).cast(), &iid, &mut title), crate::object::S_OK);
        let guest = crate::descriptor::heap(title);
        let native = guest.host().expect("virtual guest heap");
        assert!(native.is_virtualized());
        let capacity = native.dynamic_capacity();
        assert_eq!(native.dynamic_free_for_test(), capacity);
        let list = h.new_list().expect("first recording");
        let later = h.new_list().expect("waiting recording");
        let mut state = State::default();
        state.set_heaps(&[title]);
        let one = TablePlan::new(&[UsedResource { kind: ResourceType::Cbv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 }], &[]);
        // Install a genuine empty constant record in the guest heap. Neither
        // an allocation containing this address nor an upload is required.
        let cbv = guest.handle(2).unwrap();
        crate::descriptor::create_cbv(std::ptr::null(), &[0u32; 4], cbv);
        state.set_table(true, 0, cbv);
        let a = state.tables(&list, &one, true).iter().find(|m| m.0 == 0).unwrap().1;
        assert_ne!(a, u32::MAX);
        let first = a / 32;
        let mut part = state.take_part_tables();
        assert!(state.dynamic.is_empty() && state.fresh_tables.is_empty());
        assert!(state.root_srv_slots.is_empty() && state.root_uav_slots.is_empty());
        assert_eq!(native.dynamic_free_for_test(), capacity - 1);
        let b = state.tables(&later, &one, true).iter().find(|m| m.0 == 0).unwrap().1;
        assert_ne!(b, u32::MAX);
        assert_ne!(a,b, "two live parts must never alias slots");
        assert_eq!(native.dynamic_free_for_test(), capacity - 2);
        // A real native submission writes a marker after its covering fence.
        let mut signal: u64 = 0;
        list.defer_write((&mut signal as *mut u64).cast(), crate::queue::Written::Value(69405), 8);
        assert!(list.has_deferred_value_write());
        assert!(!crate::host::joinable(std::iter::once(&list), &[&later]));
        list.close();
        h.execute_sync_internal(&list);
        assert_eq!(signal, 69405);
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        part.retire_detached_tables();
        assert_eq!(native.dynamic_free_for_test(), capacity - 1);
        part.retire_detached_tables();
        assert_eq!(native.dynamic_free_for_test(), capacity - 1, "no double return");
        let spare = native.dynamic(1).expect("first part reusable");
        assert_ne!(spare, b / 32, "waiting part is still protected");
        native.release(native.id(), spare, 1);
        later.close();
        h.execute_sync_internal(&later);
        state.retire_detached_tables();
        assert_eq!(native.dynamic_free_for_test(), capacity);
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        println!("PASS44_DESCRIPTOR_FENCE capacity={capacity} first={first} waiting={} signal={signal} reclaimed_all=true", b/32);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    #[ignore = "physical GTX/D3D12 null descriptor and failed-table lifetime acceptance"]
    fn native_explicit_null_buffers_and_failed_table_rollback() {
        let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
        let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
        crate::agility::configure(version, &path).expect("selected Agility SDK");
        scarlett_core::logging::init("info");
        let h = crate::host::host().expect("physical D3D12 adapter");
        assert_eq!(crate::resource::pc_native_profile::enable(), 0);
        assert_eq!(crate::resource::pc_native_profile::unified_memory(), Some(false));
        #[repr(C)]
        struct HeapInput { desc: [u32; 4], placement: [u64; 2] }
        let input = HeapInput { desc: [0, 1_245_184, 1, 0], placement: [0, 0] };
        let iid = crate::object::guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let mut title = std::ptr::null();
        assert_eq!(crate::descriptor::create_heap(std::ptr::null(), (&raw const input.desc).cast(), &iid, &mut title), crate::object::S_OK);
        let guest = crate::descriptor::heap(title);
        let native = guest.host().expect("virtual guest heap");
        assert!(native.is_virtualized());
        let capacity = native.dynamic_capacity();
        let fixture = crate::upload::PendingReserve::new(65536).expect("committed CBV source");
        let address = fixture.address() as u64;
        let constant = [address as u32, (address >> 32) as u32, 256, 0];
        let srv = [42, 1, 5768, 0, 0, 0, 0, 0, 0, 0];
        let uav = [42, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let handle = |k| guest.handle(k).unwrap();
        crate::descriptor::create_cbv(std::ptr::null(), &constant, handle(0));
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, handle(12));
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, handle(185));
        crate::descriptor::create_uav(std::ptr::null(), std::ptr::null(), std::ptr::null(), &uav, handle(4));
        for k in [4, 12, 185] {
            assert!(native.mirror(k, handle(k), true).is_some(), "explicit null must publish");
        }
        assert!(native.failed_guest_indices().is_empty());
        assert!(native.guest_mapping().is_some(), "explicit null records must not poison the mapping");
        let used = |k: u32, kind| UsedResource { kind, root: RootType::Table,
            table_offset_dwords: k * 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 };
        let plan = TablePlan::new(&[used(0,ResourceType::Cbv), used(4,ResourceType::Uav), used(185,ResourceType::Srv)], &[]);
        let list = h.new_list().unwrap();
        let mut state = State::default();
        state.set_heaps(&[title]);
        let bind = |state: &mut State, table| {
            state.set_table(true, 0, table);
            state.tables(&list,&plan,true).iter().find(|m| m.0==0).unwrap().1
        };
        let good = bind(&mut state,handle(0));
        assert_ne!(good,u32::MAX);
        let first = good/32;
        assert_eq!(native.dynamic_free_for_test(),capacity-186);
        // Same 186-slot table, but its final descriptor describes a
        // nonempty view outside its real allocation. A preceding CBV
        // queues a slot-specific fill before that rejection.
        const BAD: u32 = 256;
        crate::descriptor::create_cbv(std::ptr::null(), &constant, handle(BAD));
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, handle(BAD+12));
        crate::descriptor::create_uav(std::ptr::null(), std::ptr::null(), std::ptr::null(), &uav, handle(BAD+4));
        let resource = [1,0,0,0,64,0,1,1 | 1<<16,0,1,0,1,0,0];
        let mut outside = [0u32;16];
        outside[..10].copy_from_slice(&[42,1,5768,0,32,0,1,0,0,0]);
        outside[10]=address as u32;
        outside[11]=(address>>32) as u32;
        crate::descriptor::create_placed_srv(std::ptr::null(),&resource,&outside,handle(BAD+185));
        let free = native.dynamic_free_for_test();
        for _ in 0..2048 {
            assert_eq!(bind(&mut state,handle(BAD)),u32::MAX,"real invalid resource stays rejected");
            assert_eq!(native.dynamic_free_for_test(),free,"failed reservation leaks slots");
        }
        assert_eq!(state.dynamic.len(),1,"only the successful table is owned");
        assert!(list.last_constant_fill(address,256,(std::ptr::from_ref(guest) as usize,first)),
            "rollback must remove failed fills but preserve the earlier successful fill");
        assert_eq!(bind(&mut state,handle(0)),good,"valid table survives retries");
        let read = r#"
Buffer<uint> emptyRead : register(t0);
RWBuffer<uint> emptyWrite : register(u0);
RWByteAddressBuffer result : register(u1);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1)")]
[numthreads(1,1,1)]
void main() {
    result.Store(0, emptyRead.Load(0));
    emptyWrite[0] = 0x12345678;
    DeviceMemoryBarrier();
    result.Store(4, emptyWrite[0]);
    result.Store(8, 0x69405);
}
"#;
        let code = crate::host::compile(read,windows::core::s!("main"),windows::core::s!("cs_5_1")).expect("typed null read/write shader");
        let root: ID3D12RootSignature = unsafe { h.device.CreateRootSignature(0,&code) }.unwrap();
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = unsafe { h.device.CreateComputePipelineState(&desc) }.unwrap();
        unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature); }
        let (output, data) = h.shared_buffer(256).expect("GPU readback");
        list.keep(&output); list.keep(&root); list.keep(&pso);
        unsafe {
            std::ptr::write_bytes(data,0xee,256);
            list.list.SetDescriptorHeaps(&[Some(native.heap.clone())]);
            list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootDescriptorTable(0,native.gpu_handle(first+12).unwrap());
            list.list.SetComputeRootDescriptorTable(1,native.gpu_handle(first+4).unwrap());
            list.list.SetComputeRootUnorderedAccessView(2,output.GetGPUVirtualAddress());
            list.list.Dispatch(1,1,1);
            list.list.ResourceBarrier(&[crate::host::transition(&output,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COMMON)]);
        }
        list.close();
        h.execute_sync_internal(&list);
        let actual = unsafe { std::slice::from_raw_parts(data.cast::<u32>(),3) };
        assert_eq!(actual,[0,0,0x69405],"typed null SRV/UAV GPU semantics");
        state.retire_detached_tables();
        assert_eq!(native.dynamic_free_for_test(),capacity);
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
        println!("PASS45_NULL_DESCRIPTOR_GPU capacity={capacity} rejected_tables=2048 table_slots=186 gpu_readback={actual:?} reclaimed_all=true");
    }

    #[test]
    #[ignore = "native D3D12 capped view heap; run in a fresh process"]
    fn native_virtual_tables_cover_high_guest_indices_and_reject_bad_spans() {
        const GUEST: u32 = 1_245_184;
        let h = crate::host::host().expect("native D3D12 host");
        #[repr(C)]
        struct HeapInput {
            desc: [u32; 4],
            placement: [u64; 2],
        }
        let input = HeapInput {
            desc: [0, GUEST, 1, 0],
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
        let guest = crate::descriptor::heap(title);
        let native = guest.host().expect("complete guest heap");
        assert!(
            native.is_virtualized(),
            "this acceptance test requires the capped host path"
        );
        assert_eq!(native.count(), GUEST);
        let physical_count = unsafe { native.heap.GetDesc() }.NumDescriptors;
        let reserved_start = physical_count
            .checked_sub(scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT)
            .unwrap();
        let dynamic_start = reserved_start
            .checked_sub(native.dynamic_capacity())
            .unwrap();
        assert!(dynamic_start > 0);
        let list = h.new_list().expect("command list");
        let mut state = State::default();
        state.set_heaps(&[title]);
        let plan = |dword| {
            TablePlan::new(
                &[UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: dword,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                }],
                &[],
            )
        };
        let one = plan(0);
        let offset = |state: &mut State, plan: &TablePlan, table| {
            state.set_table(true, 0, table);
            let made = state.tables(&list, plan, true);
            made.iter()
                .find(|m| m.0 == 0)
                .expect("explicit relocation or failure")
                .1
        };
        let mut physical = Vec::new();
        for index in [
            0,
            dynamic_start - 1,
            dynamic_start,
            reserved_start - 1,
            reserved_start,
            physical_count - 1,
            physical_count,
            GUEST - 1,
        ] {
            let relocated = offset(&mut state, &one, guest.handle(index).unwrap());
            assert_ne!(relocated, u32::MAX);
            let slot = relocated / 32;
            assert!(
                (dynamic_start..reserved_start).contains(&slot),
                "dynamic table must stay outside resident slots and the typed null bank"
            );
            assert!(native.gpu_handle(slot).is_some());
            assert!(!physical.contains(&slot), "live tables must not overlap");
            physical.push(slot);
        }
        let last = guest.handle(GUEST - 1).unwrap();
        let live_tables = state.dynamic.len();
        assert_eq!(
            offset(&mut state, &one, last + 16),
            u32::MAX,
            "misaligned root"
        );
        assert_eq!(
            offset(&mut state, &one, last + 32),
            u32::MAX,
            "first invalid guest index"
        );
        assert_eq!(
            offset(&mut state, &plan(8), last),
            u32::MAX,
            "range crosses guest end"
        );
        assert_eq!(
            offset(&mut state, &plan(u32::MAX), last),
            u32::MAX,
            "invalid descriptor offset"
        );
        assert_eq!(
            state.dynamic.len(),
            live_tables,
            "invalid tables allocate nothing"
        );

        // The executable guest list may be replayed after its first fence:
        // virtual-table ownership survives tables_done until reset/drop.
        state.tables_done();
        assert_eq!(state.dynamic.len(), live_tables);
        assert_eq!(
            offset(&mut state, &one, last) / 32,
            *physical.last().unwrap()
        );
        let mut missing = State::default();
        missing.set_heaps(&[title]);
        let made = missing.tables(&list, &one, true);
        assert!(
            made.iter().any(|m| m.1 == u32::MAX),
            "missing root must fail closed"
        );
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }
}
