//! Native resource windows behind the legacy shader address directory.
use super::*;

const BYTE_WINDOW: u64 = 1u64 << 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageView {
    pub(super) offset: u64,
    pub(super) len: u64,
}

fn whole_page_window(start: u64, len: u64) -> Option<(u64, u64)> {
    let end = start.checked_add(len)?;
    let first = start.checked_next_multiple_of(PAGE)?;
    let end = end / PAGE * PAGE;
    let bytes = end.checked_sub(first)?.min(BYTE_WINDOW);
    (bytes >= PAGE).then_some((first, bytes))
}

fn relative_page(view: PageView, offset: u64) -> Option<u32> {
    let relative = offset.checked_sub(view.offset)?;
    if !relative.is_multiple_of(PAGE)
        || relative.checked_add(PAGE)? > view.len
        || relative.checked_add(PAGE)? > BYTE_WINDOW
    {
        return None;
    }
    u32::try_from(relative).ok()
}

fn entry_words(copy: usize, relative: u32, writable: bool) -> Option<[u32; 2]> {
    let number = u32::try_from(copy).ok()?.checked_add(1)?;
    if number >= MEMORY_COPY_SLOTS
        || !relative.is_multiple_of(PAGE as u32)
        || relative > u32::MAX - (PAGE as u32 - 1)
    {
        return None;
    }
    Some([
        number | if writable { 0 } else { MEMORY_READ_ONLY },
        relative,
    ])
}

impl PageView {
    pub(super) fn from_shadow(shadow: &Shadow) -> Option<Self> {
        if shadow.is_directory() { return None; }
        let (start, len) = shadow.span();
        let (first, bytes) = whole_page_window(start, len)?;
        let span = shadow.native_span(first, bytes)?;
        if !span.offset.is_multiple_of(16) || span.len != bytes {
            return None;
        }
        let desc = unsafe { shadow.buffer.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        {
            return None;
        }
        Some(Self {
            offset: span.offset,
            len: span.len,
        })
    }

    pub(super) fn page(self, shadow: &Shadow, address: u64) -> Option<u32> {
        let span = shadow.native_span(address, PAGE)?;
        relative_page(self, span.offset)
    }
}

/// A descriptor run is owned by a particular native heap incarnation.
/// The memory manager does not keep a dead heap alive.
pub(super) struct HeapRun {
    owner: std::sync::Weak<HostHeap>,
    base: u32,
    made: u32,
}

impl Memory {
    pub(super) fn page_words(&self, copy: usize, address: u64, writable: bool) -> Option<[u32; 2]> {
        let view = *self.views.get(copy)?;
        let offset = view.page(self.copies.get(copy)?, address)?;
        entry_words(copy, offset, writable)
    }

    pub(super) fn publish_page(
        &self,
        page: u64,
        copy: usize,
        address: u64,
        writable: bool,
    ) -> bool {
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return false;
        }
        let Some(words) = self.page_words(copy, address, writable) else {
            return false;
        };
        self.set_entry(page, words);
        true
    }

    pub(super) fn ensure_heap_views(&mut self, heap: &Arc<HostHeap>, compute: bool) -> Option<u32> {
        let key = heap.id();
        if !self.heaps.contains_key(&key) {
            self.heaps.retain(|_, run| run.owner.strong_count() != 0);
            let Some(base) = heap.dynamic(MEMORY_COPY_SLOTS) else {
                crate::descriptor::pressure_drop(compute);
                return None;
            };
            for n in 0..MEMORY_COPY_SLOTS {
                heap.null_raw_uav_at(base + n);
            }
            self.heaps.insert(
                key,
                HeapRun {
                    owner: Arc::downgrade(heap),
                    base,
                    made: 0,
                },
            );
        }
        let run = self.heaps.get_mut(&key)?;
        if !run
            .owner
            .upgrade()
            .is_some_and(|owner| Arc::ptr_eq(&owner, heap))
        {
            return None;
        }
        for (n, (shadow, view)) in self
            .copies
            .iter()
            .zip(&self.views)
            .enumerate()
            .skip(run.made as usize)
        {
            // Publish only previously unused native slots. A failure is not
            // counted as a ready descriptor and cannot replace a live slot.
            if !heap.raw_uav_at(
                run.base + 1 + n as u32,
                &shadow.buffer,
                view.offset,
                view.len,
            ) {
                return None;
            }
            run.made = n as u32 + 1;
        }
        Some(run.base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_native_pages_only() {
        assert_eq!(whole_page_window(0x10004, 2 * PAGE), Some((0x20000, PAGE)));
        assert_eq!(whole_page_window(0x10000, PAGE), Some((0x10000, PAGE)));
        assert_eq!(whole_page_window(0x10004, PAGE), None);
        assert_eq!(
            whole_page_window(0x10000, BYTE_WINDOW + PAGE),
            Some((0x10000, BYTE_WINDOW))
        );
        assert_eq!(whole_page_window(u64::MAX - 4, 8), None);
    }
    #[test]
    fn placed_resource_offsets_are_relative_to_native_view() {
        let view = PageView {
            offset: 0x30000,
            len: 2 * PAGE,
        };
        assert_eq!(relative_page(view, 0x30000), Some(0));
        assert_eq!(relative_page(view, 0x40000), Some(PAGE as u32));
        assert_eq!(relative_page(view, 0x30000 - 4), None);
        assert_eq!(relative_page(view, 0x40004), None);
        assert_eq!(relative_page(view, 0x50000), None);
    }
    #[test]
    fn slot_and_byte_bounds_do_not_escape_the_directory_contract() {
        assert_eq!(entry_words(0, 0, false), Some([1 | MEMORY_READ_ONLY, 0]));
        assert_eq!(
            entry_words((MEMORY_COPY_SLOTS - 2) as usize, 0, true),
            Some([MEMORY_COPY_SLOTS - 1, 0])
        );
        assert!(entry_words((MEMORY_COPY_SLOTS - 1) as usize, 0, true).is_none());
        assert!(entry_words(0, u32::MAX, true).is_none());
        assert!(entry_words(0, 4, true).is_none());
        assert!(entry_words(0, u32::MAX - (PAGE as u32 - 1), true).is_some());
        let view = PageView {
            offset: 0,
            len: BYTE_WINDOW,
        };
        assert_eq!(
            relative_page(view, BYTE_WINDOW - PAGE),
            Some((BYTE_WINDOW - PAGE) as u32)
        );
        assert!(relative_page(view, BYTE_WINDOW - PAGE + 4).is_none());
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_native_page_directory_probe() -> Result<(), String> {
    use windows::core::Interface;
    let host = host().ok_or("native device")?;
    let mut memory = Memory::new().ok_or("native memory directory")?;
    let reservation = crate::upload::PendingReserve::new((3 * PAGE) as usize)
        .ok_or("page fixture reservation")?;
    let shadow = crate::shadow::by_address_unpublished(reservation.address() as u64, 3 * PAGE)
        .ok_or("page fixture backing")?;
    use crate::resource::pc_native_profile::{Domain, domain, unified_memory};
    if unified_memory() == Some(false) {
        if !memory.directory.1.is_directory() || !memory.directory.0.is_null() {
            return Err("native directory still has a dense CPU reference".into());
        }
        if domain(&memory.directory.1.buffer) != Domain::Local
            || domain(&shadow.buffer) != Domain::Local
        {
            return Err("discrete GPU page directory or backing is not a local DEFAULT heap".into());
        }
        println!("PC_NATIVE_ADDRESS_DOMAIN: directory and shader data use local DEFAULT heaps");
    }
    let start = shadow.span().0;
    // A real registered buffer must retain its existing owner across repeat
    // registration and expose the same backing for differently sized views.
    {
        let fixture = crate::upload::PendingReserve::new((2 * PAGE) as usize)
            .ok_or("registered owner fixture reservation")?;
        let address = fixture.address() as u64;
        let owner = address as usize;
        struct Registration(usize, u64);
        impl Drop for Registration {
            fn drop(&mut self) { crate::shadow::unregister(self.0, self.1); }
        }
        crate::shadow::register(owner, address, 2 * PAGE);
        let _registration = Registration(owner, address);
        let original = crate::shadow::find_registered(owner, address, 2 * PAGE)
            .ok_or("registered native backing")?;
        // A second registration at the same address must not steal the
        // original owner's descriptors. Do not allocate a second fixture.
        let other_owner = owner ^ 1;
        crate::shadow::register(other_owner, address, PAGE);
        let other_registration = Registration(other_owner, address);
        crate::shadow::register(owner, address, 2 * PAGE);
        let same = crate::shadow::find_registered(owner, address, 2 * PAGE)
            .ok_or("registered owner resolution")?;
        let subview = crate::shadow::native_owned_copy(owner, address, address + PAGE, PAGE)
            .ok_or("registered owner lost on re-registration")?;
        if !Arc::ptr_eq(&original, &same)
            || !Arc::ptr_eq(&original, &subview)
            || original.buffer != subview.buffer
            || subview.native_span(address + PAGE, PAGE).is_none()
            || crate::shadow::find_registered(other_owner, address, 2 * PAGE).is_some()
            || crate::shadow::native_owned_copy(other_owner, address, address, PAGE).is_some()
        {
            return Err("native registered owner was duplicated or confused with an overlap".into());
        }
        if unified_memory() == Some(false) && domain(&original.buffer) != Domain::Local {
            return Err("registered native buffer is not local DEFAULT memory".into());
        }
        drop(other_registration);
        if crate::shadow::find_registered(other_owner, address, PAGE).is_some() {
            return Err("removed owner resolved through loose memory".into());
        }
        println!("PC_NATIVE_REGISTERED_OWNER: same D3D12 resource for repeated registration and subview");
    }
    if unified_memory() == Some(false) {
        let fixture = crate::upload::PendingReserve::new((2 * PAGE) as usize)
            .ok_or("placed alias fixture reservation")?;
        let address = fixture.address() as u64;
        let heap = address as usize;
        let a = heap ^ 1;
        let b = heap ^ 2;
        let c = heap ^ 3;
        let register = |owner| {
            crate::shadow::register_placed(owner, address, 2 * PAGE, heap, 0);
        };
        struct Registration(usize, u64);
        impl Drop for Registration {
            fn drop(&mut self) { crate::shadow::unregister(self.0, self.1); }
        }
        register(a);
        let first = Registration(a, address);
        register(b);
        let second = Registration(b, address);
        let one = crate::shadow::find_registered(a, address, 2 * PAGE).ok_or("first placed alias")?;
        let two = crate::shadow::find_registered(b, address, 2 * PAGE).ok_or("second placed alias")?;
        register(c);
        let third = Registration(c, address);
        let three = crate::shadow::find_registered(c, address, 2 * PAGE).ok_or("late placed alias")?;
        if !Arc::ptr_eq(&one, &two) || !Arc::ptr_eq(&one, &three)
            || one.buffer != two.buffer || domain(&one.buffer) != Domain::Local
        {
            return Err("identical placed aliases have distinct native owners".into());
        }
        drop(first);
        if crate::shadow::find_registered(a, address, PAGE).is_some()
            || crate::shadow::find_registered(b, address, PAGE).is_none_or(|s| !Arc::ptr_eq(&s, &one)) {
            return Err("unregistering one alias broke a live owner".into());
        }
        drop((second, third));
        register(a);
        let _new = Registration(a, address);
        let next = crate::shadow::find_registered(a, address, PAGE).ok_or("recreated alias")?;
        if Arc::ptr_eq(&one, &next) || one.buffer == next.buffer {
            return Err("new lifetime reused a retired placed owner".into());
        }
        println!("PC_PLACED_ALIAS_OWNER_PROBE PASS: three exact placed aliases share one local backing; stale generation rejected");
    }
    let n = memory.number(shadow.clone()).ok_or("native page number")?;
    if memory.number(shadow.clone()) != Some(n) || memory.copies.len() != 1 {
        return Err("native page backing identity".into());
    }
    let at = start.checked_add(PAGE).ok_or("second fixture page")?;
    let span = shadow
        .native_span(at, 2 * PAGE)
        .ok_or("native page view range")?;
    let original = memory.views[n];
    if span.offset <= original.offset || !span.offset.is_multiple_of(16) {
        return Err("fixture did not produce nonzero view offset".into());
    }
    // Model a native view beginning at a later full page. The publisher
    // must use the stored native offset rather than the guest allocation base.
    memory.views[n] = PageView {
        offset: span.offset,
        len: span.len,
    };
    let page = 0x1_0000u64;
    let second = page + 1;
    if memory.publish_page(page, n, start, true)
        || !memory.publish_page(page, n, at, false)
        || !memory.publish_page(second, n, at + PAGE, true)
        || memory.publish_page(u64::from(MEMORY_PAGES) - 1, n, at, true)
        || memory.copy_of(page) != Some(n)
    {
        return Err("native directory range validation".into());
    }
    let words = |p| memory.entry_words_at(p);
    let expected = entry_words(n, 0, false).ok_or("directory entry")?;
    let expected_second = entry_words(n, PAGE as u32, true).ok_or("second directory entry")?;
    if words(page) != expected || words(second) != expected_second {
        return Err("directory native offset publication".into());
    }
    let heap = Arc::new(HostHeap::new(false, 4).ok_or("native directory heap")?);
    let id = heap.id();
    let base = memory
        .ensure_heap_views(&heap, true)
        .ok_or("native descriptor run")?;
    if memory.ensure_heap_views(&heap, true) != Some(base)
        || memory.heaps.get(&id).is_none_or(|run| run.made != 1)
        || !heap.native_slot_owns(base + 1, &shadow.buffer)
    {
        return Err("native directory heap incarnation or keeper".into());
    }

    // Consume a directory entry on the card. The HLSL fixture uses the
    // same descriptor/index/offset contract; translation itself is tested
    // separately with the Rust shader translator's synthetic program.
    let code = crate::host::compile(
        r#"
ByteAddressBuffer directory : register(t0);
RWByteAddressBuffer page : register(u0);
RWByteAddressBuffer output : register(u1);
[RootSignature("SRV(t0), DescriptorTable(UAV(u0)), UAV(u1)")]
[numthreads(1,1,1)]
void main() {
    uint2 entry=directory.Load2(8);
    uint number=entry.x & 0x7fffffffu;
    uint value=0;
    if (number==1u && entry.y<=0xffff0000u && (entry.y & 0xffffu)==0u)
        value=page.Load(entry.y+12u);
    output.Store(0,value);
}
"#,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .map_err(|e| e.to_string())?;
    let (directory, d) = host.upload_buffer(16).ok_or("directory fixture upload")?;
    let (upload, u) = host.upload_buffer(4).ok_or("page fixture upload")?;
    let output = host.uav_buffer(256).ok_or("page fixture output")?;
    let readback = host.read_back_buffer(4).ok_or("page fixture readback")?;
    const VALUE: u32 = 0x7a35_19c4;
    if d.is_null() || u.is_null() {
        return Err("page fixture mapping".into());
    }
    unsafe {
        d.write_bytes(0, 16);
        std::ptr::copy_nonoverlapping(expected_second.as_ptr().cast::<u8>(), d.add(8), 8);
        u.cast::<u32>().write(VALUE);
    }
    let device = &host.device;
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
    let handle = heap.gpu_handle(base + 1).ok_or("page descriptor handle")?;
    unsafe {
        list.CopyBufferRegion(&shadow.buffer, span.offset + PAGE + 12, &upload, 0, 4);
        list.ResourceBarrier(&[
            crate::host::transition(
                &shadow.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
            crate::host::transition(
                &output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ]);
        list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
        list.SetComputeRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.SetComputeRootShaderResourceView(0, directory.GetGPUVirtualAddress());
        list.SetComputeRootDescriptorTable(1, handle);
        list.SetComputeRootUnorderedAccessView(2, output.GetGPUVirtualAddress());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyBufferRegion(&readback, 0, &output, 0, 4);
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
    let observed = unsafe {
        readback
            .Map(0, None, Some(&mut ptr))
            .map_err(|e| e.to_string())?;
        if ptr.is_null() {
            return Err("page fixture readback mapping".into());
        }
        let value = ptr.cast::<u32>().read_unaligned();
        readback.Unmap(0, None);
        value
    };
    if observed != VALUE {
        return Err(format!(
            "native directory GPU readback: {observed:#x} != {VALUE:#x}"
        ));
    }
    // No recording keeps the private heap after the covering fence.
    drop(list);
    drop(heap);
    if memory
        .heaps
        .get(&id)
        .is_none_or(|run| run.owner.upgrade().is_some())
    {
        return Err("directory retained a dead native heap".into());
    }
    let second_heap = Arc::new(HostHeap::new(false, 4).ok_or("replacement native heap")?);
    if second_heap.id() == id
        || memory.ensure_heap_views(&second_heap, true).is_none()
        || memory.heaps.contains_key(&id)
    {
        return Err("directory heap generation reuse".into());
    }
    // All owners remain in the private diagnostic until its GPU is done.
    drop(second_heap);
    drop(memory);
    drop(shadow);
    drop(reservation);
    println!(
        "PC_NATIVE_PAGE_DIRECTORY_PROBE PASS: native view-relative offset, GPU readback, rejected range/sentinel, heap generation and weak ownership"
    );
    Ok(())
}


#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "explicit native hardware acceptance"]
fn native_contained_placed_aliases_share_one_owner() {
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version, &path).expect("selected Agility SDK");
    assert_eq!(crate::device::enable_pc_capabilities(), crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(), crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(), crate::object::S_OK);
    assert_eq!(crate::resource::pc_native_profile::unified_memory(), Some(false));
    let fixture = crate::upload::PendingReserve::new((4 * PAGE) as usize).unwrap();
    let at = fixture.address() as u64;
    let heap = at as usize;
    struct Registration(usize, u64);
    impl Drop for Registration {
        fn drop(&mut self) { crate::shadow::unregister(self.0, self.1); }
    }
    let register = |id, offset, len| {
        let start = at + offset;
        crate::shadow::register_placed(id, start, len, heap, offset);
        Registration(id, start)
    };
    let parent = register(heap ^ 1, 0, 4 * PAGE);
    let child = register(heap ^ 2, PAGE, PAGE);
    let peer = register(heap ^ 3, 2 * PAGE, PAGE);
    let before = crate::shadow::cpu_reference_stats()[3];
    // Access the smaller resource first. It must not get a duplicate
    // native allocation merely because the parent is not yet materialized.
    let small = crate::shadow::find_registered(child.0, child.1, PAGE).unwrap();
    let wide = crate::shadow::find_registered(parent.0, parent.1, 4 * PAGE).unwrap();
    let sibling = crate::shadow::find_registered(peer.0, peer.1, PAGE).unwrap();
    assert!(Arc::ptr_eq(&small, &wide) && Arc::ptr_eq(&small, &sibling));
    assert_eq!(wide.span(), (at, 4 * PAGE));
    assert_eq!(small.native_span(child.1, PAGE).unwrap().offset, PAGE);
    let late = register(heap ^ 4, 3 * PAGE, PAGE);
    let late_owner = crate::shadow::find_registered(late.0, late.1, PAGE).unwrap();
    assert!(Arc::ptr_eq(&wide, &late_owner));
    assert_eq!(crate::shadow::cpu_reference_stats()[3], before + 1);
    assert!(crate::shadow::find_registered(child.0, child.1, PAGE + 1).is_none());
    assert!(crate::shadow::native_owned_copy(child.0, child.1, child.1 + 16, PAGE).is_none());
    // A cached root must retain the selected child's logical limit, not
    // the remaining size of the enclosing physical buffer.
    for _ in 0..3 {
        let (root, len) = crate::shadow::find_root(child.1 + 16).unwrap();
        assert!(Arc::ptr_eq(&root, &wide));
        assert_eq!(len, PAGE - 16);
    }
    let other = heap ^ 5;
    crate::shadow::register_placed(other, at, PAGE, heap ^ 16, 0);
    let foreign = Registration(other, at);
    let foreign_owner = crate::shadow::find_registered(other, at, PAGE).unwrap();
    assert!(!Arc::ptr_eq(&wide, &foreign_owner));
    drop(foreign);
    drop(parent);
    assert!(crate::shadow::find_registered(heap ^ 1, at, PAGE).is_none());
    let (root, len) = crate::shadow::find_root(child.1 + 16).unwrap();
    assert!(Arc::ptr_eq(&root, &wide));
    assert_eq!(len, PAGE - 16);
    drop((child, peer, late));
    let recreated = register(heap ^ 1, 0, 4 * PAGE);
    let replacement = crate::shadow::find_registered(recreated.0, recreated.1, 4 * PAGE).unwrap();
    assert!(!Arc::ptr_eq(&replacement, &wide));
    assert_ne!(replacement.buffer, wide.buffer);
    println!("PC_CONTAINED_ALIAS_OWNER PASS: parent, three nested views, one local resource and one reference, bounded roots and fresh generation");
}
