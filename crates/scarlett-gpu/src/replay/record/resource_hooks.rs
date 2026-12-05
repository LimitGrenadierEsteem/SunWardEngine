//! resource hooks.
use super::*;

pub(super) unsafe extern "system" fn create_queries(
    this: Ptr,
    desc: *const D3D12_QUERY_HEAP_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateQueryHeap)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            let id = r.id();
            lock(&r.queries).insert(
                id,
                wire::QueryHeap {
                    id,
                    kind: (*desc).Type.0,
                    count: (*desc).Count,
                },
            );
            r.ids.set(p as usize, id);
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_descriptors(
    this: Ptr,
    desc: *const D3D12_DESCRIPTOR_HEAP_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateDescriptorHeap)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            let heap = borrow::<ID3D12DescriptorHeap>(p);
            let d = &*desc;
            let visible = d.Flags.0 & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0;
            let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let gpu = if visible {
                heap.GetGPUDescriptorHandleForHeapStart().ptr
            } else {
                0
            };
            let step = own!(this, ID3D12Device_Vtbl.GetDescriptorHandleIncrementSize)(this, d.Type)
                as usize;
            let id = r.id();
            write(&r.descriptors).add(Arc::new(Heap::new(id, d, cpu, gpu, step.max(1))));
            r.ids.set(p as usize, id);
            r.tell_gone(
                &*heap,
                Gone::Heap {
                    id,
                    ptr: p as usize,
                },
            );
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_heap(
    this: Ptr,
    desc: *const D3D12_HEAP_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateHeap)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            let id = r.id();
            lock(&r.heaps).insert(id, heap_of(id, &*desc));
            r.ids.set(p as usize, id);
        }
        hr
    }
}

pub(super) fn heap_of(id: u32, d: &D3D12_HEAP_DESC) -> wire::Heap {
    wire::Heap {
        id,
        size: d.SizeInBytes,
        props: gpu::from_props(&d.Properties),
        alignment: d.Alignment,
        flags: d.Flags.0,
    }
}

pub(super) unsafe fn clear_of(clear: *const D3D12_CLEAR_VALUE) -> Option<[u32; 5]> {
    const _: () = assert!(size_of::<D3D12_CLEAR_VALUE>() == 20);
    // SAFETY: null or a clear value, of 20 bytes.
    (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read() })
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn create_committed(
    this: Ptr,
    props: *const D3D12_HEAP_PROPERTIES,
    flags: D3D12_HEAP_FLAGS,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateCommittedResource)(
            this, props, flags, desc, state, clear, iid, out,
        );
        if let Some((r, p)) = made(hr, out) {
            let place = Place::Committed {
                props: gpu::from_props(&*props),
                flags: flags.0,
            };
            r.add(p, place, state.0, clear_of(clear));
        }
        hr
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn create_placed(
    this: Ptr,
    heap: Ptr,
    offset: u64,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    clear: *const D3D12_CLEAR_VALUE,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreatePlacedResource)(
            this, heap, offset, desc, state, clear, iid, out,
        );
        if let Some((r, p)) = made(hr, out) {
            // One opened from memory was not seen made.
            let heap = r.ids.get(heap as usize).unwrap_or_else(|| {
                let id = r.id();
                let d = borrow::<ID3D12Heap>(heap).GetDesc();
                r.problem("a heap opened from existing memory: a replay makes one like it");
                lock(&r.heaps).insert(id, heap_of(id, &d));
                r.ids.set(heap as usize, id);
                id
            });
            r.add(p, Place::Placed { heap, offset }, state.0, clear_of(clear));
        }
        hr
    }
}
