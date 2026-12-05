//! device hooks.
use super::*;

pub(super) unsafe extern "system" fn create_queue(
    this: Ptr,
    desc: *const D3D12_COMMAND_QUEUE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: the caller's arguments, passed on; then a new queue no other
    // thread knows.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateCommandQueue)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            let kind = (*desc).Type.0;
            let state = Box::leak(Box::new(QueueState { kind }));
            hook::install(p, (&raw const *state).cast(), queue_table);
            lock(&r.queues).push((ID3D12CommandQueue::clone(&borrow(p)), kind));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_list(
    this: Ptr,
    nodes: u32,
    kind: D3D12_COMMAND_LIST_TYPE,
    allocator: Ptr,
    pso: Ptr,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateCommandList)(
            this, nodes, kind, allocator, pso, iid, out,
        );
        if let Some((r, p)) = made(hr, out) {
            let state = Arc::new(ListState {
                kind: kind.0,
                inner: Mutex::default(),
            });
            // Every interface of it we hook, and the one it is submitted as.
            static ONE: OnceLock<bool> = OnceLock::new();
            let iids = [
                ID3D12CommandList::IID,
                ID3D12GraphicsCommandList1::IID,
                ID3D12GraphicsCommandList2::IID,
                ID3D12GraphicsCommandList4::IID,
                ID3D12GraphicsCommandList6::IID,
            ];
            let same = *ONE.get_or_init(|| {
                iids.iter()
                    .all(|iid| query(p, iid).is_none_or(|q| q.as_raw() == p))
            });
            let mut all = vec![p];
            if !same {
                all.extend(
                    iids.iter()
                        .filter_map(|iid| query(p, iid))
                        .map(|q| q.as_raw()),
                );
            }
            {
                let mut inner = lock(&state.inner);
                inner.whole =
                    r.armed.load(Ordering::SeqCst) && kind == D3D12_COMMAND_LIST_TYPE_DIRECT;
                begin(&mut inner, r, pso);
            }
            for q in all {
                // The state's address is kept for good, as the table is.
                hook::install(q, Arc::into_raw(state.clone()).cast(), list_table);
                write(&r.lists).insert(q as usize, state.clone());
                r.tell_gone(
                    &*borrow::<ID3D12CommandList>(q),
                    Gone::List { ptr: q as usize },
                );
            }
        }
        hr
    }
}

/// A list is open again, with pipeline `pso`.
pub(super) fn begin(inner: &mut ListInner, r: &Recorder, pso: Ptr) {
    inner.bytes = Vec::new();
    inner.changes.clear();
    if inner.whole && !pso.is_null() {
        Cmd::Pipeline {
            pso: r.object(pso, "a pipeline"),
        }
        .put(&mut inner.bytes);
    }
}
