//! list hooks.
use super::*;

pub(super) unsafe extern "system" fn execute(this: Ptr, n: u32, lists: *const Ptr) {
    // SAFETY: `n` closed lists, as D3D12 asks; the state is the queue's.
    unsafe {
        let go = || own!(this, ID3D12CommandQueue_Vtbl.ExecuteCommandLists)(this, n, lists);
        let Some(r) = recorder().filter(|_| !ours()) else {
            return go();
        };
        let kind = hook::state::<QueueState>(this).kind;
        if kind != D3D12_COMMAND_LIST_TYPE_DIRECT.0 {
            snap::other_queue(r, n);
            return go();
        }
        let all = std::slice::from_raw_parts(lists, n as usize);
        snap::submit(r, &borrow::<ID3D12CommandQueue>(this), all, go);
    }
}

/// A list's recorder and state, for a call of the host layer's.
pub(super) unsafe fn of(this: Ptr) -> Option<(&'static Recorder, &'static ListState)> {
    let r = recorder()?;
    if ours() {
        return None;
    }
    // SAFETY: a list with a shim; its state is a list's.
    Some((r, unsafe { hook::state::<ListState>(this) }))
}

/// Records a command, if lists are recorded now.
pub(super) unsafe fn note(this: Ptr, cmd: impl FnOnce(&Recorder) -> Cmd) {
    // SAFETY: a list with a shim.
    if let Some((r, state)) = unsafe { of(this) }
        && r.armed.load(Ordering::Relaxed)
    {
        state.push(&cmd(r));
    }
}

pub(super) unsafe extern "system" fn list_close(this: Ptr) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12GraphicsCommandList_Vtbl.Close)(this);
        if let Some((_, state)) = of(this) {
            let mut inner = lock(&state.inner);
            let bytes = std::mem::take(&mut inner.bytes);
            let changes = Arc::new(std::mem::take(&mut inner.changes));
            inner.closed = Some((inner.whole.then(|| Arc::new(bytes)), changes));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn list_reset(this: Ptr, allocator: Ptr, pso: Ptr) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let table = hook::table(this);
        let hr = own!(this, ID3D12GraphicsCommandList_Vtbl.Reset)(this, allocator, pso);
        // A reset sets the list's table pointer anew.
        hook::again(this, table, list_table);
        if let Some((r, state)) = of(this)
            && hr.is_ok()
        {
            let mut inner = lock(&state.inner);
            inner.closed = None;
            inner.whole =
                r.armed.load(Ordering::SeqCst) && state.kind == D3D12_COMMAND_LIST_TYPE_DIRECT.0;
            begin(&mut inner, r, pso);
        }
        hr
    }
}

pub(super) unsafe extern "system" fn draw(
    this: Ptr,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.DrawInstanced)(
            this,
            vertices,
            instances,
            first,
            first_instance,
        );
        note(this, |_| Cmd::Draw {
            vertices,
            instances,
            first,
            first_instance,
        });
    }
}

pub(super) unsafe extern "system" fn draw_indexed(
    this: Ptr,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.DrawIndexedInstanced)(
            this,
            indices,
            instances,
            first,
            base,
            first_instance,
        );
        note(this, |_| Cmd::DrawIndexed {
            indices,
            instances,
            first,
            base,
            first_instance,
        });
    }
}

pub(super) unsafe extern "system" fn dispatch(this: Ptr, x: u32, y: u32, z: u32) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.Dispatch)(this, x, y, z);
        note(this, |_| Cmd::Dispatch { groups: [x, y, z] });
    }
}

pub(super) unsafe extern "system" fn dispatch_mesh(this: Ptr, x: u32, y: u32, z: u32) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList6_Vtbl.DispatchMesh)(this, x, y, z);
        note(this, |_| Cmd::DispatchMesh { groups: [x, y, z] });
    }
}
