//! query hooks.
use super::*;

pub(super) unsafe extern "system" fn begin_query(
    this: Ptr,
    heap: Ptr,
    kind: D3D12_QUERY_TYPE,
    index: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.BeginQuery)(this, heap, kind, index);
        note(this, |r| Cmd::BeginQuery {
            heap: r.object(heap, "a query heap"),
            kind: kind.0,
            index,
        });
    }
}

pub(super) unsafe extern "system" fn end_query(
    this: Ptr,
    heap: Ptr,
    kind: D3D12_QUERY_TYPE,
    index: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.EndQuery)(this, heap, kind, index);
        note(this, |r| Cmd::EndQuery {
            heap: r.object(heap, "a query heap"),
            kind: kind.0,
            index,
        });
    }
}

pub(super) unsafe extern "system" fn resolve_query(
    this: Ptr,
    heap: Ptr,
    kind: D3D12_QUERY_TYPE,
    first: u32,
    count: u32,
    dst: Ptr,
    at: u64,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ResolveQueryData)(
            this, heap, kind, first, count, dst, at,
        );
        note(this, |r| Cmd::ResolveQuery {
            heap: r.object(heap, "a query heap"),
            kind: kind.0,
            first,
            count,
            dst: r.resource(dst),
            at,
        });
    }
}

pub(super) unsafe extern "system" fn indirect(
    this: Ptr,
    signature: Ptr,
    most: u32,
    args: Ptr,
    at: u64,
    count: Ptr,
    count_at: u64,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ExecuteIndirect)(
            this, signature, most, args, at, count, count_at,
        );
        note(this, |r| Cmd::Indirect {
            signature: r.object(signature, "a command signature"),
            most,
            args: r.resource(args),
            at,
            count: r.resource(count),
            count_at,
        });
    }
}

pub(super) unsafe extern "system" fn write_immediate(
    this: Ptr,
    n: u32,
    all: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
    modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList2_Vtbl.WriteBufferImmediate)(this, n, all, modes);
        note(this, |r| Cmd::WriteImmediate {
            all: (0..n as usize)
                .map(|i| {
                    let p = all.add(i).read();
                    let mode = if modes.is_null() {
                        0
                    } else {
                        modes.add(i).read().0
                    };
                    (address(r, p.Dest), p.Value, mode)
                })
                .collect(),
        });
    }
}
