//! heap placement.
use super::*;

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device
                .cast::<ID3D12Device3>()?
                .OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device
                .cast::<ID3D12Device13>()?
                .OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device
                .cast::<ID3D12Device3>()?
                .OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

pub(super) fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    offset: u64,
    size: u64,
) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags =
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe {
        device.CreatePlacedResource(
            heap,
            offset,
            &buffer_desc(size, flags),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut placed,
        )?
    };
    placed.ok_or_else(windows::core::Error::empty)
}
