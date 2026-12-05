//! page pools.
use super::*;

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
pub(super) static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> =
    std::sync::Mutex::new(Vec::new());

pub(super) fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The guest address is a CPU-visible alias, not a native GPU virtual
/// address. Keep its range in the guest namespace.
fn page_pool_end(address: u64, pages: u32) -> Option<u64> {
    if address == 0 || pages == 0 || !address.is_multiple_of(KIB_64) {
        return None;
    }
    let bytes = u64::from(pages).checked_mul(KIB_64)?;
    address.checked_add(bytes)
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let Some(end) = page_pool_end(address, pages) else {
        return E_INVALIDARG;
    };
    let handle = {
        let mut pools = page_pools();
        if pools.try_reserve(1).is_err() {
            return E_OUTOFMEMORY;
        }
        pools.push(Some((address, pages)));
        pools.len()
    };
    // Guest writes can fault and enter the memory subsystem. Do not hold
    // the pool registry mutex while touching the title's output pointer.
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(handle) };
    tracing::debug!(
        handle,
        address = format_args!("{address:#x}"),
        pages,
        guest_bytes = end - address,
        "guest page pool registered"
    );
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    let Some(index) = handle.checked_sub(1) else {
        return E_INVALIDARG;
    };
    match page_pools().get_mut(index) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

#[cfg(test)]
mod native_page_pool_tests {
    use super::*;

    #[test]
    fn native_page_pool_range_checks() {
        assert_eq!(page_pool_end(KIB_64, 2), Some(3 * KIB_64));
        assert_eq!(page_pool_end(0, 1), None);
        assert_eq!(page_pool_end(KIB_64 + 1, 1), None);
        assert_eq!(page_pool_end(KIB_64, 0), None);
        assert_eq!(page_pool_end(u64::MAX & !(KIB_64 - 1), 1), None);
    }

    #[test]
    fn native_page_pool_handle_lifetime() {
        let this = std::ptr::null();
        let mut first = 0usize;
        assert_eq!(register_page_pool(this, KIB_64, 1, &mut first), S_OK);
        assert_ne!(first, 0);
        assert_eq!(unregister_page_pool(this, first), S_OK);
        assert_eq!(unregister_page_pool(this, first), E_INVALIDARG);
        assert_eq!(unregister_page_pool(this, 0), E_INVALIDARG);
        let mut second = 0usize;
        assert_eq!(register_page_pool(this, KIB_64, 1, &mut second), S_OK);
        assert!(second > first);
        assert_eq!(unregister_page_pool(this, first), E_INVALIDARG);
        assert_eq!(unregister_page_pool(this, second), S_OK);
        let mut unchanged = 123usize;
        assert_eq!(register_page_pool(this, 0, 1, &mut unchanged), E_INVALIDARG);
        assert_eq!(unchanged, 123);
        assert_eq!(register_page_pool(this, KIB_64, 1, std::ptr::null_mut()), E_INVALIDARG);
    }
}
