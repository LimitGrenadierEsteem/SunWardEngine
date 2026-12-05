//! resource abi.
use super::*;

pub(super) extern "system" fn resource_query(
    this: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(super) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// D3D12_RANGE is a pair of SIZE_T offsets, relative to the subresource.
/// A null range conservatively describes the whole subresource; an empty
/// range describes no access. Never infer ownership from a CPU pointer.
fn buffer_access_range(base: usize, width: u64, range: Option<[usize; 2]>) -> Option<(usize, usize)> {
    let width = usize::try_from(width).ok()?;
    base.checked_add(width)?;
    let [begin, end] = range.unwrap_or([0, width]);
    if begin > end || end > width {
        return None;
    }
    Some((base.checked_add(begin)?, end - begin))
}

#[cfg(windows)]
fn declared_buffer_access(r: &Resource, range: *const c_void) -> Option<(usize, usize)> {
    let range = if range.is_null() {
        None
    } else {
        // Read a guest-supplied ABI structure through the existing guarded
        // host read path instead of dereferencing an unchecked pointer.
        let mut bytes = [0u8; 2 * size_of::<usize>()];
        if !crate::host::read_into(range.cast(), &mut bytes) {
            return None;
        }
        let (begin, end) = bytes.split_at(size_of::<usize>());
        Some([
            usize::from_ne_bytes(begin.try_into().ok()?),
            usize::from_ne_bytes(end.try_into().ok()?),
        ])
    };
    buffer_access_range(r.data() as usize, r.desc.width, range)
}

/// Legacy title pointers remain stable. For the native buffer ABI validate
/// subresource and read-range geometry before returning that address.
/// This is not yet a proof of exclusive access: the title may retain it.
pub(super) extern "system" fn map(
    this: This,
    sub: u32,
    read: *const c_void,
    out: *mut *mut u8,
) -> HRESULT {
    let r = resource(this);
    #[cfg(windows)]
    if super::pc_native_profile::enabled() && r.desc.dimension == BUFFER {
        if sub != 0 || declared_buffer_access(r, read).is_none() || !r.cpu_exposure.begin() {
            super::cpu_pointer_exposure::CpuPointerExposure::invalid_map();
            tracing::warn!(sub, width = r.desc.width, "invalid native buffer Map range or depth");
            // Do not leave a caller's old pointer looking like a valid mapping.
            if !out.is_null() {
                // SAFETY: the ABI requires writable output storage when supplied.
                unsafe { out.write(std::ptr::null_mut()); }
            }
            return E_INVALIDARG;
        }
    }
    #[cfg(not(windows))]
    let _ = (sub, read);
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(r.data()) };
    }
    S_OK
}

pub(super) extern "system" fn unmap(this: This, sub: u32, written: *const c_void) {
    #[cfg(windows)]
    {
        if !super::pc_native_profile::enabled() {
            return;
        }
        let r = resource(this);
        if r.desc.dimension != BUFFER {
            return;
        }
        // Unmap has no HRESULT. Invalid or unpaired declarations cannot
        // prove a clean range. Keep exposure live until the dirty journal
        // has observed the write; nested mappings remain live afterwards.
        r.cpu_exposure.end(|paired| {
            let range = if paired && sub == 0 { declared_buffer_access(r, written) } else { None };
            let (at, len) = match range {
                Some(range) => range,
                None => {
                    tracing::debug!(sub, paired, width = r.desc.width,
                        "untrusted native buffer Unmap; tracking whole buffer");
                    let Some(range) = buffer_access_range(r.data() as usize, r.desc.width, None) else {
                        return;
                    };
                    range
                }
            };
            if len != 0 {
                // Reuse the existing write-watch/alias journal. No second
                // dirty registry and no promise that direct writes are absent.
                crate::watch::writing(at, len);
                crate::watch::wrote(at, len);
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, sub, written);
}

#[cfg(test)]
mod access_range_tests {
    use super::*;
    #[test]
    fn native_buffer_access_is_relative_and_bounded() {
        assert_eq!(buffer_access_range(0x1000, 256, None), Some((0x1000, 256)));
        assert_eq!(buffer_access_range(0x1000, 256, Some([17, 81])), Some((0x1011, 64)));
        assert_eq!(buffer_access_range(0x1000, 256, Some([256, 256])), Some((0x1100, 0)));
        assert_eq!(buffer_access_range(0x1000, 256, Some([0, 0])), Some((0x1000, 0)));
        assert!(buffer_access_range(0x1000, 256, Some([8, 7])).is_none());
        assert!(buffer_access_range(0x1000, 256, Some([0, 257])).is_none());
        assert!(buffer_access_range(usize::MAX - 4, 8, None).is_none());
    }
}

pub(super) extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    #[cfg(windows)]
    if let Some(properties) = super::pc_native_profile::query(nodes, kind) {
        if let Some(out) = unsafe { out.as_mut() } {
            *out = properties;
        }
        return out;
    }
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

/// Legacy guest address token, not a D3D12 GPU VA. Guest command records
/// and shader memory-page lookups still consume this address space.
/// Native consumers must resolve a retained buffer and validated range
/// through native_registry or Shadow::native_span before recording D3D12.
pub(super) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
pub(super) extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}
