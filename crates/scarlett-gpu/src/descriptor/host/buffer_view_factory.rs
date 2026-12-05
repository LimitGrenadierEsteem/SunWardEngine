//! buffer view factory.
use super::*;

/// A view description from its words, with the format as the host has it.
pub(super) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(super) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
pub(super) fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return None;
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    checked_view_span(base, buffer.FirstElement, buffer.NumElements, element)
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => {
            let (start, len) = buffer_range(view)?;
            if crate::resource::pc_native_profile::enabled() {
                let (base, width) = buffer_extent(view)?;
                if start.checked_sub(base)?.checked_add(len)? > width {
                    return None;
                }
            }
            Some(start)
        }
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `SCARLETT_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
pub(super) fn view_extent() -> bool {
    if crate::resource::pc_native_profile::enabled() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// Native SRV/UAV creation and refresh resolve the same registered owner.
/// A failed owner lookup must not silently allocate an overlapping window.
fn view_backing(owner: Option<usize>, base: u64, width: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    if crate::resource::pc_native_profile::enabled() {
        // Windows does not map title CPU memory in the low 64 KiB.
        // Null/sentinel views such as 3 and 7 must not create a VRAM
        // backing, a CPU snapshot or a write-watch entry at address zero.
        if !native_view_address(base, width) { return None; }
        if let Some(owner) = owner {
            return crate::shadow::find_registered(owner, base, width);
        }
    }
    crate::shadow::find(base, width)
}

pub(crate) fn native_view_address(base: u64, width: u64) -> bool {
    base >= 0x10000 && width != 0 && base.checked_add(width).is_some()
}

#[test]
fn native_descriptor_rejects_low_address_sentinels_before_allocation() {
    for base in [0, 3, 7, 0xffff, u64::MAX] {
        assert!(!native_view_address(base, 128));
    }
    assert!(!native_view_address(0x10000, 0));
    assert!(native_view_address(0x10000, 128));
    assert!(native_view_address(0x3c150000, 0xae00000));
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(
    view: &View,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    if empty_placed_view(view).is_some() { return None; }
    if let &View::Constant(address, size) = view {
        let len = u64::from(size.min(64 << 10));
        if len == 0 || (crate::resource::pc_native_profile::enabled()
            && !native_view_address(address, u64::from(size))) {
            return None;
        }
        // Match make_twinned(CBV)'s allocation lookup exactly, while only
        // refreshing the bytes exposed by the bounded native CBV.
        return Some((crate::shadow::find(address, u64::from(size))?, address, len));
    }
    let (address, len) = buffer_range(view)?;
    let srv = matches!(view, View::Shader(..) | View::Placed(false, ..));
    if crate::resource::pc_native_profile::enabled() {
        let (base, width) = buffer_extent(view)?;
        if len == 0 || address.checked_sub(base)?.checked_add(len)? > width {
            return None;
        }
        let owner = match view {
            View::Shader(resource, _) | View::Unordered(resource, _, _) => Some(*resource),
            _ => None,
        };
        let backing = view_backing(owner, base, width)?;
        return Some((view_home(backing, address, len, view_elements(view)?, srv)?, address, len));
    }
    if len == 0 {
        return None;
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((
            view_home(shadow, address, len, view_elements(view)?, srv)?,
            address,
            len,
        ));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((
        view_home(shadow, address, len, view_elements(view)?, srv)?,
        address,
        len,
    ))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
pub(super) fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    if desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    checked_view_span(base, buffer.FirstElement, buffer.NumElements, element)
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
pub(super) fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| {
            u32::try_from(bytes / 4)
                .ok()
                .map(|dwords| (start / 4, dwords))
        })
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
pub(super) fn checked_view_span(
    address: u64,
    first: u64,
    count: u32,
    unit: u64,
) -> Option<(u64, u64)> {
    if unit == 0 || count == 0 {
        return None;
    }
    let start = address.checked_add(first.checked_mul(unit)?)?;
    let len = u64::from(count).checked_mul(unit)?;
    start.checked_add(len)?;
    Some((start, len))
}

pub(super) fn cbv_span_ok(base: u64, width: u64, gpu: u64, bytes: u32) -> bool {
    bytes != 0
        && gpu.is_multiple_of(256)
        && gpu
            .checked_sub(base)
            .and_then(|offset| offset.checked_add(u64::from(bytes)))
            .is_some_and(|end| end <= width)
}

pub(super) fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // Descriptor handle storage is opaque under the PC D3D12 contract.
    if crate::resource::pc_native_profile::enabled() {
        return false;
    }
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| {
        u32::from_le_bytes([
            words[4 * i],
            words[4 * i + 1],
            words[4 * i + 2],
            words[4 * i + 3],
        ])
    };
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let Some(moved) = start
        .checked_add(u64::from(by))
        .filter(|&address| address >> 48 == 0)
    else {
        return false;
    };
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
pub(super) fn twin_window(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    if element == 0 || count == 0 {
        return None;
    }
    let start = first.checked_mul(element)?;
    if crate::resource::pc_native_profile::enabled() {
        let bytes = u64::from(count).checked_mul(element)?;
        let plan = super::native_view_window::RawViewWindow::plan(start, bytes, width)?;
        if plan.byte_bias != 0 {
            TWINS[1].fetch_add(1, Relaxed);
        }
        // Keep the existing ABI: a nonzero bias is NOT published unless
        // the shader path knows it. Never truncate a native logical span.
        return Some((plan.first_dword, plan.dwords, plan.byte_bias));
    }
    let end = first
        .checked_add(u64::from(count))?
        .checked_mul(element)?
        .checked_next_multiple_of(4)?;
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

pub(super) fn buffer_srv(
    owner: Option<usize>,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    extent: &mut [u32; 2],
) -> Option<Kept> {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_BUFFER {
        return None;
    }
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let (start, view_len) = checked_view_span(address, own.FirstElement, own.NumElements, unit)?;
    if crate::resource::pc_native_profile::enabled()
        && start.checked_sub(address)?.checked_add(view_len)? > len
    {
        return None;
    }
    let mut shadow = view_backing(owner, address, len)?;
    let mut offset = shadow.native_span(address, 1)?.offset;
    let kind = (
        own.StructureByteStride,
        own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
        desc.Format.0 as u32,
    );
    let home = view_home(shadow.clone(), start, view_len, kind, true)?;
    let native = crate::resource::pc_native_profile::enabled();
    if native || !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        offset = home.native_span(start, view_len)?.offset;
        shadow = home;
        own.FirstElement = 0;
    }
    shadow.native_span(start, view_len)?;
    if native {
        let span = shadow.native_span(start, view_len)?;
        let plan = super::view_shape::native_primary_for_access(
            span.offset, span.len, kind.0, kind.1, kind.2, shadow.width(), true,
        )?;
        // Metadata belongs to the exact resource used in this descriptor.
        if scarlett_shader::emit::native_view_extents() {
            let bias = if plan.raw {
                u32::try_from(span.offset.checked_sub(plan.first.checked_mul(4)?)?).ok()?
            } else { 0 };
            *extent = [bias | super::view_shape::native_srv_extent_flags(plan, kind), u32::try_from(span.len).ok()?];
        }
        desc.Format = plan.format;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: plan.first,
            NumElements: plan.count,
            StructureByteStride: plan.stride,
            Flags: if plan.raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
        };
    } else {
        // A structured view as a raw view of the same bytes (see `raw_window`).
        // SAFETY: a buffer view's union member.
        let structured = unsafe { desc.Anonymous.Buffer };
        let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
            .then(|| {
                raw_window(
                    offset,
                    structured.FirstElement,
                    structured.NumElements,
                    structured.StructureByteStride,
                )
            })
            .flatten();
        if let Some((first, count)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
        }
        let element = element_size(&desc);
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { &mut desc.Anonymous.Buffer };
        if window.is_none() {
            if element == 0 || offset % element != 0 {
                once!(
                    offset,
                    element,
                    "buffer view not on an element of its host copy"
                );
                return None;
            }
            buffer.FirstElement = buffer.FirstElement.checked_add(offset / element)?;
        }
    }
    // SAFETY: the initialized buffer union member.
    let buffer = unsafe { &desc.Anonymous.Buffer };
    let (first, count, stride) = (
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
    );
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.width().min(unsafe { shadow.buffer.GetDesc() }.Width);
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0
                && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr)
                    && move_raw(twin, start, count.saturating_mul(4), by))
            {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if crate::resource::pc_native_profile::enabled() {
                    return None;
                }
                null_buffer_view(twin);
            }
        } else {
            if crate::resource::pc_native_profile::enabled() {
                return None;
            }
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
pub(super) fn buffer_uav(
    owner: Option<usize>,
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    extent: &mut [u32; 2],
) -> Option<Kept> {
    if desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER {
        return None;
    }
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let (start, view_len) = checked_view_span(address, own.FirstElement, own.NumElements, unit)?;
    if crate::resource::pc_native_profile::enabled()
        && start.checked_sub(address)?.checked_add(view_len)? > len
    {
        return None;
    }
    let mut shadow = view_backing(owner, address, len)?;
    let kind = (
        own.StructureByteStride,
        own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
        desc.Format.0 as u32,
    );
    let home = view_home(shadow.clone(), start, view_len, kind, false)?;
    let native = crate::resource::pc_native_profile::enabled();
    let mut address = address;
    if native || !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    if native {
        let span = shadow.native_span(start, view_len)?;
        let plan = super::view_shape::native_primary_for_access(
            span.offset, span.len, kind.0, kind.1, kind.2, shadow.width(), false,
        )?;
        // Metadata belongs to the exact resource used in this descriptor.
        if scarlett_shader::emit::native_view_extents() {
            let bias = if plan.raw {
                u32::try_from(span.offset.checked_sub(plan.first.checked_mul(4)?)?).ok()?
            } else { 0 };
            *extent = [bias | super::view_shape::native_srv_extent_flags(plan, kind), u32::try_from(span.len).ok()?];
        }
        desc.Format = plan.format;
        desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
            FirstElement: plan.first,
            NumElements: plan.count,
            StructureByteStride: plan.stride,
            CounterOffsetInBytes: 0,
            Flags: if plan.raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
        };
    } else {
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { &mut desc.Anonymous.Buffer };
        let element = if buffer.StructureByteStride > 0 {
            u64::from(buffer.StructureByteStride)
        } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        shadow.native_span(start, view_len)?;
        let offset = shadow.native_span(address, 1)?.offset;
        // A structured view as a raw view of the same bytes (see `raw_window`).
        let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
            .then(|| {
                raw_window(
                    offset,
                    buffer.FirstElement,
                    buffer.NumElements,
                    buffer.StructureByteStride,
                )
            })
            .flatten();
        if let Some((first, count)) = window {
            buffer.FirstElement = first;
            buffer.NumElements = count;
            buffer.StructureByteStride = 0;
            buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        } else {
            if element == 0 || offset % element != 0 {
                once!(
                    offset,
                    element,
                    "unordered buffer view not on an element of its host copy"
                );
                return None;
            }
            buffer.FirstElement = buffer.FirstElement.checked_add(offset / element)?;
        }
        buffer.CounterOffsetInBytes = 0;
        if window.is_some() {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
        }
    }
    // SAFETY: the initialized buffer union member.
    let buffer = unsafe { &desc.Anonymous.Buffer };
    let (first, count, stride) = (
        buffer.FirstElement,
        buffer.NumElements,
        buffer.StructureByteStride,
    );
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device.CreateUnorderedAccessView(
            &shadow.buffer,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    if let Some(twin) = twin {
        let window = twin_window(desc.Format, first, count, stride, raw, width);
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device.CreateUnorderedAccessView(
                    &shadow.buffer,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    twin,
                );
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0
                && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr)
                    && move_raw(twin, start, count.saturating_mul(4), by))
            {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if crate::resource::pc_native_profile::enabled() {
                    return None;
                }
                null_buffer_view(twin);
            }
        } else {
            if crate::resource::pc_native_profile::enabled() {
                return None;
            }
            null_buffer_view(twin);
        }
    }
    Some(Some(shadow.buffer.clone()))
}
