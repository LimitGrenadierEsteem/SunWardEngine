//! Descriptor view geometry.
use super::*;

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
pub(super) fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use scarlett_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`scarlett_shader::emit::SLOT_STRIDES`] word for `view`.
pub(super) fn view_stride_word(view: &View) -> u32 {
    stride_word(view, view_stride_and_kind(view))
}

/// The [`scarlett_shader::emit::SLOT_STRIDES`] word of a slot that holds
/// `view`, whose stride and kind are `found` ([`view_stride_and_kind`]): a
/// buffer view's, the mark of a constant buffer view
/// ([`scarlett_shader::emit::SLOT_CONSTANTS`]), or 0.
pub(super) fn stride_word(view: &View, (stride, kind): (Option<u32>, u32)) -> u32 {
    match view {
        View::Constant(..) => scarlett_shader::emit::SLOT_CONSTANTS,
        _ => stride.unwrap_or(0) | kind,
    }
}

#[cfg(test)]
pub(super) fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
pub(super) fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
pub(super) fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                d.Format.0 as u32,
            )
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
pub(super) fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
pub(super) fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `SCARLETT_VIEW_BYTES=0` leaves them null, as before.
pub(super) fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
pub(super) fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    kind: (u32, bool, u32),
    srv: bool,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let portable = crate::resource::pc_native_profile::enabled()
        && super::buffer_view_factory::view_extent()
        && scarlett_shader::emit::raw_views() != 0;
    view_home_for_access(shadow, start, len, kind, portable, srv)
}

pub(super) fn view_home_for(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    kind: (u32, bool, u32),
    portable: bool,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    view_home_for_access(shadow, start, len, kind, portable, false)
}

pub(super) fn view_home_for_access(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
    portable: bool,
    srv: bool,
) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let native = crate::resource::pc_native_profile::enabled();
    let Some(offset) = shadow.native_span(start, len).map(|span| span.offset) else {
        return (!native).then_some(shadow);
    };
    if native {
        // Validate the actual native resource offset, not the console
        // buffer's base. A structured view may be made raw, without
        // allocating an aligned copy, if its real byte span permits it.
        if native_primary_for_access(offset, len, stride, raw, format, shadow.width(), srv).is_some()
            && (!portable || scarlett_shader::emit::native_view_extents() || offset.is_multiple_of(16))
        {
            return Some(shadow);
        }
        // No compatibility allocation is allowed under the native PC ABI.
        // Report geometry that used to be eligible for an alignment copy;
        // never publish another resource or silently rebind its owner.
        if exact_view_geometry(len, stride, raw, format) {
            static REJECTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = REJECTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::error!(n, start, len, offset, stride, raw, format, srv,
                    native_extents = scarlett_shader::emit::native_view_extents(),
                    "native descriptor geometry has no supported no-copy representation");
            }
        }
        return None;
    }
    if !view_bytes() {
        return Some(shadow);
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    let portable_twin = portable && portable_twin_exact(offset, start, len);
    if !off_elements(offset, stride, raw, element) && !portable_twin {
        return Some(shadow);
    }
    crate::shadow::exact(&shadow, start, len).or(Some(shadow))
}

/// Native descriptor fields calculated from one validated byte span.
/// Shared by placement selection and SRV/UAV creation, so the two cannot
/// disagree about which backing or element range is representable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NativePrimary {
    pub format: DXGI_FORMAT,
    pub first: u64,
    pub count: u32,
    pub stride: u32,
    pub raw: bool,
}

/// A raw descriptor can use the existing native buffer with a physical
/// alignment prefix only when the shader ABI carries its logical bounds.
fn biased_raw_primary(offset: u64, len: u64, stride: u32, raw: bool, format: u32, width: u64) -> Option<NativePrimary> {
    // Raw byte operations and dword-aligned structured elements use the
    // same physical RAW representation. Keep the original structure stride
    // in the slot metadata, never infer it from the padded D3D12 view.
    let unit = match (raw, stride, format) {
        (true, 0, f) if f == DXGI_FORMAT_R32_TYPELESS.0 as u32 => 4,
        (false, stride, f) if f == DXGI_FORMAT_UNKNOWN.0 as u32
            && (4..=2048).contains(&stride) && stride.is_multiple_of(4) => u64::from(stride),
        _ => return None,
    };
    if !offset.is_multiple_of(4) || !len.is_multiple_of(unit) {
        return None;
    }
    let w = RawViewWindow::plan(offset, len, width)?;
    u32::try_from(w.logical_bytes).ok()?;
    if u64::from(w.dwords) * 4 > u64::from(u32::MAX) + 1 { return None; }
    Some(NativePrimary {
        format: DXGI_FORMAT_R32_TYPELESS, first: w.first_dword, count: w.dwords, stride: 0, raw: true,
    })
}

pub(super) fn native_primary(
    offset: u64, len: u64, stride: u32, raw: bool, format: u32, width: u64,
) -> Option<NativePrimary> {
    use super::buffer_view_factory::{buffer_view_ok, raw_window};
    if len == 0 || offset.checked_add(len)? > width {
        return None;
    }
    if scarlett_shader::emit::native_view_extents()
        && let Some(plan) = biased_raw_primary(offset, len, stride, raw, format, width)
    {
        return buffer_view_ok(plan.format, plan.first, plan.count, plan.stride, plan.raw, width)
            .then_some(plan);
    }
    let unit = if stride != 0 { u64::from(stride) } else if raw { 4 } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes)
    };
    if unit == 0 || len % unit != 0 {
        return None;
    }
    let count = u32::try_from(len / unit).ok()?;
    let format = DXGI_FORMAT(format as i32);
    let plan = if !raw && stride != 0 && format == DXGI_FORMAT_UNKNOWN
        && let Some((first, count)) = raw_window(offset, 0, count, stride)
    {
        NativePrimary { format: DXGI_FORMAT_R32_TYPELESS, first, count, stride: 0, raw: true }
    } else {
        if offset % unit != 0 {
            return None;
        }
        NativePrimary { format, first: offset / unit, count, stride, raw }
    };
    buffer_view_ok(plan.format, plan.first, plan.count, plan.stride, plan.raw, width)
        .then_some(plan)
}

/// Dword-vector typed views can use their original allocation even when
/// FirstElement cannot describe the byte offset. The slot carries the
/// original element width and numeric kind; no conversion loses bits.
fn vector32_bytes(format: u32) -> Option<u64> {
    match format {
        2..=4 => Some(16),
        6..=8 => Some(12),
        10..=14 | 16..=18 => Some(8),
        _ => None,
    }
}

fn vector32_raw_primary(offset: u64, len: u64, stride: u32, raw: bool, format: u32, width: u64) -> Option<NativePrimary> {
    if offset % vector32_bytes(format)? == 0 { return None; }
    typed_vector_raw_window(offset, len, stride, raw, format, width)
}

/// RGB32 UAV is represented as RAW even at naturally aligned offsets:
/// typed three-channel UAV support is not portable across D3D12 devices.
fn typed_vector_raw_window(offset: u64, len: u64, stride: u32, raw: bool, format: u32, width: u64) -> Option<NativePrimary> {
    let bytes = vector32_bytes(format)?;
    if stride != 0 || raw || offset % 4 != 0 || len % bytes != 0 {
        return None;
    }
    let w = RawViewWindow::plan(offset, len, width)?;
    u32::try_from(w.logical_bytes).ok()?;
    if u64::from(w.dwords) * 4 > u64::from(u32::MAX) + 1 { return None; }
    Some(NativePrimary {
        format: DXGI_FORMAT_R32_TYPELESS, first: w.first_dword, count: w.dwords, stride: 0, raw: true,
    })
}

pub(super) fn native_primary_for_access(
    offset: u64, len: u64, stride: u32, raw: bool, format: u32, width: u64, srv: bool,
) -> Option<NativePrimary> {
    if !srv && stride == 0 && !raw && matches!(format, 6..=8)
        && scarlett_shader::emit::native_view_extents()
    {
        let plan = typed_vector_raw_window(offset, len, stride, raw, format, width)?;
        return super::buffer_view_factory::buffer_view_ok(plan.format, plan.first, plan.count, plan.stride, plan.raw, width)
            .then_some(plan);
    }
    native_primary(offset, len, stride, raw, format, width).or_else(|| {
        if !scarlett_shader::emit::native_view_extents() { return None; }
        let plan = vector32_raw_primary(offset, len, stride, raw, format, width)?;
        super::buffer_view_factory::buffer_view_ok(plan.format, plan.first, plan.count, plan.stride, plan.raw, width)
            .then_some(plan)
    })
}

pub(super) fn native_srv_extent_flags(plan: NativePrimary, kind: (u32, bool, u32)) -> u32 {
    use scarlett_shader::emit::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER, SLOT_RAW_PACKED_SHIFT};
    if plan.raw && kind.0 == 0 && !kind.1 && vector32_bytes(kind.2).is_some() {
        let integer = if matches!(kind.2, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18) { SLOT_RGB32_INTEGER } else { 0 };
        let packed = if matches!(kind.2, 10..=14) { kind.2 << SLOT_RAW_PACKED_SHIFT } else { 0 };
        SLOT_RGB32_RAW | integer | packed
    } else { 0 }
}

#[cfg(test)]
#[test]
fn rgb32_srv_geometry_needs_no_alignment_copy() {
    use scarlett_shader::emit::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER};
    for format in 6..=8 {
        for offset in [4, 8, 16, 20, 28, 32] {
            let p = vector32_raw_primary(offset, 24, 0, false, format, 4096).unwrap();
            assert!(p.raw);
            assert_eq!(p.first * 4, offset & !15);
            assert_eq!(u64::from(p.count) * 4, offset % 16 + 24);
            assert_eq!(native_srv_extent_flags(p, (0, false, format)),
                SLOT_RGB32_RAW | if format == 6 { 0 } else { SLOT_RGB32_INTEGER });
        }
    }
    assert!(vector32_raw_primary(12, 24, 0, false, 6, 4096).is_none());
    assert!(vector32_raw_primary(2, 24, 0, false, 6, 4096).is_none());
    assert!(vector32_raw_primary(4, 23, 0, false, 6, 4096).is_none());
    assert!(vector32_raw_primary(4, 24, 0, false, 6, 27).is_none());
    assert!(vector32_raw_primary(4, 24, 0, false, 42, 4096).is_none());
    assert!(vector32_raw_primary(4, 24, 4, false, 6, 4096).is_none());
    assert!(vector32_raw_primary(4, 24, 0, true, 6, 4096).is_none());
}

#[cfg(test)]
#[test]
fn rgb32_uav_raw_geometry_covers_aligned_and_unaligned_views() {
    for format in 6..=8 {
        for offset in (0..64u64).step_by(4) {
            let plan = typed_vector_raw_window(offset, 24, 0, false, format, 4096).unwrap();
            assert!(plan.raw);
            assert_eq!(plan.first * 4, offset & !15);
            assert_eq!(u64::from(plan.count) * 4, offset % 16 + 24);
        }
        assert!(typed_vector_raw_window(2, 24, 0, false, format, 4096).is_none());
        assert!(typed_vector_raw_window(12, 23, 0, false, format, 4096).is_none());
        assert!(typed_vector_raw_window(12, 24, 0, false, format, 35).is_none());
        assert!(typed_vector_raw_window(12, 24, 4, false, format, 4096).is_none());
    }
}

#[cfg(test)]
#[test]
fn vector32_raw_geometry_preserves_owner_and_numeric_kind() {
    use scarlett_shader::emit::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER};
    for (formats, unit) in [(2..=4, 16u64), (16..=18, 8)] {
        for format in formats {
            for at in (4..32u64).step_by(4).filter(|at| at % unit != 0) {
                let plan = vector32_raw_primary(at, 2 * unit, 0, false, format, 4096).unwrap();
                assert!(plan.raw);
                assert_eq!(plan.first * 4, at & !15);
                assert_eq!(u64::from(plan.count) * 4, at % 16 + 2 * unit);
                assert_eq!(native_srv_extent_flags(plan, (0, false, format)),
                    SLOT_RGB32_RAW | if matches!(format, 2 | 16) { 0 } else { SLOT_RGB32_INTEGER });
            }
            assert!(vector32_raw_primary(4, 2 * unit - 1, 0, false, format, 4096).is_none());
            assert!(vector32_raw_primary(4, 2 * unit, 0, false, format, 2 * unit + 3).is_none());
        }
    }
}

#[cfg(test)]
#[test]
fn packed_rgba16_geometry_preserves_original_owner() {
    use scarlett_shader::emit::{SLOT_RGB32_RAW, SLOT_RGB32_INTEGER, SLOT_RAW_PACKED_SHIFT};
    for format in 10..=14 {
        let plan = vector32_raw_primary(4, 16, 0, false, format, 4096).unwrap();
        assert_eq!((plan.first, plan.count, plan.raw), (0, 5, true));
        let integer = if matches!(format, 12 | 14) { SLOT_RGB32_INTEGER } else { 0 };
        assert_eq!(native_srv_extent_flags(plan, (0, false, format)),
            SLOT_RGB32_RAW | integer | (format << SLOT_RAW_PACKED_SHIFT));
        assert!(vector32_raw_primary(2, 16, 0, false, format, 4096).is_none());
        assert!(vector32_raw_primary(4, 15, 0, false, format, 4096).is_none());
    }
}

fn exact_view_geometry(len: u64, stride: u32, raw: bool, format: u32) -> bool {
    native_primary(0, len, stride, raw, format, len).is_some()
}

#[cfg(test)]
#[test]
fn raw_extent_keeps_dword_aligned_subviews_on_the_original_allocation() {
    let format = DXGI_FORMAT_R32_TYPELESS.0 as u32;
    for bias in [0u64, 4, 8, 12] {
        let plan = biased_raw_primary(32 + bias, 64, 0, true, format, 4096).unwrap();
        assert_eq!((plan.first, u64::from(plan.count) * 4), (8, bias + 64));
        assert!(plan.raw);
    }
    let structured = biased_raw_primary(24, 48, 24, false, DXGI_FORMAT_UNKNOWN.0 as u32, 4096).unwrap();
    assert_eq!((structured.first, structured.count, structured.stride, structured.raw), (4, 14, 0, true));
    let structured = biased_raw_primary(8, 48, 24, false, DXGI_FORMAT_UNKNOWN.0 as u32, 4096).unwrap();
    assert_eq!((structured.first, structured.count), (0, 14));
    assert!(biased_raw_primary(8, 44, 24, false, 0, 4096).is_none());
    assert!(biased_raw_primary(8, 48, 3, false, 0, 4096).is_none());
    assert!(biased_raw_primary(8, 4096, 4096, false, 0, 8192).is_none());
    assert!(biased_raw_primary(33, 64, 0, true, format, 4096).is_none());
    assert!(biased_raw_primary(36, 63, 0, true, format, 4096).is_none());
    assert!(biased_raw_primary(36, 64, 0, false, format, 4096).is_none());
    assert!(biased_raw_primary(36, 64, 4, true, format, 4096).is_none());
    assert!(biased_raw_primary(36, 64, 0, true, format, 99).is_none());
    assert!(biased_raw_primary(u64::MAX - 3, 64, 0, true, format, u64::MAX).is_none());
}

#[cfg(test)]
#[test]
fn exact_allocation_only_repairs_geometry_that_a_native_view_can_represent() {
    assert!(exact_view_geometry(64, 0, true, DXGI_FORMAT_R32_TYPELESS.0 as u32));
    assert!(exact_view_geometry(64, 16, false, DXGI_FORMAT_UNKNOWN.0 as u32));
    assert!(exact_view_geometry(64, 0, false, DXGI_FORMAT_R32_UINT.0 as u32));
    assert!(!exact_view_geometry(3, 0, true, DXGI_FORMAT_R32_TYPELESS.0 as u32));
    assert!(!exact_view_geometry(64, 0, true, DXGI_FORMAT_R32_UINT.0 as u32));
    assert!(!exact_view_geometry(64, 0, false, DXGI_FORMAT_UNKNOWN.0 as u32));
    assert!(!exact_view_geometry(0, 16, false, DXGI_FORMAT_UNKNOWN.0 as u32));
}

#[cfg(test)]
#[test]
fn native_primary_preserves_original_byte_span() {
    let typed = native_primary(24, 36, 0, false, 6, 4096).unwrap(); // R32G32B32_FLOAT
    assert_eq!((typed.first, typed.count, typed.raw), (2, 3, false));
    let raw = native_primary(16, 48, 24, false, 0, 4096).unwrap();
    assert_eq!((raw.first, raw.count, raw.stride, raw.raw), (4, 12, 0, true));
    let structured = native_primary(24, 48, 24, false, 0, 4096).unwrap();
    assert_eq!((structured.first, structured.count, structured.stride, structured.raw),
        (1, 2, 24, false));
    assert!(native_primary(8, 48, 24, false, 0, 4096).is_none());
    assert!(native_primary(4, 64, 0, true, 39, 4096).is_none());
    assert!(native_primary(16, 64, 0, true, 39, 79).is_none());
    assert!(native_primary(u64::MAX - 15, 64, 0, true, 39, u64::MAX).is_none());
}

fn portable_twin_exact(offset: u64, start: u64, len: u64) -> bool {
    !offset.is_multiple_of(16)
        && start.is_multiple_of(4)
        && len != 0
        && len.is_multiple_of(4)
        && len <= 64 << 20
        && start.checked_add(len).is_some()
}

#[cfg(test)]
mod portable_twin_tests {
    use super::*;
    #[test]
    fn only_misaligned_whole_dword_views() {
        assert!(portable_twin_exact(8, 0x1008, 64));
        assert!(!portable_twin_exact(16, 0x1010, 64));
        assert!(!portable_twin_exact(2, 0x1002, 64));
        assert!(!portable_twin_exact(8, 0x1008, 6));
        assert!(!portable_twin_exact(8, 0x1008, (64 << 20) + 4));
        assert!(!portable_twin_exact(8, u64::MAX - 3, 4));
    }
}
