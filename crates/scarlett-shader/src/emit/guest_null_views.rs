//! Type-compatible null descriptors for the capped host view heap.
//!
//! The immutable bank ends at the canonical null index. Its native slot
//! is `null_slot - offset`; offset zero preserves the float Texture2D SRV.
//! Both native creation and shader selection consume this same ABI.

use super::bitcode::{Attr, Cast, Term, V};
use super::shader::Shader;

pub const GUEST_VIEW_NULL_BANK_ABI: u32 = 1;
pub const GUEST_VIEW_NULL_BANK_COUNT: u32 = 1050;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestNullFormat {
    Float4,
    Uint32,
    /// Typed 64-bit atomics use a native R32G32_UINT view.
    Uint64,
    Raw,
    Structured(u32),
    Constant,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GuestNullSpec {
    /// DXIL resource kind, not a D3D12 SRV/UAV dimension enum.
    pub kind: u32,
    pub uav: bool,
    pub format: GuestNullFormat,
}

impl GuestNullSpec {
    /// The exact annotation expected by the shader, without ROV/coherent
    /// flags: those affect access ordering, not native descriptor layout.
    pub fn properties(self) -> (u32, u32) {
        let detail = match self.format {
            GuestNullFormat::Float4 => 0x409,
            GuestNullFormat::Uint32 => 0x105,
            GuestNullFormat::Uint64 => 0x107,
            GuestNullFormat::Raw => 0,
            GuestNullFormat::Structured(stride) => stride,
            GuestNullFormat::Constant => 0x1_0000,
        };
        (self.kind | if self.uav { 0x1000 } else { 0 }, detail)
    }
}

const SRV_TEXTURES: [u32; 6] = [2, 1, 4, 5, 6, 7];
const UAV_TEXTURES: [u32; 5] = [1, 2, 4, 6, 7];
const FORMATS: [GuestNullFormat; 3] = [
    GuestNullFormat::Float4,
    GuestNullFormat::Uint32,
    GuestNullFormat::Uint64,
];

/// A fixed native descriptor specification, in shader-visible bank order.
/// Structured views cover every 4-byte stride accepted by this translator
/// through D3D12's 2048-byte structure-size limit, separately for SRV/UAV.
pub fn guest_view_null_spec(offset: u32) -> Option<GuestNullSpec> {
    use GuestNullFormat::*;
    let (kind, uav, format) = match offset {
        0..=5 => (SRV_TEXTURES[offset as usize], false, Float4),
        6 => (11, false, Raw),
        7 => (11, true, Raw),
        8 => (10, false, Float4),
        9 => (10, true, Float4),
        10 => (13, false, Constant),
        11..=25 => {
            let entry = offset - 11;
            (
                UAV_TEXTURES[(entry / 3) as usize],
                true,
                FORMATS[(entry % 3) as usize],
            )
        }
        26..=1049 => {
            let entry = offset - 26;
            (12, entry >= 512, Structured((entry % 512 + 1) * 4))
        }
        _ => return None,
    };
    Some(GuestNullSpec { kind, uav, format })
}

/// Offset below the canonical null slot for these DXIL properties.
/// Unsupported properties are rejected, never assigned a different type's
/// null descriptor. Native bank creation uses [`guest_view_null_spec`].
pub fn guest_view_null_offset(props: (u32, u32)) -> Option<u32> {
    // ROV and globally coherent accesses use the same native descriptor.
    if props.0 & !0x70ff != 0 {
        return None;
    }
    let kind = props.0 & 0xff;
    let uav = props.0 & 0x1000 != 0;
    match (kind, uav, props.1) {
        (11, _, 0) => Some(6 + u32::from(uav)),
        (10, _, 0x409) => Some(8 + u32::from(uav)),
        (13, false, 0x1_0000) => Some(10),
        (12, _, stride) if (4..=2048).contains(&stride) && stride % 4 == 0 => {
            Some(26 + u32::from(uav) * 512 + stride / 4 - 1)
        }
        (_, false, 0x409) => SRV_TEXTURES
            .iter()
            .position(|&k| k == kind)
            .map(|k| k as u32),
        (_, true, component) => {
            let format = match component {
                0x409 => 0,
                0x105 => 1,
                0x107 => 2,
                _ => return None,
            };
            let dimension = UAV_TEXTURES.iter().position(|&k| k == kind)? as u32;
            Some(11 + dimension * 3 + format)
        }
        _ => None,
    }
}

impl Shader {
    /// Applied after the physical clamp, while stride metadata continues
    /// to use the canonical null index. Every valid resident index remains
    /// untouched; only the sentinel chooses a type-compatible bank entry.
    pub(crate) fn guest_null_index(
        &mut self,
        block: usize,
        index: V,
        null_slot: u32,
        props: (u32, u32),
    ) -> V {
        let offset = guest_view_null_offset(props)
            .expect("a heap view type must have a compatible null descriptor");
        if offset == 0 {
            return index;
        }
        let native = null_slot
            .checked_sub(offset)
            .expect("the null bank fits the native heap");
        let canonical = self.m.i32(null_slot);
        let is_null = self
            .m
            .cmp(block, super::bitcode::pred::EQ, index, canonical);
        let native = self.m.i32(native);
        self.m.select(block, is_null, native, index)
    }
}

/// Native acceptance shader: one thread maps an invalid guest index, then
/// actually reads/writes compatible null buffer, texture and CBV views.
/// Bind t250 and root UAV u0 in space 1, plus the heap containing the null
/// bank. Eight output words must be `[null_slot, 0, 0, 0, 0, 0, 0, 0]`.
pub fn guest_view_null_probe(null_slot: u32) -> Vec<u8> {
    assert!(null_slot >= GUEST_VIEW_NULL_BANK_COUNT - 1);
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let invalid = s.m.i32(u32::MAX);
    let mapped = s.guest_view_index_bounded(b, invalid, null_slot);
    let zero = s.m.i32(0);
    let unused = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let handle = |s: &mut Shader, props| {
        let physical = s.guest_null_index(b, mapped, null_slot, props);
        s.heap_handle_at(b, physical, false, false, props, true)
    };
    let buffer_read = |s: &mut Shader, h, structured: bool| {
        let offset = if structured { zero } else { unused };
        let r = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[h, zero, offset, mask, align],
        );
        let f = s.m.extract(b, r, 0);
        s.m.cast(b, Cast::Bitcast, f, s.t.i32)
    };
    let buffer_write = |s: &mut Shader, h, structured: bool| {
        let offset = if structured { zero } else { unused };
        let value = s.m.i32(0x1357_9bdf);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[h, zero, offset, value, unused, unused, unused, mask, align],
        );
    };
    let raw_srv = handle(&mut s, (11, 0));
    let raw_srv_value = buffer_read(&mut s, raw_srv, false);
    let raw_uav = handle(&mut s, (0x100b, 0));
    buffer_write(&mut s, raw_uav, false);
    let raw_uav_value = buffer_read(&mut s, raw_uav, false);
    let texture_read = |s: &mut Shader, h, uav: bool| {
        let mip = if uav { unused } else { zero };
        let r = s.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            66,
            &[h, mip, zero, zero, unused, unused, unused, unused],
        );
        let f = s.m.extract(b, r, 0);
        s.m.cast(b, Cast::Bitcast, f, s.t.i32)
    };
    let texture_srv = handle(&mut s, (2, 0x409));
    let texture_srv_value = texture_read(&mut s, texture_srv, false);
    let texture_uav = handle(&mut s, (0x1002, 0x409));
    let bits = s.m.i32(0x3f80_0000);
    let f = s.m.cast(b, Cast::Bitcast, bits, s.t.f32);
    let all = s.m.i8(15);
    s.op(
        b,
        "textureStore.f32",
        Attr::NoUnwind,
        s.t.void,
        67,
        &[texture_uav, zero, zero, unused, f, f, f, f, all],
    );
    s.flags |= super::shader::flags::TYPED_UAV_LOADS;
    let texture_uav_value = texture_read(&mut s, texture_uav, true);
    let cbv = handle(&mut s, (13, 0x1_0000));
    let cbv_value = s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[cbv, zero],
    );
    let cbv_value = s.m.extract(b, cbv_value, 0);
    let structured_srv = handle(&mut s, (12, 2048));
    let structured_srv_value = buffer_read(&mut s, structured_srv, true);
    let structured_uav = handle(&mut s, (0x100c, 4));
    buffer_write(&mut s, structured_uav, true);
    let structured_uav_value = buffer_read(&mut s, structured_uav, true);
    let output = s.root_uav_handle(0);
    for (i, value) in [
        mapped,
        raw_srv_value,
        raw_uav_value,
        texture_srv_value,
        texture_uav_value,
        cbv_value,
        structured_srv_value,
        structured_uav_value,
    ]
    .into_iter()
    .enumerate()
    {
        let byte = s.m.i32(i as u32 * 4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[
                output, byte, unused, value, unused, unused, unused, mask, align,
            ],
        );
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_null_bank_is_complete_nonaliasing_and_type_exact() {
        let mut properties = std::collections::BTreeSet::new();
        for offset in 0..GUEST_VIEW_NULL_BANK_COUNT {
            let spec = guest_view_null_spec(offset).expect("every reserved slot initialized");
            assert!(
                properties.insert(spec.properties()),
                "distinct native type/stride slots"
            );
            assert_eq!(guest_view_null_offset(spec.properties()), Some(offset));
            let (kind, detail) = spec.properties();
            assert_eq!(
                guest_view_null_offset((kind | 0x6000, detail)),
                Some(offset)
            );
        }
        assert_eq!(guest_view_null_offset((2, 0x409)), Some(0));
        assert_eq!(guest_view_null_offset((11, 0)), Some(6));
        assert_eq!(guest_view_null_offset((0x100b, 0)), Some(7));
        assert_eq!(guest_view_null_offset((0x1002, 0x105)), Some(15));
        assert_eq!(guest_view_null_offset((0x1002, 0x107)), Some(16));
        assert_eq!(guest_view_null_offset((12, 4)), Some(26));
        assert_eq!(guest_view_null_offset((12, 2048)), Some(537));
        assert_eq!(guest_view_null_offset((0x100c, 4)), Some(538));
        assert_eq!(guest_view_null_offset((0x100c, 2048)), Some(1049));
        assert!(guest_view_null_spec(GUEST_VIEW_NULL_BANK_COUNT).is_none());
        for props in [
            (12, 0),
            (12, 2),
            (12, 2052),
            (12, u32::MAX),
            (2, 0x405),
            (3, 0x409),
            (9, 0x409),
            (0x1005, 0x409),
            (0x100d, 0x1_0000),
            (0x800b, 0),
        ] {
            assert!(
                guest_view_null_offset(props).is_none(),
                "reject incompatible {props:?}"
            );
        }
    }
}
