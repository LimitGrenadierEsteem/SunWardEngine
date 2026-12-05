//! Opt-in private bindless ABI. Not selected for original guest shaders.
//! Logical indices are clamped to a final null entry. The CPU producer
//! supplies type-compatible null descriptors and immutable physical indices.
use super::{
    bitcode::{Attr, Bin, Cast, Term},
    shader::Shader,
};
pub const BINDLESS_MAPPING_ABI: u32 = 1;
pub const BINDLESS_MAPPING_SLOT: u8 = 251;
pub const BINDLESS_LOGICAL_LIMIT: u32 = 4096;
pub const BINDLESS_MAPPING_WORDS: usize = (BINDLESS_LOGICAL_LIMIT as usize + 1) * 2;
#[derive(Clone, Copy)]
pub(crate) enum View {
    Main,
    Twin,
}
impl Shader {
    /// Explicit remap before opcode 218. No implicit rewriting of raw
    /// offsets, samplers, runtime-internal handles or legacy guest indices.
    pub(crate) fn mapped_texture_handle(
        &mut self,
        block: usize,
        index: super::bitcode::V,
        view: View,
        nonuniform: bool,
    ) -> super::bitcode::V {
        let last = self.m.i32(BINDLESS_LOGICAL_LIMIT);
        let index = self.op(
            block,
            "binary.i32",
            Attr::ReadNone,
            self.t.i32,
            40,
            &[index, last],
        );
        let shift = self.m.i32(3);
        let byte = self.m.bin(block, Bin::Shl, index, shift);
        let byte = match view {
            View::Main => byte,
            View::Twin => {
                let four = self.m.i32(4);
                self.m.bin(block, Bin::Add, byte, four)
            }
        };
        let mapping = self.root_srv_handle(BINDLESS_MAPPING_SLOT);
        let iu = self.m.undef(self.t.i32);
        let mask = self.m.i8(1);
        let align = self.m.i32(4);
        let loaded = self.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.t.res_ret,
            139,
            &[mapping, byte, iu, mask, align],
        );
        let value = self.m.extract(block, loaded, 0);
        let physical = self.m.cast(block, Cast::Bitcast, value, self.t.i32);
        self.heap_handle_at(block, physical, false, nonuniform, (2, 0x409), true)
    }
}
/// Diagnostic shader emitted by the same DXIL emitter as translated guest
/// shaders. Four lanes read different logical indices, both main and twin.
/// Output is two RGBA float4 values per lane. Not an original guest shader.
pub fn bindless_mapping_probe() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([4, 1, 1]);
    let b = s.entry;
    let zero = s.m.i32(0);
    let lane = s.op(
        b,
        "threadIdInGroup.i32",
        Attr::ReadNone,
        s.t.i32,
        95,
        &[zero],
    );
    let base = s.m.i32(37);
    let index = s.m.bin(b, Bin::Add, lane, base);
    // Last lane exercises out-of-range logical input.
    let three = s.m.i32(3);
    let cond = s.m.cmp(b, super::bitcode::pred::EQ, lane, three);
    let far = s.m.i32(u32::MAX);
    let index = s.m.select(b, cond, far, index);
    let shift = s.m.i32(5);
    let offset = s.m.bin(b, Bin::Shl, lane, shift);
    let output = s.root_uav_handle(0);
    for (n, view) in [View::Main, View::Twin].into_iter().enumerate() {
        let h = s.mapped_texture_handle(b, index, view, true);
        let iu = s.m.undef(s.t.i32);
        let v = s.op(
            b,
            "textureLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            66,
            &[h, zero, zero, zero, iu, iu, iu, iu],
        );
        let values: [super::bitcode::V; 4] = std::array::from_fn(|i| {
            let f = s.m.extract(b, v, i as u32);
            s.m.cast(b, Cast::Bitcast, f, s.t.i32)
        });
        let add = s.m.i32((n * 16) as u32);
        let at = s.m.bin(b, Bin::Add, offset, add);
        let mask = s.m.i8(15);
        let align = s.m.i32(4);
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[
                output, at, iu, values[0], values[1], values[2], values[3], mask, align,
            ],
        );
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}
