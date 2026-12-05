//! Guest view indices on hosts whose shader-visible heap is capped.
//!
//! The root SRV points to an immutable 256-byte root in a shared 64 MiB
//! arena: the guest count, the root's absolute arena offset, then absolute
//! offsets to 256-entry middle blocks. Each middle entry names a 256-entry
//! mapping page, also by absolute arena offset. Small copy-on-write blocks
//! let retained versions share the unchanged mapping without copying a
//! large flat directory for every descriptor publication.
//! There is a mapping entry for the invalid-index sentinel at `count`,
//! including a separate last page when the count is page aligned. The CPU
//! checks `count <= GUEST_VIEW_MAPPING_LIMIT`, and pins the directory,
//! copy-on-write pages and physical descriptors until the list retires.
//! Tables and runtime-owned physical handles never pass through this ABI.

use super::bitcode::{Attr, Bin, Cast, Tag, Term, V};
use super::shader::Shader;

pub const GUEST_VIEW_MAPPING_ABI: u32 = 3;
pub const GUEST_VIEW_MAPPING_SLOT: u8 = 250;
pub const GUEST_VIEW_MAPPING_LIMIT: u32 = 1 << 21;
pub const GUEST_VIEW_MAPPING_PAGE_SHIFT: u32 = 8;
pub const GUEST_VIEW_MAPPING_PAGE_ENTRIES: u32 = 1 << GUEST_VIEW_MAPPING_PAGE_SHIFT;
pub const GUEST_VIEW_MAPPING_PAGE_BYTES: u32 = GUEST_VIEW_MAPPING_PAGE_ENTRIES * 4;
pub const GUEST_VIEW_MAPPING_MIDDLE_SHIFT: u32 = 8;
pub const GUEST_VIEW_MAPPING_MIDDLE_ENTRIES: u32 = 1 << GUEST_VIEW_MAPPING_MIDDLE_SHIFT;
pub const GUEST_VIEW_MAPPING_MIDDLE_BYTES: u32 = GUEST_VIEW_MAPPING_MIDDLE_ENTRIES * 4;
pub const GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS: u32 = 2;
pub const GUEST_VIEW_MAPPING_ROOT_BYTES: u32 = 256;
pub const GUEST_VIEW_MAPPING_ARENA_BYTES: u32 = 64 << 20;
pub const GUEST_VIEW_MAPPING_DIRECTORY_BYTES: u32 = 4 << 20;
pub const GUEST_VIEW_MAPPING_DATA_END: u32 = 60 << 20;
pub const GUEST_VIEW_MAPPING_MAX_PAGE_OFFSET: u32 =
    GUEST_VIEW_MAPPING_DATA_END - GUEST_VIEW_MAPPING_PAGE_BYTES;

fn enabled_for_limit(null_slot: u32) -> bool {
    null_slot != 0 && null_slot < GUEST_VIEW_MAPPING_LIMIT - 1
}

#[cfg(test)]
thread_local! {
    static MAPPING_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A device-level translation policy, independent of the currently bound
/// heap. Every view heap bound to these shaders supplies this ABI, including
/// small heaps. Uncapped hosts retain their existing direct layout.
pub fn guest_view_mapping() -> bool {
    #[cfg(test)]
    if let Some(enabled) = MAPPING_HERE.get() {
        return enabled;
    }
    enabled_for_limit(super::view_heap_limit())
}

impl Shader {
    pub(crate) fn guest_view_index(&mut self, block: usize, index: V) -> V {
        self.guest_view_index_bounded(block, index, super::view_heap_limit())
    }

    pub(super) fn guest_view_index_bounded(&mut self, block: usize, index: V, null_slot: u32) -> V {
        let mapping = self.root_srv_handle(GUEST_VIEW_MAPPING_SLOT);
        let load = |s: &mut Self, byte: V| {
            let unused = s.m.undef(s.t.i32);
            let mask = s.m.i8(1);
            let align = s.m.i32(4);
            let value = s.op(
                block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[mapping, byte, unused, mask, align],
            );
            let word = s.m.extract(block, value, 0);
            s.m.cast(block, Cast::Bitcast, word, s.t.i32)
        };
        let zero = self.m.i32(0);
        let count = load(self, zero);
        let maximum = self.m.i32(GUEST_VIEW_MAPPING_LIMIT);
        let count = self.op(
            block,
            "binary.i32",
            Attr::ReadNone,
            self.t.i32,
            40,
            &[count, maximum],
        );
        self.m.tag(count, Tag::Clamp);
        // Clamp BEFORE directory/page arithmetic. Invalid indices, including
        // u32::MAX, read the null sentinel at count, without wrapping.
        let index = self.op(
            block,
            "binary.i32",
            Attr::ReadNone,
            self.t.i32,
            40,
            &[index, count],
        );
        self.m.tag(index, Tag::Clamp);
        let four = self.m.i32(4);
        let root_offset = load(self, four);
        let maximum = self.m.i32(GUEST_VIEW_MAPPING_DIRECTORY_BYTES);
        let root_offset = self.op(
            block,
            "binary.i32",
            Attr::ReadNone,
            self.t.i32,
            40,
            &[root_offset, maximum],
        );
        self.m.tag(root_offset, Tag::Clamp);
        // Absolute arena offsets make middle/leaf blocks shareable between
        // roots at different addresses. Subtraction is wrapping unsigned
        // arithmetic; do not attach no-wrap flags to this operation.
        let relative = |s: &mut Self, absolute: V| {
            let offset = s.m.bin(block, Bin::Sub, absolute, root_offset);
            // The real root begins below 4 MiB. A bounded relative offset
            // plus any 1 KiB block entry remains below the 64 MiB arena end,
            // including corrupt root headers and corrupt/wrapped pointers.
            let maximum = s.m.i32(GUEST_VIEW_MAPPING_MAX_PAGE_OFFSET);
            let offset = s.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                s.t.i32,
                40,
                &[offset, maximum],
            );
            s.m.tag(offset, Tag::Clamp);
            let aligned = s.m.i32(!3u32);
            s.m.bin(block, Bin::And, offset, aligned)
        };
        let shift = self.m.i32(GUEST_VIEW_MAPPING_PAGE_SHIFT);
        let page = self.m.bin(block, Bin::LShr, index, shift);
        let shift = self.m.i32(GUEST_VIEW_MAPPING_MIDDLE_SHIFT);
        let top = self.m.bin(block, Bin::LShr, page, shift);
        let header = self.m.i32(GUEST_VIEW_MAPPING_ROOT_HEADER_WORDS);
        let directory_word = self.m.bin(block, Bin::Add, top, header);
        let two = self.m.i32(2);
        let directory_byte = self.m.bin(block, Bin::Shl, directory_word, two);
        let middle_absolute = load(self, directory_byte);
        let middle_offset = relative(self, middle_absolute);
        let mask = self.m.i32(GUEST_VIEW_MAPPING_MIDDLE_ENTRIES - 1);
        let middle_entry = self.m.bin(block, Bin::And, page, mask);
        let middle_byte = self.m.bin(block, Bin::Shl, middle_entry, two);
        let byte = self.m.bin(block, Bin::Add, middle_offset, middle_byte);
        let page_absolute = load(self, byte);
        let page_offset = relative(self, page_absolute);
        let mask = self.m.i32(GUEST_VIEW_MAPPING_PAGE_ENTRIES - 1);
        let entry = self.m.bin(block, Bin::And, index, mask);
        let entry_byte = self.m.bin(block, Bin::Shl, entry, two);
        let byte = self.m.bin(block, Bin::Add, page_offset, entry_byte);
        let physical = load(self, byte);
        // Keep metadata lookups bounded too, before heap_handle_at applies
        // its final physical-heap guard. A bad map word cannot bypass it.
        if null_slot != 0 {
            let null = self.m.i32(null_slot);
            let physical = self.op(
                block,
                "binary.i32",
                Attr::ReadNone,
                self.t.i32,
                40,
                &[physical, null],
            );
            self.m.tag(physical, Tag::Clamp);
            physical
        } else {
            physical
        }
    }
}

const PROBE_INDICES: [u32; 8] = [
    0,
    737_855,
    999_999,
    1_000_000,
    1_245_183,
    1_245_184,
    u32::MAX,
    12_345,
];

fn probe(null_slot: u32, root_output: bool) -> Vec<u8> {
    probe_indices(null_slot, root_output, &PROBE_INDICES)
}

fn probe_indices(null_slot: u32, root_output: bool, indices: &[u32]) -> Vec<u8> {
    assert!(!indices.is_empty() && indices.len() <= 1024);
    let mut s = Shader::new(false);
    s.threads = Some([indices.len() as u32, 1, 1]);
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
    let mut index = s.m.i32(indices[0]);
    for (n, &value) in indices.iter().enumerate().skip(1) {
        let n = s.m.i32(n as u32);
        let selected = s.m.cmp(b, super::bitcode::pred::EQ, lane, n);
        let value = s.m.i32(value);
        index = s.m.select(b, selected, value, index);
    }
    let physical = s.guest_view_index_bounded(b, index, null_slot);
    let output = if root_output {
        s.root_uav_handle(0)
    } else {
        // Test harness output is a physical UAV at slot zero, never remapped.
        s.heap_handle_at(b, zero, false, false, (0x100b, 0), true)
    };
    let two = s.m.i32(2);
    let byte = s.m.bin(b, Bin::Shl, lane, two);
    let unused = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            output, byte, unused, physical, unused, unused, unused, mask, align,
        ],
    );
    s.m.terminate(b, Term::Ret);
    s.finish()
}

/// Eight threads write the resolved indices for 0, 737855, 999999, 1000000,
/// 1245183, 1245184, u32::MAX and 12345 to root UAV u0, space 1.
/// Bind the guest mapping root SRV and dispatch one group. This exercises
/// the same bounded lookup as guest shaders without dereferencing any
/// descriptor; `null_slot` is the host heap's reserved last slot.
pub fn guest_view_mapping_probe(null_slot: u32) -> Vec<u8> {
    probe(null_slot, true)
}

/// Native publication acceptance shader. One thread maps two guest indices
/// through the production directory/page lookup, reads word zero through a
/// raw SRV and a CBV, and writes the two values to root UAV u0, space 1.
/// Bind the immutable mapping at root SRV t250, space 1, and its retained
/// physical view heap, then dispatch one group. Reusing the shader with old
/// and new mapping snapshots checks descriptor contents, not only indices.
pub fn guest_view_buffer_probe(
    null_slot: u32,
    guest_srv_index: u32,
    guest_cbv_index: u32,
) -> Vec<u8> {
    assert!(null_slot >= super::GUEST_VIEW_NULL_BANK_COUNT - 1);
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let handle = |s: &mut Shader, guest: u32, props| {
        let guest = s.m.i32(guest);
        let physical = s.guest_view_index_bounded(b, guest, null_slot);
        let physical = s.guest_null_index(b, physical, null_slot, props);
        // The lookup already bounds the physical index; the typed-null
        // selection stays in the reserved bank below that same bound.
        s.heap_handle_at(b, physical, false, false, props, true)
    };
    let raw = handle(&mut s, guest_srv_index, (11, 0));
    let constants = handle(&mut s, guest_cbv_index, (13, 0x1_0000));
    let zero = s.m.i32(0);
    let unused = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let raw_value = s.op(
        b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139,
        &[raw, zero, unused, mask, align],
    );
    let raw_value = s.m.extract(b, raw_value, 0);
    let raw_value = s.m.cast(b, Cast::Bitcast, raw_value, s.t.i32);
    let constant_value = s.op(
        b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59,
        &[constants, zero],
    );
    let constant_value = s.m.extract(b, constant_value, 0);
    let output = s.root_uav_handle(0);
    for (i, value) in [raw_value, constant_value].into_iter().enumerate() {
        let byte = s.m.i32(i as u32 * 4);
        s.op(
            b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
            &[output, byte, unused, value, unused, unused, unused, mask, align],
        );
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}

#[cfg(test)]
mod tests;

/// A real translated scalar heap read fixture, not a second hand-written
/// implementation of the shader lowering. User constants select source
/// guest slot and output guest slot. Read the first, last and out-of-range
/// dwords of a sixteen-byte constant and store them through a RAW UAV.
#[cfg(feature="diagnostics")]
pub fn native_constant_heap_probe() -> super::HostShader {
    use crate::{io,ir,resource,structure};
    use crate::native::{NativeProgram,HwStage,RootParam,RootType,StageIo,ComputeIo};
    use super::{HostShader,lower};
    let mut words=vec![
        0xbe850380u32, // s5=0
        0x8f068500, // s6=s0<<5
        0x8f078501, // s7=s1<<5
        0xf4080202, 6<<25, // s_load_dwordx4 s[8:11], s[4:5], s6
        0xf4080302, 7<<25, // s_load_dwordx4 s[12:15], s[4:5], s7
    ];
    for (i,off) in [0u32,12,16].into_iter().enumerate(){
        let reg=16+i as u32;
        words.extend([0xf4200004|(reg<<6),0xfa000000|off,
            0x7e000200|reg,0xe0700000|(i as u32*4),0x80030000]);
    }
    words.push(0xbf810000);
    let native=NativeProgram{
        stage:HwStage::Cs,wave64:false,vgprs:8,
        layout:vec![
            RootParam{root:RootType::Constants,table_offset_dwords:0,sgprs:4,base_register:0,user_data:0,slot:0},
            RootParam{root:RootType::ResourceHeap,table_offset_dwords:0,sgprs:1,base_register:0,user_data:4,slot:1},
        ],
        used:Vec::new(),io:StageIo::Cs(ComputeIo{rsrc2:5<<1,threads:[1,1,1]}),
        code:words.into_iter().flat_map(u32::to_le_bytes).collect(),
    };
    let p=ir::build(&native.code,native.wave64,native.vgprs).unwrap();
    let st=structure::structure(&p).unwrap();
    let res=resource::track(&p,&native.layout,native.stage,Some(&st)).unwrap();
    let io=io::raise(&p,&native).unwrap();
    let l=lower::lower(&lower::Parts{native:&native,p:&p,st:&st,io:&io,res:&res,
        inputs:Vec::new(),outputs:Vec::new(),prims:Vec::new(),mesh_stride:0}).unwrap();
    HostShader{stage:HwStage::Cs,dxil:l.dxil,user_data:l.user_data,samplers:l.samplers,
        static_samplers:Vec::new(),root_cbvs:l.root_cbvs,root_srvs:l.root_srvs,
        root_uavs:l.root_uavs,root_indexed_views:res.root_indexed_views}
}
