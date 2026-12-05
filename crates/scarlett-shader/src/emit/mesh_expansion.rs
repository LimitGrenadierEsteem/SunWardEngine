//! Explicit mesh-to-compute expansion contract for raster-only adapters.
//! The runtime's optional compute/raster backend binds a private scratch
//! resource and replays its primitives; native mesh shaders are unchanged.
use super::{HostShader, ShaderError, container::SigElement};

/// Reserved private output UAV (space 1), never a guest descriptor.
pub const MESH_EXPANSION_UAV: u8 = 249;
const _: () = assert!(MESH_EXPANSION_UAV < super::GUEST_VIEW_MAPPING_SLOT);
/// Host-only user-data word: logical first group of this bounded batch.
pub const USER_MESH_GROUP_BASE: u32 = 0x107;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshAttribute {
    pub name: String,
    pub semantic_index: u32,
    pub kind: u8,
    pub component_type: u8,
    pub interpolation: u8,
    pub components: u8,
    pub written_mask: u8,
    pub register: Option<u32>,
    pub column: u8,
    pub offset: u32,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshExpansionLayout {
    pub vertices: u32,
    pub primitives: u32,
    pub vertex_stride: u32,
    pub primitive_stride: u32,
    pub primitives_offset: u32,
    pub group_bytes: u32,
    pub vertex_attributes: Vec<MeshAttribute>,
    pub primitive_attributes: Vec<MeshAttribute>,
}
impl MeshExpansionLayout {
    pub(crate) fn new(vertices: u32, primitives: u32,
        outputs: &[SigElement], prims: &[SigElement]) -> Option<Self> {
        if vertices == 0 || primitives == 0 || vertices > 256 || primitives > 256 {
            return None;
        }
        let vertex_stride = u32::try_from(outputs.len()).ok()?.checked_mul(16)?;
        let primitive_stride = u32::try_from(prims.len()).ok()?.checked_mul(16)?.checked_add(12)?;
        let primitives_offset = vertices.checked_mul(vertex_stride)?;
        let group_bytes = primitives_offset.checked_add(primitives.checked_mul(primitive_stride)?)?;
        if vertex_stride == 0 || group_bytes == 0 { return None; }
        let attrs = |v: &[SigElement], base: u32| v.iter().enumerate().map(|(i,e)| MeshAttribute {
            name: e.name.clone(), semantic_index: e.index, kind: e.kind,
            component_type: e.comp, interpolation: e.interp, components: e.cols,
            written_mask: e.usage, register: e.row, column: e.col, offset: base + i as u32 * 16,
        }).collect();
        Some(Self { vertices, primitives, vertex_stride, primitive_stride,
            primitives_offset, group_bytes, vertex_attributes: attrs(outputs, 0),
            primitive_attributes: attrs(prims, 12) })
    }

    /// The caller must allocate this much memory, bind it at
    /// MESH_EXPANSION_UAV and keep it through the GPU fence. The expansion
    /// initializes every record, so the allocation may be reused. Only 1-D
    /// mesh dispatches are supported by this first expansion backend.
    pub fn required_bytes(&self, groups: [u32;3]) -> Option<u64> {
        if groups[1..] != [1,1] || groups[0] == 0 || groups[0] > 65535 { return None; }
        let size = u64::from(self.group_bytes).checked_mul(u64::from(groups[0]))?;
        (size <= u64::from(u32::MAX)).then_some(size)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshExpansion {
    pub compute: HostShader,
    pub layout: MeshExpansionLayout,
}
/// Translate a triangle mesh program to SM 6.6 compute output records.
/// The caller is responsible for a bounded native UAV and the subsequent
/// ordered raster pass. This API never enables unsupported mesh hardware.
pub fn translate_mesh_expansion(container: &[u8]) -> Result<MeshExpansion, ShaderError> {
    super::translate_mesh_expansion_inner(container)
}


/// Private root SRV of the generated vertex shader, bound to the exact
/// resource the expansion dispatch wrote (after a UAV->SRV transition).
pub const MESH_RASTER_SRV: u8 = MESH_EXPANSION_UAV;

impl MeshExpansionLayout {
    /// Vertex count of the conventional non-indexed triangle list. The
    /// vertex shader pulls the real index and attributes from the expansion.
    pub fn draw_vertices(&self, groups: [u32;3]) -> Option<u32> {
        self.required_bytes(groups)?;
        groups[0].checked_mul(self.primitives)?.checked_mul(3)
    }

    /// Build a conventional vertex shader for the supported mesh output
    /// signature. Per-primitive arbitrary attributes are replicated with
    /// constant interpolation. Special system outputs are refused until
    /// their exact raster semantics are implemented.
    pub fn raster_vertex_shader(&self) -> Result<HostShader, ShaderError> {
        use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
        use super::shader::Shader;
        let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
        if self.vertices == 0 || self.primitives == 0
            || self.vertices > 256 || self.primitives > 256
            || self.vertex_stride != self.vertex_attributes.len() as u32 * 16
            || self.primitive_stride != self.primitive_attributes.len() as u32 * 16 + 12
            || self.primitives_offset != self.vertices * self.vertex_stride
            || self.group_bytes != self.primitives_offset + self.primitives * self.primitive_stride
        { return Err(unsupported("invalid mesh raster layout")); }
        if self.vertex_attributes.iter().filter(|a| a.kind == 3 && a.components == 4 && a.component_type == 9).count() != 1
            || self.vertex_attributes.iter().any(|a| !matches!(a.kind, 0|3|6|7))
            || self.primitive_attributes.iter().any(|a| a.kind != 0)
        { return Err(unsupported("mesh raster system output is unsupported")); }
        let attrs: Vec<_> = self.vertex_attributes.iter().map(|a|(false,a))
            .chain(self.primitive_attributes.iter().map(|a|(true,a))).collect();
        if attrs.len() > 32 || attrs.iter().any(|(_,a)| a.components==0 || a.components>4 || !matches!(a.component_type,4|5|9)) {
            return Err(unsupported("mesh raster output signature is unsupported"));
        }
        let mut keys = std::collections::BTreeSet::new();
        if attrs.iter().any(|(_,a)| !keys.insert((a.name.to_ascii_lowercase(),a.semantic_index))) {
            return Err(unsupported("mesh raster duplicate semantic"));
        }
        // A conventional VS must preserve the packed vertex signature of
        // the mesh producer. Splitting TEXCOORD.xyz / TEXCOORD.w into
        // unrelated registers changes the linkage contract with the PS.
        let mut rows = [0u8;32];
        let mut vertex_end=0u32;
        for a in &self.vertex_attributes {
            let row=a.register.ok_or_else(||unsupported("mesh raster unassigned vertex register"))?;
            if row>=32 || u16::from(a.column)+u16::from(a.components)>4 {
                return Err(unsupported("mesh raster vertex register outside signature"));
            }
            let mask=((1u8<<a.components)-1)<<a.column;
            if rows[row as usize]&mask!=0 {return Err(unsupported("mesh raster overlapping vertex signature"));}
            rows[row as usize]|=mask;
            vertex_end=vertex_end.max(row+1);
        }
        let mut primitive_row=vertex_end;
        if vertex_end as usize+self.primitive_attributes.len()>32 {
            return Err(unsupported("mesh raster primitive signature exceeds register limit"));
        }
        let mut s = Shader::new(false);
        s.inputs.push(SigElement { name:"SV_VertexID".into(), index:0, kind:1,
            comp:5, interp:0, row:Some(0), col:0, cols:1, usage:1, half:false });
        let b=s.entry;
        let args=[s.m.i32(0),s.m.i32(0),s.m.i8(0),s.m.undef(s.t.i32)];
        let id=s.op(b,"loadInput.i32",Attr::ReadNone,s.t.i32,4,&args);
        let three=s.m.i32(3);
        let primitive=s.m.bin(b,Bin::UDiv,id,three);
        let corner=s.m.bin(b,Bin::URem,id,three);
        let np=s.m.i32(self.primitives);
        let group=s.m.bin(b,Bin::UDiv,primitive,np);
        let primitive=s.m.bin(b,Bin::URem,primitive,np);
        let stride=s.m.i32(self.group_bytes);
        let group=s.m.bin(b,Bin::Mul,group,stride);
        let stride=s.m.i32(self.primitive_stride);
        let p=s.m.bin(b,Bin::Mul,primitive,stride);
        let offset=s.m.i32(self.primitives_offset);
        let p=s.m.bin(b,Bin::Add,p,offset);
        let p=s.m.bin(b,Bin::Add,group,p);
        let four=s.m.i32(4);
        let corner=s.m.bin(b,Bin::Mul,corner,four);
        let index_at=s.m.bin(b,Bin::Add,p,corner);
        let h=s.root_srv_handle(MESH_RASTER_SRV);
        let load = |s:&mut Shader, at:V| {
            let args=[h,at,s.m.undef(s.t.i32),s.m.i8(1),s.m.i32(4)];
            let result=s.op(b,"rawBufferLoad.f32",Attr::ReadOnly,s.t.res_ret,139,&args);
            s.m.extract(b,result,0)
        };
        let idx=load(&mut s,index_at);
        let idx=s.m.cast(b,Cast::Bitcast,idx,s.t.i32);
        let n=s.m.i32(self.vertices);
        let zero=s.m.i32(0);
        let valid=s.m.cmp(b,pred::IULT,idx,n);
        let idx=s.m.select(b,valid,idx,zero);
        let stride=s.m.i32(self.vertex_stride);
        let v=s.m.bin(b,Bin::Mul,idx,stride);
        let v=s.m.bin(b,Bin::Add,group,v);
        for (i,(primitive,a)) in attrs.into_iter().enumerate() {
            let stride=if primitive { self.primitive_stride } else { self.vertex_stride };
            if a.offset % 4 != 0 || a.offset.checked_add(u32::from(a.components)*4).is_none_or(|end| end>stride)
                || (primitive && a.offset<12) {
                return Err(unsupported("mesh raster attribute outside its record"));
            }
            let (row,col)=if primitive {
                let row=primitive_row;primitive_row+=1;(row,0)
            } else {(a.register.unwrap(),a.column)};
            s.outputs.push(SigElement {name:a.name.clone(), index:a.semantic_index,
                kind:a.kind, comp:a.component_type, interp:if primitive {1} else {a.interpolation},
                row:Some(row), col, cols:a.components,
                usage:(1u8<<a.components)-1, half:false});
            for col in 0..a.components {
                let offset=s.m.i32(a.offset+u32::from(col)*4);
                let at=s.m.bin(b,Bin::Add,if primitive {p} else {v},offset);
                let x=load(&mut s,at);
                let (name,x)=if a.component_type==9 {("storeOutput.f32",x)}
                    else {("storeOutput.i32",s.m.cast(b,Cast::Bitcast,x,s.t.i32))};
                let args=[s.m.i32(i as u32),s.m.i32(0),s.m.i8(col),x];
                s.op(b,name,Attr::NoUnwind,s.t.void,5,&args);
            }
        }
        s.m.terminate(b,Term::Ret);
        Ok(HostShader {stage:crate::HwStage::Vs,dxil:s.finish(),user_data:vec![],
            samplers:vec![],static_samplers:vec![],root_cbvs:vec![],root_srvs:vec![MESH_RASTER_SRV],
            root_uavs:vec![],root_indexed_views:vec![]})
    }
}

#[cfg(any(test,feature="diagnostics"))]
use super::{NativeProgram, HwStage, Container, ir, structure, resource, io, emit};
#[cfg(any(test,feature="diagnostics"))]
use crate::native::StageIo;
#[cfg(any(test,feature="diagnostics"))]
use super::container;
#[cfg(any(test,feature="diagnostics"))]
pub(super) fn triangle_mesh_mode(prim: u32, reach: f32, expand: bool) -> Result<(HostShader, Option<super::MeshExpansionLayout>), ShaderError> {
    // (the second corner's y comes out as 2 x its lane bit: half of it)
    let [x, y] = [reach.to_bits(), (reach / 2.0).to_bits()];
    let words = [
        0xD765_0001u32, // v_mbcnt_lo_u32_b32 v1, -1, 0
        0x0001_00C1,
        0x3604_0281, // v_and_b32 v2, 1, v1
        0x3606_0282, // v_and_b32 v3, 2, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0x7E06_0D03, // v_cvt_f32_u32 v3, v3
        0x1008_04FF, // v_mul_f32 v4, reach, v2
        x,
        0x0608_08F3, // v_add_f32 v4, -1.0, v4
        0x100A_06FF, // v_mul_f32 v5, reach / 2, v3
        y,
        0x060A_0AF3, // v_add_f32 v5, -1.0, v5
        0x7E0C_02F0, // v_mov_b32 v6, 0.5
        0x7E0E_02F2, // v_mov_b32 v7, 1.0
        0x7E12_02FF, // v_mov_b32 v9, prim
        prim,
        0xF800_0941, // exp prim v9, off, off, off done
        0x0000_0009,
        0xF800_08CF, // exp pos0 v4, v5, v6, v7 done
        0x0706_0504,
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ms,
        wave64: false,
        vgprs: 10,
        layout: vec![],
        used: vec![],
        io: StageIo::Ms(crate::native::MeshIo {
            outputs: vec![],
            clip_cntl: 0,
            threads: 32,
            max_vertices: 32,
            max_primitives: 32,
            topology: 2,
            lds_bytes: 0,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let position = SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    };
    let osg1 = container::signature(&[position], false);
    let bytes = container::build(&[(b"OSG1", &osg1)]);
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    if expand {
        let (shader, _, layout) = super::emit_program_mode(&c, &native, &p, &st, &io, &res, true)?;
        Ok((shader, layout))
    } else { Ok((emit(&c, &native, &p, &st, &io, &res)?, None)) }
}
#[cfg(feature="diagnostics")]
pub fn mesh_expansion_fixture(culled:bool)->Result<MeshExpansion,ShaderError> {
 let prim=(1<<10)|(2<<20)|if culled{1<<31}else{0};
 let (compute,layout)=triangle_mesh_mode(prim,4.0,true)?;
 Ok(MeshExpansion{compute,layout:layout.expect("mesh fixture")})
}
