//! Native compute/raster alternate mesh path. The native mesh path is
//! untouched; this backend is selected by shader model and mesh tier.
//! Arguments, expansion and vertex pulling stay on the GPU.
use super::*;
use crate::host::transition;
use crate::pipeline::host::MeshRasterPipeline;
use std::sync::OnceLock;

// A single recording needs only one geometry buffer, reused serially.
// Bigger dispatches are tiled, preserving the original logical group ID.
const GROUP_LIMIT:u32=65535;
const PLAN_STRIDE:u64=32;
const MAX_PLAN_PAIRS:u64=4096;
const DEFAULT_BYTES:u64=8<<20;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Tiling { groups:u32, tiles:u32, bytes:u64 }
fn tiling(group_bytes:u32, groups:u32, budget:u64)->Option<Tiling> {
    if group_bytes==0 || groups==0 || groups>GROUP_LIMIT {return None;}
    let cap=u32::try_from((budget/u64::from(group_bytes)).min(u64::from(groups))).ok()?;
    if cap==0 {return None;}
    Some(Tiling {groups:cap,tiles:groups.div_ceil(cap),bytes:u64::from(cap)*u64::from(group_bytes)})
}
fn queue_geometry_bytes(local_budget:u64,shared:bool)->u64{
    if !shared{return DEFAULT_BYTES;}
    // A single queue-owned resource, not 32 MiB for every pending list.
    // Larger tiles avoid recording hundreds of empty indirect draws.
    match local_budget {
        b if b>=6<<30=>32<<20,
        b if b>=3<<30=>16<<20,
        _=>DEFAULT_BYTES,
    }
}
fn budget()->u64 {
    static B:OnceLock<u64>=OnceLock::new();
    *B.get_or_init(||std::env::var("SCARLETT_MESH_RASTER_SCRATCH_MIB").ok()
        .and_then(|v|v.parse::<u64>().ok()).filter(|&v|(1..=64).contains(&v))
        .map_or_else(||queue_geometry_bytes(
            crate::host::host().and_then(|h|h.local_video_memory()).map_or(0,|m|m[0]),
            crate::host::direct_scratch_enabled()),|n|n<<20))
}

// The previous native clamp applies the title count and the list's work
// budget. Its inactive tail is not initialized. Check the original count
// before reading it, and produce both commands for every bounded tile.
// Source and count offsets use the exact buffer's full GPU VA + dword offset.
const PLAN_SOURCE:&str=r#"
#define RS "RootConstants(num32BitConstants=7,b0),SRV(t0),SRV(t1),UAV(u0)"
cbuffer C:register(b0) { uint stride; uint records; uint tiles; uint cap; uint prims; uint has_count; uint count_at; };
ByteAddressBuffer args:register(t0);
ByteAddressBuffer countbuf:register(t1);
RWByteAddressBuffer plan:register(u0);
[RootSignature(RS)]
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint i=id.x;
    if(i>=records*tiles)return;
    uint record=i/tiles;
    uint tile=i%tiles;
    uint n=0;
    uint active=records;
    if(has_count!=0)active=min(active,countbuf.Load(count_at));
    if(record<active) {
        uint3 g=args.Load3(record*stride);
        uint start=tile*cap;
        if(g.x<=65535 && g.y==1 && g.z==1 && g.x>start)n=min(cap,g.x-start);
    }
    uint at=i*32;
    plan.Store4(at,uint4(n,1,1,n!=0?1:0));
    plan.Store4(at+16,uint4(n*prims*3,1,0,0));
}
"#;
static PLANNER:OnceLock<Option<crate::indirect::Clamp>>=OnceLock::new();
fn planner()->Option<&'static crate::indirect::Clamp> {
    PLANNER.get_or_init(||{
        let result=crate::indirect::make_from(&crate::host::host()?.device,PLAN_SOURCE);
        match result { Ok(p)=>Some(p),Err(e)=>{tracing::warn!(error=%e,"PC mesh raster indirect plan PSO refused");None} }
    }).as_ref()
}

// Root arguments for graphics and compute occupy separate namespaces.
// Reuse only within one original command, never across title commands.
// Guest writes and address-directory work require full preparation.
fn reuse_allowed(p:&HostPipeline,m:&MeshRasterPipeline,title:usize)->bool{
    use scarlett_shader::emit::{MESH_EXPANSION_UAV,SLOT_MEMORY};
    if !crate::resource::pc_native_profile::enabled() || !write_skip()
        || crate::pipeline::is_builder(title as This)
        || std::env::var_os("SCARLETT_MESH_REUSE_BINDINGS").is_some_and(|v|v=="0")
    {return false;}
    [(&m.expansion,true),(p,false)].into_iter().all(|(pipeline,expansion)|{
        !pipeline.stages.is_empty() && pipeline.stages.iter().all(|s|{
            let t=s.translated();
            !t.stores && !t.stores_by_address && s.shader.ambient.is_none()
                && s.root_uavs.iter().all(|&(slot,_)|expansion && slot==MESH_EXPANSION_UAV)
                && s.root_srvs.iter().all(|&(slot,_)|slot!=SLOT_MEMORY)
                && !t.used.iter().any(|u|u.kind==ResourceType::Uav)
                && !t.tables.groups.iter().any(|g|g.has_uav)
        })
    })
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct BindStamp{
    work:[u64;12],roots:[usize;2],heaps:[usize;2],dynamic:usize,tables:usize,
    root_srvs:usize,root_uavs:usize,
}
impl BindStamp{
    fn capture(state:&State,list:&HostList)->Self{
        Self{work:list.mesh_preparation_stamp(),roots:state.host_roots,
            heaps:state.host_heap_objs,dynamic:state.dynamic.len(),
            tables:state.fresh_tables.len(),root_srvs:state.root_srv_slots.len(),
            root_uavs:state.root_uav_slots.len()}
    }
}
struct TileBindings{eligible:bool,proven:bool,full:u32,reused:u32}
impl TileBindings{
    fn new(eligible:bool)->Self{Self{eligible,proven:false,full:0,reused:0}}
    fn observed(&mut self,stable:bool){
        self.full+=1;
        if self.full>=2{
            self.proven=self.eligible && stable;
            if !stable{self.eligible=false;}
        }
    }
}
static REUSED_TILES:AtomicU64=AtomicU64::new(0);

impl State{
    #[cfg(test)]
    pub(crate) fn mesh_reused_tiles()->u64{REUSED_TILES.load(Ordering::Relaxed)}

    fn mesh_compute_bind(&mut self,list:&HostList,p:&MeshRasterPipeline)->bool {
        // Graphics and compute root state are distinct in D3D12. Reuse
        // the title's GRAPHICS roots for the translated compute program,
        // never the title's unrelated last compute dispatch.
        std::mem::swap(&mut self.graphics,&mut self.compute);
        let ok=self.bind(list,&p.expansion,true);
        std::mem::swap(&mut self.graphics,&mut self.compute);
        ok
    }

    fn mesh_tile(&mut self,list:&HostList,p:&HostPipeline,m:&MeshRasterPipeline,
        geometry:&ID3D12Resource,base:u32,bindings:&mut TileBindings,
        dispatch:impl FnOnce(&ID3D12GraphicsCommandList),
        draw:impl FnOnce(&ID3D12GraphicsCommandList))->bool {
        let reuse=bindings.proven;
        let before=(!reuse && bindings.eligible && bindings.full>0)
            .then(||BindStamp::capture(self,list));
        let l=&list.list;
        if reuse{
            unsafe{l.SetPipelineState(&m.expansion.pso);}
            self.host_pipeline=m.expansion.pso.as_raw() as usize;
            crate::gpuprof::draw(l,&m.expansion.pso,||crate::gpuprof::name(&m.expansion));
        }else if !self.mesh_compute_bind(list,m){
            once!("PC mesh expansion binding rejected");return false;
        }
        // Scratch has one owner (this list) and starts/ends COMMON even on
        // a raster binding failure. A reused range is fully initialized by
        // its owning mesh lanes; no CPU Map or geometry copy.
        let gpu=unsafe{geometry.GetGPUVirtualAddress()};
        unsafe {
            l.ResourceBarrier(&[transition(geometry,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.SetComputeRootUnorderedAccessView(m.uav_param,gpu);
            if let Some((param,word))=m.group_word {l.SetComputeRoot32BitConstant(param,base,word);}
            dispatch(l);
            l.ResourceBarrier(&[transition(geometry,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        }
        let bound=if reuse{
            unsafe{l.SetPipelineState(&p.pso);}
            self.host_pipeline=p.pso.as_raw() as usize;
            crate::gpuprof::draw(l,&p.pso,||crate::gpuprof::name(p));
            true
        }else{self.prepare_resolved(list,false,true,p)};
        if !bound { once!("PC mesh raster binding rejected"); }
        if bound {
            self.mesh_scissor(list,true);
            unsafe {
                l.SetGraphicsRootShaderResourceView(m.srv_param,gpu);
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
                draw(l);
            }
            self.mesh_scissor(list,false);
            if self.topology_set {self.set_topology(list,self.topology);}
        }
        unsafe{l.ResourceBarrier(&[transition(geometry,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,D3D12_RESOURCE_STATE_COMMON)])};
        self.buffers_written(list,&m.expansion);
        self.drew(Some(p));
        if bound{
            if reuse{
                bindings.reused+=1;
                REUSED_TILES.fetch_add(1,Ordering::Relaxed);
            }else{
                let stable=before.is_some_and(|before|before==BindStamp::capture(self,list))
                    && self.host_heaps_set
                    && self.host_roots==[p.root.signature.as_raw() as usize,m.expansion.root.signature.as_raw() as usize];
                bindings.observed(stable);
            }
        }
        bound
    }

    pub(crate) fn mesh_raster_direct(&mut self,list:&HostList,p:&HostPipeline,x:u32)->bool {
        let Some(m)=p.mesh_raster.as_deref() else{return false;};
        if x==0{return true;}
        let Some(t)=tiling(m.layout.group_bytes,x.min(GROUP_LIMIT),budget()) else{return false;};
        let Some(geometry)=list.mesh_scratch_buffer(false,t.bytes) else{once!(bytes=t.bytes,"PC mesh geometry allocation rejected");return false;};
        let began=std::time::Instant::now();
        let mut bindings=TileBindings::new(reuse_allowed(p,m,self.pipeline));
        for i in 0..t.tiles {
            let base=i*t.groups;
            let n=(x.min(GROUP_LIMIT)-base).min(t.groups);
            let Some(vertices)=m.layout.draw_vertices([n,1,1]) else{return false;};
            if !self.mesh_tile(list,p,m,&geometry,base,&mut bindings,
                |l|unsafe{l.Dispatch(n,1,1)},|l|unsafe{l.DrawInstanced(vertices,1,0,0)}) {return false;}
        }
        note(false,t.tiles,&bindings,began,p);
        true
    }

    pub(crate) fn mesh_raster_indirect(&mut self,list:&HostList,p:&HostPipeline,
        bounded:&ID3D12Resource,count:Option<(&ID3D12Resource,u64)>,stride:u32,max:u32)->bool {
        let Some(m)=p.mesh_raster.as_deref() else{return false;};
        let Some(t)=tiling(m.layout.group_bytes,GROUP_LIMIT,budget()) else{return false;};
        let pairs=u64::from(max)*u64::from(t.tiles);
        if pairs==0{return true;}
        if pairs>MAX_PLAN_PAIRS {
            once!(max,tiles=t.tiles,"PC mesh indirect plan exceeds recording budget");
            return false;
        }
        let Some(c)=planner() else{return false;};
        let Some(compute_signature)=host_signature(2,12) else{return false;};
        let Some(draw_signature)=host_signature(0,16) else{return false;};
        let Some(geometry)=list.mesh_scratch_buffer(false,t.bytes) else{once!(bytes=t.bytes,"PC mesh geometry allocation rejected");return false;};
        let Some(plan)=list.mesh_scratch_buffer(true,pairs*PLAN_STRIDE) else{return false;};
        let l=&list.list;
        let (src,dst)=unsafe{(bounded.GetGPUVirtualAddress(),plan.GetGPUVirtualAddress())};
        let (count_gpu,count_at,has_count)=match count {
            Some((b,at)) => {
                if !crate::indirect::buffer_span_fits(b,at,4){return false;}
                let Ok(off)=u32::try_from(at) else{return false;};
                (unsafe{b.GetGPUVirtualAddress()},off,1)
            },
            None=>(src,0,0)
        };
        let constants=[stride,max,t.tiles,t.groups,m.layout.primitives,has_count,count_at];
        list.keep(&c.root);list.keep(&c.pso);
        list.keep(&compute_signature);list.keep(&draw_signature);
        unsafe {
            l.ResourceBarrier(&[
                transition(bounded,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(&plan,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRoot32BitConstants(0,constants.len() as u32,constants.as_ptr().cast(),0);
            l.SetComputeRootShaderResourceView(1,src);
            l.SetComputeRootShaderResourceView(2,count_gpu);
            l.SetComputeRootUnorderedAccessView(3,dst);
            l.Dispatch((pairs as u32).div_ceil(64),1,1);
            l.ResourceBarrier(&[
                transition(bounded,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
                transition(&plan,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
        }
        self.host_pipeline=0; self.host_roots[1]=0;
        let began=std::time::Instant::now();
        let mut bindings=TileBindings::new(reuse_allowed(p,m,self.pipeline));
        let mut ok=true;
        for i in 0..pairs {
            let base=(i as u32%t.tiles)*t.groups;
            let at=i*PLAN_STRIDE;
            if !self.mesh_tile(list,p,m,&geometry,base,&mut bindings,
                |l|unsafe{l.ExecuteIndirect(&compute_signature,1,&plan,at,Some(&plan),at+12)},
                |l|unsafe{l.ExecuteIndirect(&draw_signature,1,&plan,at+16,Some(&plan),at+12)}) {
                ok=false;break;
            }
        }
        unsafe{l.ResourceBarrier(&[transition(&plan,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,D3D12_RESOURCE_STATE_COMMON)])};
        if ok{note(true,pairs as u32,&bindings,began,p);}
        ok
    }
}
fn note(indirect:bool,tiles:u32,bindings:&TileBindings,began:std::time::Instant,p:&HostPipeline) {
    static DIRECT:AtomicU64=AtomicU64::new(0);
    static INDIRECT:AtomicU64=AtomicU64::new(0);
    let n=if indirect{&INDIRECT}else{&DIRECT}.fetch_add(1,Ordering::Relaxed)+1;
    let elapsed_ms=began.elapsed().as_millis() as u64;
    if n.is_power_of_two() || elapsed_ms>=100{
        tracing::info!(indirect,commands=n,tiles,full_bindings=bindings.full,
            reused_bindings=bindings.reused,elapsed_ms,frame=crate::frame::current(),
            pipeline=%p.name,"PC mesh raster recorded");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn tile_bindings_require_a_stable_second_preparation(){
        let mut a=TileBindings::new(true);
        assert!(!a.proven);
        a.observed(false);assert!(!a.proven);
        a.observed(true);assert!(a.proven);
        let mut b=TileBindings::new(true);
        b.observed(false);b.observed(false);b.observed(true);
        assert!(!b.proven && !b.eligible);
        let mut c=TileBindings::new(false);
        c.observed(true);c.observed(true);assert!(!c.proven);
    }
    #[test] fn native_queue_geometry_capacity_reduces_recorded_tiles() {
        let local=10840178688;
        let old=tiling(16000,GROUP_LIMIT,queue_geometry_bytes(local,false)).unwrap();
        let new=tiling(16000,GROUP_LIMIT,queue_geometry_bytes(local,true)).unwrap();
        assert_eq!(queue_geometry_bytes(local,true),32<<20);
        assert!(new.tiles<=old.tiles.div_ceil(3));
        assert_eq!((0..new.tiles).map(|i|(GROUP_LIMIT-i*new.groups).min(new.groups)).sum::<u32>(),GROUP_LIMIT);
        assert_eq!(queue_geometry_bytes(2<<30,true),8<<20);
        assert_eq!(queue_geometry_bytes(4<<30,true),16<<20);
    }
    #[test] fn tiles_keep_every_group_without_overflow() {
        for bytes in [28,896,8192,32768,262144] {
            for n in [1,17,1024,65535] {
                let t=tiling(bytes,n,DEFAULT_BYTES).unwrap();
                assert!(t.bytes<=DEFAULT_BYTES);
                assert!(t.groups*t.tiles>=n);
                assert!(t.groups*(t.tiles-1)<n);
                assert_eq!((0..t.tiles).map(|i|(n-i*t.groups).min(t.groups)).sum::<u32>(),n);
            }
        }
        assert!(tiling(0,1,DEFAULT_BYTES).is_none());
        assert!(tiling(1,65536,DEFAULT_BYTES).is_none());
        assert!(tiling(9<<20,1,DEFAULT_BYTES).is_none());
    }
}
