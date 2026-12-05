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
fn budget()->u64 {
    static B:OnceLock<u64>=OnceLock::new();
    *B.get_or_init(||std::env::var("SCARLETT_MESH_RASTER_SCRATCH_MIB").ok()
        .and_then(|v|v.parse::<u64>().ok()).filter(|&v|(1..=64).contains(&v))
        .map_or(DEFAULT_BYTES,|n|n<<20))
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

impl State {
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
        geometry:&ID3D12Resource,base:u32,
        dispatch:impl FnOnce(&ID3D12GraphicsCommandList),
        draw:impl FnOnce(&ID3D12GraphicsCommandList))->bool {
        if !self.mesh_compute_bind(list,m){once!("PC mesh expansion binding rejected");return false;}
        let l=&list.list;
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
        let bound=self.prepare_resolved(list,false,true,p);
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
        bound
    }

    pub(crate) fn mesh_raster_direct(&mut self,list:&HostList,p:&HostPipeline,x:u32)->bool {
        let Some(m)=p.mesh_raster.as_deref() else{return false;};
        if x==0{return true;}
        let Some(t)=tiling(m.layout.group_bytes,x.min(GROUP_LIMIT),budget()) else{return false;};
        let Some(geometry)=list.mesh_scratch_buffer(false,t.bytes) else{once!(bytes=t.bytes,"PC mesh geometry allocation rejected");return false;};
        for i in 0..t.tiles {
            let base=i*t.groups;
            let n=(x.min(GROUP_LIMIT)-base).min(t.groups);
            let Some(vertices)=m.layout.draw_vertices([n,1,1]) else{return false;};
            if !self.mesh_tile(list,p,m,&geometry,base,
                |l|unsafe{l.Dispatch(n,1,1)},|l|unsafe{l.DrawInstanced(vertices,1,0,0)}) {return false;}
        }
        note(false,t.tiles);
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
        let mut ok=true;
        for i in 0..pairs {
            let base=(i as u32%t.tiles)*t.groups;
            let at=i*PLAN_STRIDE;
            if !self.mesh_tile(list,p,m,&geometry,base,
                |l|unsafe{l.ExecuteIndirect(&compute_signature,1,&plan,at,Some(&plan),at+12)},
                |l|unsafe{l.ExecuteIndirect(&draw_signature,1,&plan,at+16,Some(&plan),at+12)}) {
                ok=false;break;
            }
        }
        unsafe{l.ResourceBarrier(&[transition(&plan,D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,D3D12_RESOURCE_STATE_COMMON)])};
        if ok{note(true,pairs as u32);}
        ok
    }
}
fn note(indirect:bool,tiles:u32) {
    static DIRECT:AtomicU64=AtomicU64::new(0);
    static INDIRECT:AtomicU64=AtomicU64::new(0);
    let n=if indirect{&INDIRECT}else{&DIRECT}.fetch_add(1,Ordering::Relaxed)+1;
    if n.is_power_of_two(){tracing::info!(indirect,commands=n,tiles,"PC mesh raster recorded");}
}

#[cfg(test)]
mod tests {
    use super::*;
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
