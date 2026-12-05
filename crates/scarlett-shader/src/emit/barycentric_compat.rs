//! Triangle-only compatibility for adapters without D3D12 barycentrics.
use super::{container::SigElement,shader::{Geometry,Shader},bitcode::{Attr,Term}};
use crate::ShaderError;
use crate::dxbc::{Container,FourCC};
use std::sync::atomic::{AtomicBool,Ordering};

static NATIVE:AtomicBool=AtomicBool::new(true);
pub fn set_host_barycentrics(on:bool){NATIVE.store(on,Ordering::Relaxed);}
#[cfg(test)]
thread_local!{pub(super) static TEST_NATIVE:std::cell::Cell<Option<bool>>=const{std::cell::Cell::new(None)};}
pub fn host_barycentrics()->bool{
    #[cfg(test)]
    if let Some(on)=TEST_NATIVE.get(){return on;}
    NATIVE.load(Ordering::Relaxed)
}
pub(super) const BASIS:&str="SCARLETT_BARY";
pub(super) const V1:&str="SCARLETT_V1_";
pub(super) const V2:&str="SCARLETT_V2_";
pub(super) fn private(name:&str)->bool{
    let n=name.to_ascii_uppercase();n==BASIS||n.starts_with(V1)||n.starts_with(V2)
}
pub(super) fn next_row(inputs:&[SigElement])->u32{
    inputs.iter().filter_map(|e|e.row).max().map_or(0,|r|r+1)
}
/// Pack only after all loadInput instructions have their stable element
/// IDs and relative channel operands. The GS consumes exactly this packed
/// PS interface, so no unrelated VS/PS linkage is altered.
pub(super) fn compact_pixel_inputs(inputs:&mut [SigElement])->bool{
    if next_row(inputs)<=32{return true;}
    let mut rows=[None::<(u8,u8,u8)>;32]; // mode, component type, occupied columns
    for e in inputs.iter().filter(|e|e.kind!=0){
        if let Some(row)=e.row{
            let Some(slot)=rows.get_mut(row as usize) else{return false;};
            *slot=Some((255,255,4)); // preserve system-value locations
        }
    }
    // All relative loadInput channels have already been emitted. The
    // declaration needs only the prefix through its last read channel;
    // a never-read semantic still keeps its ID and one legal component.
    // Keep system values (position, clipping, front face) unchanged.
    for e in inputs.iter_mut().filter(|e|e.kind==0&&e.row.is_some()){
        let last=8-e.usage.leading_zeros() as u8;
        e.cols=e.cols.min(last.max(1));
    }
    let mut order:Vec<_>=inputs.iter().enumerate()
        .filter(|(_,e)|e.kind==0&&e.row.is_some()).map(|(i,_)|i).collect();
    order.sort_by_key(|&i|(inputs[i].interp,inputs[i].comp,std::cmp::Reverse(inputs[i].cols),i));
    for i in order{
        let e=&mut inputs[i];
        if !(1..=4).contains(&e.cols){return false;}
        let place=rows.iter().position(|r|matches!(r,Some((mode,comp,used))
            if *mode==e.interp && *comp==e.comp && *used+e.cols<=4))
            .or_else(||rows.iter().position(Option::is_none));
        let Some(row)=place else{return false;};
        let col=rows[row].map_or(0,|(_,_,used)|used);
        e.row=Some(row as u32);e.col=col;
        rows[row]=Some((e.interp,e.comp,col+e.cols));
    }
    true
}
#[cfg(test)]
#[test]
fn compact_private_material_channels_keep_ids_and_masks(){
    let mut e:Vec<_>=(0..60).map(|i|SigElement{name:format!("ATTR{i}"),index:i,
        kind:0,comp:9,interp:1,row:Some(i),col:0,cols:1,usage:1,half:false}).collect();
    let before=e.clone();
    assert!(compact_pixel_inputs(&mut e));
    assert_eq!(next_row(&e),15);
    for (a,b) in e.iter().zip(before.iter()){assert_eq!((&a.name,a.index,a.usage,a.cols),(&b.name,b.index,b.usage,b.cols));}
    let mut rows=[0u8;32];
    for a in &e {let mask=((1<<a.cols)-1)<<a.col;assert_eq!(rows[a.row.unwrap() as usize]&mask,0);rows[a.row.unwrap() as usize]|=mask;}
    let mut full:Vec<_>=(0..33).map(|i|SigElement{name:format!("FULL{i}"),index:i,
        kind:0,comp:9,interp:1,row:Some(i),col:0,cols:4,usage:15,half:false}).collect();
    assert!(!compact_pixel_inputs(&mut full));
}
fn unsupported(what:&'static str)->ShaderError{ShaderError::Unsupported{offset:0,what}}
fn sig(c:&Container,part:FourCC)->Result<Vec<SigElement>,ShaderError>{
    match c.part(part){Some(p)=>super::signature(p.data),None=>Ok(Vec::new())}
}
fn same(a:&SigElement,b:&SigElement)->bool {
    a.name.eq_ignore_ascii_case(&b.name)&&a.index==b.index&&a.kind==b.kind&&a.comp==b.comp&&a.cols>=b.cols
}

/// Connect the original VS to the compatibility PS with a resource-free
/// GS. Preserve original position, clipping, winding and per-corner values.
pub fn barycentric_bridge(vs:&[u8],ps:&[u8])->Result<Option<Vec<u8>>,ShaderError>{
    let pc=Container::parse(ps)?;
    let Some(part)=pc.part(FourCC::ISG1) else{return Ok(None);};
    if ![BASIS,V1,V2].iter().any(|name|part.data.windows(name.len()).any(|b|b==name.as_bytes())){return Ok(None);}
    let mut wanted=sig(&pc,FourCC::ISG1)?;
    if !wanted.iter().any(|e|private(&e.name)){return Ok(None);}
    if let Some(p)=pc.part(FourCC::PSV0){super::signature_interpolation(p.data,&mut wanted,0,false)?;}
    let vc=Container::parse(vs)?;
    let mut input=sig(&vc,FourCC::OSG1)?;
    if let Some(p)=vc.part(FourCC::PSV0){super::signature_interpolation(p.data,&mut input,1,true)?;}
    if input.iter().any(|e|e.row.is_none()||private(&e.name))
       || !input.iter().any(|e|e.kind==3&&e.comp==9&&e.cols==4){
        return Err(unsupported("invalid triangle barycentric bridge source signature"));
    }
    for e in &mut input{e.usage=(1<<e.cols)-1;}
    // Rasterizer-generated values (front face, sample index, coverage)
    // are not geometry outputs. Retain the actual pixel-input packing.
    let mut output:Vec<_>=wanted.into_iter().filter(|e|matches!(e.kind,0|3|4|5|6|7|10)).collect();
    for e in input.iter().filter(|e|matches!(e.kind,3|4|5|6|7)){
        if !output.iter().any(|o|same(e,o)){
            let mut add=e.clone();add.row=Some(next_row(&output));add.col=0;output.push(add);
        }
    }
    if output.iter().any(|e|e.row.is_none()||e.row.is_some_and(|r|r>=32)){
        return Err(unsupported("triangle barycentric bridge exceeds signature registers"));
    }
    if output.iter().map(|e|u32::from(e.cols)).sum::<u32>()*3>1024{
        return Err(unsupported("triangle barycentric bridge exceeds geometry output budget"));
    }
    #[derive(Clone,Copy)]
    enum Source{Basis,Vertex(usize,Option<u32>,u8),Primitive}
    let mut sources=Vec::new();
    for e in &mut output{
        e.usage=(1<<e.cols)-1;
        if e.name==BASIS {
            if e.comp!=9||e.cols!=3||!(2..=7).contains(&e.index){
                return Err(unsupported("invalid private barycentric interpolant"));
            }
            e.interp=e.index as u8;sources.push(Source::Basis);continue;
        }
        let fixed=e.name.strip_prefix(V1).map(|name|(name,1)).or_else(||e.name.strip_prefix(V2).map(|name|(name,2)));
        if let Some((name,vertex))=fixed{
            let (col,name)=name.split_once('_')
                .and_then(|(c,n)|c.parse::<u8>().ok().filter(|&v|v<4).map(|v|(v,n)))
                .unwrap_or((0,name));
            let at=input.iter().position(|o|o.name.eq_ignore_ascii_case(name)&&o.index==e.index&&o.comp==e.comp&&o.cols>=col.saturating_add(e.cols))
                .ok_or_else(||unsupported("missing original vertex attribute for barycentric bridge"))?;
            e.interp=1;sources.push(Source::Vertex(at,Some(vertex),col));continue;
        }
        if let Some(at)=input.iter().position(|o|same(o,e)){
            sources.push(Source::Vertex(at,None,0));
        }else if e.kind==10&&e.comp==5&&e.cols==1{
            e.interp=1;sources.push(Source::Primitive);
        }else{
            return Err(unsupported("pixel input not supplied by original triangle"));
        }
    }
    let mut s=Shader::new(false);
    s.geometry=Some(Geometry{max_vertices:3});s.inputs=input;s.outputs=output;
    let b=s.entry;let stream=s.m.i8(0);
    for corner in 0..3u32{
        for (id,source) in sources.iter().copied().enumerate(){
            let float=s.outputs[id].comp==9;
            let (load,store,ty)=if float{("loadInput.f32","storeOutput.f32",s.t.f32)}
                else{("loadInput.i32","storeOutput.i32",s.t.i32)};
            for col in 0..s.outputs[id].cols{
                let value=match source{
                    Source::Basis=>s.m.f32(if u32::from(col)==corner{1.0f32.to_bits()}else{0}),
                    Source::Vertex(at,fixed,start)=>{
                        let args=[s.m.i32(at as u32),s.m.i32(0),s.m.i8(start+col),s.m.i32(fixed.unwrap_or(corner))];
                        s.op(b,load,Attr::ReadNone,ty,4,&args)
                    },
                    Source::Primitive=>s.op(b,"primitiveID.i32",Attr::ReadNone,s.t.i32,108,&[]),
                };
                let args=[s.m.i32(id as u32),s.m.i32(0),s.m.i8(col),value];
                s.op(b,store,Attr::NoUnwind,s.t.void,5,&args);
            }
        }
        s.op(b,"emitStream",Attr::NoUnwind,s.t.void,97,&[stream]);
    }
    s.m.terminate(b,Term::Ret);
    Ok(Some(s.finish()))
}
