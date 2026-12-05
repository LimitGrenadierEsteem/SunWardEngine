//! Private transient resources for the single physical DIRECT queue.
//!
//! Every participating recording explicitly returns these buffers to
//! COMMON. D3D12 resource transitions serialize conflicting accesses on
//! that queue, including multiple lists in one ExecuteCommandLists.
//! The CPU never maps these buffers and no COPY/COMPUTE queue accesses them.
//! Recording order is irrelevant: each list initializes its own contents.
//! Retain the exact generation in each list even when the arena grows.
//! Never transfer a shared generation to the exclusive retired pool.
use super::*;

#[derive(Clone,Copy,Debug)]
#[repr(usize)]
pub(super) enum Class { Indirect, Geometry, Plan, Budget }
static SLOTS:Mutex<[Option<(ID3D12Resource,u64)>;4]>=Mutex::new([None,None,None,None]);
static CREATED:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);

pub(crate) fn enabled()->bool{
    crate::resource::pc_native_profile::enabled()
        && crate::host::pc_queue_order::selected().is_some()
        && !std::env::var_os("SCARLETT_DIRECT_SCRATCH").is_some_and(|v|v=="0")
}

pub(super) fn take(list:&HostList,class:Class,bytes:u64)->Option<(ID3D12Resource,u64)>{
    if !enabled() || unsafe{list.list.GetType()}!=D3D12_COMMAND_LIST_TYPE_DIRECT{return None;}
    let host=host()?;
    if unsafe{host.queue.GetDesc()}.Type!=D3D12_COMMAND_LIST_TYPE_DIRECT{return None;}
    let size=bytes.max(64<<10).checked_next_power_of_two()?;
    let mut slots=SLOTS.lock().unwrap_or_else(|e|e.into_inner());
    if let Some((resource,cap))=&slots[class as usize]
        && *cap>=size{
        return Some((resource.clone(),*cap));
    }
    let made=host.uav_buffer(size)?;
    name(&made,||format!("PC DIRECT scratch {class:?} {size:#x}"));
    let old=slots[class as usize].replace((made.clone(),size));
    let live_bytes=slots.iter().flatten().map(|(_,n)|*n).sum::<u64>();
    drop(slots);
    // Previous lists retain the old resource in their local state/kept set.
    drop(old);
    let created=CREATED.fetch_add(1,Ordering::Relaxed)+1;
    tracing::info!(?class,size,live_bytes,created,"PC DIRECT scratch arena generation");
    Some((made,size))
}

#[cfg(test)]
pub(super) fn stats()->(u64,u64){
    let slots=SLOTS.lock().unwrap_or_else(|e|e.into_inner());
    (CREATED.load(Ordering::Relaxed),slots.iter().flatten().map(|(_,n)|*n).sum())
}
