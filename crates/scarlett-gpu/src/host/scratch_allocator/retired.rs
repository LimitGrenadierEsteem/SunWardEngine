//! Exact-size, bounded idle cache for retired indirect UAV buffers.
//! An open or failed recording never returns resources to the cache.
use super::*;

const LIMIT: u64 = 16 << 20;
const MAX_ITEM: u64 = 8 << 20;
static SPARE: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());

pub(in crate::host) fn take(size: u64) -> Option<ID3D12Resource> {
    if !batch_pool() || size > MAX_ITEM || crate::residency::pressured() {
        return None;
    }
    SPARE.try_lock().ok()?.take(size)
}

/// Caller proved close/reset and completion of the old recording. Only
/// buffers already restored to COMMON by indirect_common are transferred.
pub(in crate::host) fn give(buffers: Vec<(ID3D12Resource, u64)>) {
    if buffers.is_empty() || !batch_pool() || crate::residency::pressured() {
        return;
    }
    let Ok(mut pool) = SPARE.try_lock() else {
        return;
    };
    let mut excess = Vec::new();
    for (resource, size) in buffers {
        if size > MAX_ITEM || size == 0 {
            excess.push(resource);
        } else if let Some(resource) = pool.give(resource, size, LIMIT) {
            excess.push(resource);
        }
    }
    drop(pool);
    drop(excess);
}

// Raster scratch is bounded even when the legacy indirect pool is off.
// It shares the same idle cache/pressure trim, not a second VRAM reserve.
pub(in crate::host) fn take_mesh(size:u64)->Option<ID3D12Resource> {
    if size>MAX_ITEM || crate::residency::pressured(){return None;}
    SPARE.try_lock().ok()?.take(size)
}
pub(in crate::host) fn give_mesh(buffers:Vec<(ID3D12Resource,u64)>) {
    if buffers.is_empty() || crate::residency::pressured(){return;}
    let Ok(mut pool)=SPARE.try_lock() else{return;};
    let mut excess=Vec::new();
    for (resource,size) in buffers {
        if size>MAX_ITEM || size==0 {excess.push(resource);}
        else if let Some(resource)=pool.give(resource,size,LIMIT){excess.push(resource);}
    }
    drop(pool);drop(excess);
}

pub(in crate::host) fn trim() -> u64 {
    let freed = match SPARE.try_lock() {
        Ok(mut pool) => pool.drain(),
        Err(_) => return 0,
    };
    let bytes = freed.iter().map(|(_, size)| *size).sum();
    drop(freed);
    bytes
}

#[cfg(all(test, feature = "diagnostics"))]
pub(super) fn cached(size: u64) -> usize {
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).count(size)
}
