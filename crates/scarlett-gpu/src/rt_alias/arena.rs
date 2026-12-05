//! Private immutable descriptor suballocation. A slot is returned only
//! when the last publication/recording/flight owner releases it.
#![allow(dead_code)]
use super::{allocator::Error, registry::Error as RegistryError};
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};
type Result<T> = std::result::Result<T, Error>;
pub(super) const CAPACITY: u32 = 256;
static ARENAS: AtomicU64 = AtomicU64::new(0);
static NEXT_PAGE: AtomicU64 = AtomicU64::new(1);
static RETIRED_PAGES: AtomicU64 = AtomicU64::new(0);
const MAX_PAGES: usize = 4;
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
struct State {
    free: Vec<u32>,
    generations: Vec<u64>,
}
pub(super) struct Arena {
    id: u64,
    device: ID3D12Device,
    pub visible: ID3D12DescriptorHeap,
    cpu: ID3D12DescriptorHeap,
    step: usize,
    state: Mutex<State>,
}
impl Arena {
    pub fn new(device: &ID3D12Device, capacity: u32) -> Result<Arc<Self>> {
        if capacity == 0 || capacity > CAPACITY {
            return Err(RegistryError::Invalid.into());
        }
        let create = |flags| unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: capacity,
                Flags: flags,
                ..Default::default()
            })
        };
        let visible = create(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?;
        let cpu = create(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?;
        let step = unsafe {
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;
        if step == 0 {
            return Err(RegistryError::Invalid.into());
        }
        let id = NEXT_PAGE
            .fetch_update(Relaxed, Relaxed, |v| v.checked_add(1))
            .map_err(|_| RegistryError::Overflow)?;
        // Initialize unused entries to valid null Texture2D SRVs so a
        // private full-page descriptor table is legal even on lower tiers.
        let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        unsafe {
            let start = cpu.GetCPUDescriptorHandleForHeapStart();
            for i in 0..capacity {
                device.CreateShaderResourceView(
                    None,
                    Some(&null),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: start.ptr + i as usize * step,
                    },
                );
            }
            device.CopyDescriptorsSimple(
                capacity,
                visible.GetCPUDescriptorHandleForHeapStart(),
                start,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
            device.GetDeviceRemovedReason()?;
        }
        ARENAS.fetch_add(1, Relaxed);
        Ok(Arc::new(Self {
            id,
            device: device.clone(),
            visible,
            cpu,
            step,
            state: Mutex::new(State {
                free: (0..capacity).rev().collect(),
                generations: vec![0; capacity as usize],
            }),
        }))
    }
    pub fn free_slots(&self) -> usize {
        self.state.lock().map(|s| s.free.len()).unwrap_or(0)
    }
    pub fn matches(&self, device: &ID3D12Device) -> bool {
        self.device.as_raw() == device.as_raw()
    }
    pub fn allocate(self: &Arc<Self>) -> Result<Slot> {
        let mut state = self.state.lock().map_err(|_| RegistryError::Poisoned)?;
        let Some(index) = state.free.pop() else {
            EXHAUSTED.fetch_add(1, Relaxed);
            return Err(RegistryError::Busy.into());
        };
        let previous = state.generations[index as usize];
        // Exhausted generation is permanently quarantined, never wrapped.
        let generation = previous.checked_add(1).ok_or(RegistryError::Overflow)?;
        state.generations[index as usize] = generation;
        if previous != 0 {
            REUSED.fetch_add(1, Relaxed);
        }
        let live = LIVE.fetch_add(1, Relaxed) + 1;
        PEAK.fetch_max(live, Relaxed);
        Ok(Slot {
            arena: self.clone(),
            index,
            generation,
        })
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        RETIRED_PAGES.fetch_add(1, Relaxed);
    }
}
pub(super) struct Slot {
    arena: Arc<Arena>,
    pub index: u32,
    pub generation: u64,
}
impl Slot {
    pub fn page_id(&self) -> u64 {
        self.arena.id
    }
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }
    pub fn init_null_texture(&self) {
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        unsafe {
            self.arena
                .device
                .CreateShaderResourceView(None, Some(&desc), self.cpu());
        }
        self.publish();
    }
    pub fn heap(&self) -> &ID3D12DescriptorHeap {
        &self.arena.visible
    }
    pub fn cpu(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let mut h = unsafe { self.arena.cpu.GetCPUDescriptorHandleForHeapStart() };
        h.ptr += self.index as usize * self.arena.step;
        h
    }
    fn visible_cpu(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let mut h = unsafe { self.arena.visible.GetCPUDescriptorHandleForHeapStart() };
        h.ptr += self.index as usize * self.arena.step;
        h
    }
    pub fn gpu(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let mut h = unsafe { self.arena.visible.GetGPUDescriptorHandleForHeapStart() };
        h.ptr += self.index as u64 * self.arena.step as u64;
        h
    }
    pub fn publish(&self) {
        unsafe {
            self.arena.device.CopyDescriptorsSimple(
                1,
                self.visible_cpu(),
                self.cpu(),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        if let Ok(mut state) = self.arena.state.lock() {
            if state.generations[self.index as usize] == self.generation {
                state.free.push(self.index);
                LIVE.fetch_sub(1, Relaxed);
            }
        }
    }
}
static SHARED: Mutex<Option<Arc<Arena>>> = Mutex::new(None);
pub(super) fn shared(device: &ID3D12Device) -> Result<Arc<Arena>> {
    let mut slot = SHARED.lock().map_err(|_| RegistryError::Poisoned)?;
    if slot.is_none() {
        *slot = Some(Arena::new(device, CAPACITY)?);
    }
    let arena = slot.as_ref().unwrap();
    if !arena.matches(device) {
        return Err(RegistryError::Invalid.into());
    }
    Ok(arena.clone())
}
static EXTRA: Mutex<Vec<Weak<Arena>>> = Mutex::new(Vec::new());
/// Explicit page selection for a new independent mapping. Existing mappings
/// never silently migrate across shader-visible heaps. This is advisory;
/// concurrent allocation can still return Busy.
pub(super) fn page(device: &ID3D12Device, min_free: usize) -> Result<Arc<Arena>> {
    if min_free == 0 || min_free > CAPACITY as usize {
        return Err(RegistryError::Invalid.into());
    }
    let base = shared(device)?;
    if base.free_slots() >= min_free {
        return Ok(base);
    }
    let mut pages = EXTRA.lock().map_err(|_| RegistryError::Poisoned)?;
    pages.retain(|p| p.strong_count() != 0);
    for p in pages.iter().filter_map(Weak::upgrade) {
        if p.free_slots() >= min_free {
            return Ok(p);
        }
    }
    if pages.len() >= MAX_PAGES - 1 {
        return Err(RegistryError::Busy.into());
    }
    let p = Arena::new(device, CAPACITY)?;
    pages.push(Arc::downgrade(&p));
    Ok(p)
}
#[cfg(feature = "diagnostics")]
pub(super) fn report() {
    tracing::info!(
        arenas_created = ARENAS.load(Relaxed),
        live_slots = LIVE.load(Relaxed),
        peak_slots = PEAK.load(Relaxed),
        exhausted = EXHAUSTED.load(Relaxed),
        reused = REUSED.load(Relaxed),
        shared_capacity = CAPACITY,
        max_pages = MAX_PAGES,
        retired_pages = RETIRED_PAGES.load(Relaxed),
        "private descriptor arena telemetry (not resident bytes)"
    );
}
