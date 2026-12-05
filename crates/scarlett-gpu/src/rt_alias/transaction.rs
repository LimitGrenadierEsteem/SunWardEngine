//! Immutable private descriptor publications in shared physical arenas.
#![allow(dead_code)]
use super::{
    allocator::Error,
    arena::{self, Arena, Slot},
    lease::Ready,
    registry::{Error as RegistryError, OwnedDescriptorLease},
};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::*;
type Result<T> = std::result::Result<T, Error>;
pub(super) struct Publication {
    pub generation: u64,
    pub source: Option<(u64, u32, u64)>,
    slot: Slot,
    _pin: OwnedDescriptorLease,
    ready: Arc<Ready>,
}
impl Publication {
    pub(super) fn resource(&self) -> &ID3D12Resource {
        self.ready.native()
    }
    pub(super) fn matches(&self, device: &ID3D12Device) -> bool {
        use windows::core::Interface;
        self.ready.device().as_raw() == device.as_raw()
    }
    pub(super) fn heap(&self) -> &ID3D12DescriptorHeap {
        self.slot.heap()
    }
    pub(super) fn gpu(&self) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        self.slot.gpu()
    }
    pub(super) fn arena(&self) -> &Arc<Arena> {
        self.slot.arena()
    }
    pub(super) fn physical(&self) -> (u32, u64) {
        (self.slot.index, self.slot.generation)
    }
    pub(super) fn identity(&self) -> (u64, u32, u64) {
        (self.slot.page_id(), self.slot.index, self.slot.generation)
    }
    pub(super) fn backing(&self) -> (u64, u64) {
        self.ready.backing()
    }
}
struct State {
    next: u64,
    current: Option<Arc<Publication>>,
}
pub(super) struct Table {
    device: ID3D12Device,
    arena: Arc<Arena>,
    state: Mutex<State>,
}
impl Table {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        Self::new_on(device, arena::shared(device)?)
    }
    pub(super) fn new_on(device: &ID3D12Device, arena: Arc<Arena>) -> Result<Self> {
        if !arena.matches(device) {
            return Err(RegistryError::Invalid.into());
        }
        Ok(Self {
            device: device.clone(),
            arena,
            state: Mutex::new(State {
                next: 1,
                current: None,
            }),
        })
    }
    /// SAFETY: private caller controls resource state and retains a snapshot
    /// through recording and submission (or uses SnapshotFlight).
    pub(super) unsafe fn replace(&self, ready: &Arc<Ready>) -> Result<Arc<Publication>> {
        if !self.arena.matches(ready.device()) {
            return Err(RegistryError::Invalid.into());
        }
        let pin = ready.descriptor_pin()?;
        let resource = ready.native();
        let desc = unsafe { resource.GetDesc() };
        if desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0 {
            return Err(RegistryError::Invalid.into());
        }
        let slot = self.arena.allocate()?;
        unsafe {
            self.device
                .CreateShaderResourceView(resource, None, slot.cpu());
        }
        slot.publish();
        unsafe { self.device.GetDeviceRemovedReason() }?;
        self.commit(ready.clone(), pin, slot, None)
    }
    pub(super) unsafe fn copy(&self, source: &Publication) -> Result<Arc<Publication>> {
        let ready = &source.ready;
        if !self.arena.matches(ready.device()) {
            return Err(RegistryError::Invalid.into());
        }
        let pin = ready.descriptor_pin()?;
        let slot = self.arena.allocate()?;
        unsafe {
            self.device.CopyDescriptorsSimple(
                1,
                slot.cpu(),
                source.slot.cpu(),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        slot.publish();
        unsafe { self.device.GetDeviceRemovedReason() }?;
        self.commit(ready.clone(), pin, slot, Some(source.identity()))
    }
    fn commit(
        &self,
        ready: Arc<Ready>,
        pin: OwnedDescriptorLease,
        slot: Slot,
        source: Option<(u64, u32, u64)>,
    ) -> Result<Arc<Publication>> {
        let mut state = self.state.lock().map_err(|_| RegistryError::Poisoned)?;
        let generation = state.next;
        state.next = generation.checked_add(1).ok_or(RegistryError::Overflow)?;
        let published = Arc::new(Publication {
            generation,
            source,
            slot,
            _pin: pin,
            ready,
        });
        state.current = Some(published.clone());
        Ok(published)
    }
    pub(super) fn snapshot(&self) -> Option<Arc<Publication>> {
        self.state.lock().ok()?.current.clone()
    }
    pub(super) fn clear(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.current = None;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::super::lease::Pending;
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    fn ready(mut p: Pending) -> Ready {
        let start = std::time::Instant::now();
        loop {
            if let Some(r) = p.poll().unwrap() {
                return r;
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(10));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    #[test]
    #[ignore = "explicit native hardware acceptance"]
    fn native_transaction_shader_snapshots() {
        let host = crate::host::host().expect("native host required");
        let d = &host.device;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let a = Arc::new(ready(
            Pending::start(host, desc, [1.0, 0.0, 0.0, 1.0]).unwrap(),
        ));
        let b = Arc::new(ready(
            Pending::start(host, desc, [0.0, 1.0, 0.0, 1.0]).unwrap(),
        ));
        let table = Table::new(d).unwrap();
        let old = unsafe { table.replace(&a) }.unwrap();
        let new = unsafe { table.replace(&b) }.unwrap();
        assert_ne!(old.generation, new.generation);
        assert_eq!(table.snapshot().unwrap().generation, new.generation);
        const HLSL: &str = r#"
Texture2D<float4> tex : register(t0);
RWByteAddressBuffer result : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(1,1,1)]
void main(){ result.Store4(0,asuint(tex.Load(int3(0,0,0)))); }
"#;
        let code =
            crate::host::compile(HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .unwrap();
        let root: ID3D12RootSignature = unsafe { d.CreateRootSignature(0, &code) }.unwrap();
        let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = unsafe { d.CreateComputePipelineState(&pso_desc) }.unwrap();
        unsafe {
            std::mem::ManuallyDrop::drop(&mut pso_desc.pRootSignature);
        }
        let read = |p: &Publication, expected: [f32; 4]| {
            let list = host.new_list().unwrap();
            let (output, data) = host.shared_buffer(256).unwrap();
            list.keep(&output);
            list.keep(p.heap());
            list.keep(p.resource());
            list.keep(&root);
            list.keep(&pso);
            // Snapshot is borrowed throughout the actual synchronous submission.
            unsafe {
                std::ptr::write_bytes(data, 0xee, 16);
                let l = &list.list;
                l.SetDescriptorHeaps(&[Some(p.heap().clone())]);
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pso);
                l.SetComputeRootDescriptorTable(0, p.gpu());
                l.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                l.ResourceBarrier(&[
                    crate::host::transition(
                        p.resource(),
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ),
                    crate::host::transition(
                        &output,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    ),
                ]);
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(&[
                    crate::host::transition(
                        p.resource(),
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ),
                    crate::host::transition(
                        &output,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COMMON,
                    ),
                ]);
            }
            list.close();
            host.execute_sync_internal(&list);
            unsafe { d.GetDeviceRemovedReason() }.unwrap();
            let result = unsafe { std::ptr::read_unaligned(data.cast::<[f32; 4]>()) };
            assert_eq!(result, expected);
        };
        // Both actual SRVs remain readable after atomic logical replacement.
        read(&old, [1.0, 0.0, 0.0, 1.0]);
        read(&new, [0.0, 1.0, 0.0, 1.0]);
        let copied = unsafe { table.copy(&old) }.unwrap();
        assert_eq!(copied.source, Some(old.identity()));
        assert_eq!(table.snapshot().unwrap().generation, copied.generation);
        read(&copied, [1.0, 0.0, 0.0, 1.0]);
        // Force commit failure before publishing: old snapshot remains current.
        table.state.lock().unwrap().next = u64::MAX;
        assert!(unsafe { table.replace(&b) }.is_err());
        assert_eq!(table.snapshot().unwrap().generation, copied.generation);
        table.clear();
        assert!(table.snapshot().is_none());
        drop(old);
        drop(new);
        drop(copied);
        drop(table);
        let _ = ready(
            Arc::try_unwrap(a)
                .ok()
                .unwrap()
                .recycle([0.0, 0.0, 1.0, 1.0])
                .unwrap(),
        );
        eprintln!(
            "RT_ALIAS_TRANSACTION_PASS: three immutable SRV generations, staged copy and rollback verified, shader readback verified, allocation recycled after descriptor drop"
        );
    }
}

#[cfg(test)]
mod async_tests;
