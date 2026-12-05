//! Immutable GPU upload for the explicit texture-SRV mapping ABI.
//! The caller cannot obtain a writable CPU pointer after publication.
#![allow(dead_code)]
use super::super::arena::Slot;
use super::*;
use scarlett_shader::emit::{BINDLESS_MAPPING_SLOT, BINDLESS_MAPPING_WORDS, ROOT_CBV_SPACE};
pub(in crate::rt_alias) struct MappingBuffer {
    snapshot: Arc<Snapshot>,
    null: Slot,
    buffer: ID3D12Resource,
}
impl MappingBuffer {
    pub(in crate::rt_alias) fn new(
        host: &crate::host::Host,
        snapshot: Arc<Snapshot>,
    ) -> Result<Arc<Self>> {
        let first = snapshot.owners().next().ok_or(RegistryError::Invalid)?;
        if !first.matches(&host.device) {
            return Err(RegistryError::Invalid.into());
        }
        let null = first.arena().allocate()?;
        null.init_null_texture();
        let mut words = snapshot.words();
        for word in &mut words {
            if *word == UNMAPPED {
                *word = null.index;
            }
        }
        words.extend_from_slice(&[null.index, null.index]);
        if words.len() != BINDLESS_MAPPING_WORDS {
            return Err(RegistryError::Invalid.into());
        }
        let bytes = (words.len() * 4) as u64;
        let (buffer, data) = host.shared_buffer(bytes).ok_or(RegistryError::Busy)?;
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data, bytes as usize);
            host.device.GetDeviceRemovedReason()?;
        }
        Ok(Arc::new(Self {
            snapshot,
            null,
            buffer,
        }))
    }
    pub(in crate::rt_alias) fn snapshot(&self) -> &Snapshot {
        &self.snapshot
    }
    pub(in crate::rt_alias) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }
    pub(in crate::rt_alias) fn root_parameter() -> D3D12_ROOT_PARAMETER1 {
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: u32::from(BINDLESS_MAPPING_SLOT),
                    RegisterSpace: ROOT_CBV_SPACE,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC,
                },
            },
        }
    }
    pub(in crate::rt_alias) fn heap(&self) -> &ID3D12DescriptorHeap {
        self.null.heap()
    }
}
