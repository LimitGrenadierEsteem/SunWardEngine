//! Private logical-index snapshots. One bound physical descriptor page
//! per snapshot; no guest ABI interception. Unmapped indices are rejected.
#![allow(dead_code)]
use super::{allocator::Error, registry::Error as RegistryError, transaction::Publication};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};
type Result<T> = std::result::Result<T, Error>;
pub(super) const LOGICAL_LIMIT: u32 = scarlett_shader::emit::BINDLESS_LOGICAL_LIMIT;
pub(super) const UNMAPPED: u32 = u32::MAX;
#[derive(Clone)]
pub(super) struct Entry {
    pub main: Arc<Publication>,
    pub twin: Option<Arc<Publication>>,
}
pub(super) struct Snapshot {
    pub epoch: u64,
    entries: BTreeMap<u32, Entry>,
}
impl Snapshot {
    pub fn resolve(&self, index: u32) -> Option<&Entry> {
        self.entries.get(&index)
    }
    pub fn page(&self) -> Option<&ID3D12DescriptorHeap> {
        self.entries.values().next().map(|e| e.main.heap())
    }
    pub fn owners(&self) -> impl Iterator<Item = &Arc<Publication>> {
        self.entries
            .values()
            .flat_map(|e| std::iter::once(&e.main).chain(e.twin.iter()))
    }
    /// Dense shader mapping, [main, twin] per logical index. Only the
    /// immutable page bound by this snapshot may be used for indexing.
    pub fn words(&self) -> Vec<u32> {
        let mut words = vec![UNMAPPED; LOGICAL_LIMIT as usize * 2];
        for (&i, e) in &self.entries {
            words[i as usize * 2] = e.main.physical().0;
            if let Some(t) = &e.twin {
                words[i as usize * 2 + 1] = t.physical().0;
            }
        }
        words
    }
}
pub(super) struct Mapping {
    current: Mutex<Arc<Snapshot>>,
}
impl Mapping {
    pub fn new() -> Self {
        Self {
            current: Mutex::new(Arc::new(Snapshot {
                epoch: 0,
                entries: BTreeMap::new(),
            })),
        }
    }
    pub fn snapshot(&self) -> Result<Arc<Snapshot>> {
        Ok(self
            .current
            .lock()
            .map_err(|_| RegistryError::Poisoned)?
            .clone())
    }
    /// Compare-and-publish a complete main/twin pair or removal. Stale
    /// writers cannot silently overwrite a newer logical snapshot.
    pub fn replace(
        &self,
        expected: u64,
        index: u32,
        entry: Option<Entry>,
    ) -> Result<Arc<Snapshot>> {
        if index >= LOGICAL_LIMIT {
            return Err(RegistryError::Invalid.into());
        }
        let mut current = self.current.lock().map_err(|_| RegistryError::Poisoned)?;
        if current.epoch != expected {
            return Err(RegistryError::Stale.into());
        }
        let mut entries = current.entries.clone();
        if let Some(e) = entry {
            entries.insert(index, e);
        } else {
            entries.remove(&index);
        }
        let next = Snapshot {
            epoch: expected.checked_add(1).ok_or(RegistryError::Overflow)?,
            entries,
        };
        if let Some(page) = next.page() {
            if next.owners().any(|p| p.heap().as_raw() != page.as_raw()) {
                return Err(RegistryError::Invalid.into());
            }
        }
        let next = Arc::new(next);
        *current = next.clone();
        Ok(next)
    }
}
#[cfg(test)]
mod abi_tests;
pub(super) mod gpu_buffer;
#[cfg(test)]
mod tests;
