//! One native mapping per COM identity: scoped reads or lifetime mappings.
//! The caller remains responsible for CPU range leases and GPU fences.
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use windows::Win32::Graphics::Direct3D12::{D3D12_RANGE, ID3D12Resource};
use windows::core::{IUnknown, Interface};

// Zero means a scoped or not-yet-published mapping. A nonzero address
// is published only after the native object owns the lifetime notification.
static CLAIMS: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) struct Claim(usize);
impl Claim {
    fn acquire(identity: usize) -> Option<Self> {
        use std::collections::hash_map::Entry;
        let mut claims = CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
        match claims.entry(identity) {
            Entry::Vacant(slot) => { slot.insert(0); Some(Self(identity)) }
            Entry::Occupied(_) => None,
        }
    }
    fn publish(&self, address: usize) {
        assert_ne!(address, 0);
        let mut claims = CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
        let slot = claims.get_mut(&self.0).expect("live native mapping claim");
        assert_eq!(*slot, 0);
        *slot = address;
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        CLAIMS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.0);
    }
}

/// Permanently map an unpublished CPU-visible buffer. D3D12 permits a
/// persistent mapping to remain until the final resource release. Attach
/// a claim to the resource itself, never a COM reference back to it (cycle).
/// On failure no pointer is published and any successful Map is undone.
/// SAFETY: caller owns creation and all later range/fence synchronization.
pub(crate) unsafe fn persistent(
    resource: &ID3D12Resource,
    read: Option<&D3D12_RANGE>,
) -> windows::core::Result<*mut u8> {
    use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG};
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER;
    let identity: IUnknown = resource.cast()?;
    let desc = unsafe { resource.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        || read.is_some_and(|r| r.Begin > r.End || r.End as u64 > desc.Width)
    {
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    }
    let claim = Arc::new(Claim::acquire(identity.as_raw() as usize)
        .ok_or_else(|| windows::core::Error::from_hresult(E_INVALIDARG))?);
    let mut data = std::ptr::null_mut();
    unsafe { resource.Map(0, read.map(std::ptr::from_ref), Some(&mut data))?; }
    if data.is_null() || !crate::lifetime_notice::watch_mapping(resource, claim.clone()) {
        unsafe { resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })); }
        return Err(windows::core::Error::from_hresult(E_FAIL));
    }
    claim.publish(data as usize);
    Ok(data.cast())
}

/// Borrow an already mapped address without invoking Map again. Caller
/// must retain the resource and obey its existing synchronization contract.
pub(crate) fn persistent_address(resource: &ID3D12Resource) -> Option<*const u8> {
    let identity: IUnknown = resource.cast().ok()?;
    let claims = CLAIMS.lock().unwrap_or_else(|e| e.into_inner());
    let address = *claims.get(&(identity.as_raw() as usize))?;
    (address != 0).then_some(address as *const u8)
}

/// Not cloneable. Retains the native allocation until after Unmap.
pub(crate) struct ReadMapping {
    _claim: Claim,
    resource: ID3D12Resource,
    address: usize,
}

impl ReadMapping {
    /// SAFETY: the caller must own CPU read access to a CPU-visible buffer
    /// and ensure no unretired GPU operation touches the bytes being consumed.
    /// Persistent mappings additionally require an external range/fence lease.
    pub(crate) unsafe fn new(resource: &ID3D12Resource, read: Option<&D3D12_RANGE>) -> Option<Self> {
        // COM identity, not a particular interface pointer, owns the Map.
        let identity: IUnknown = resource.cast().ok()?;
        let desc = unsafe { resource.GetDesc() };
        let width = desc.Width;
        if desc.Dimension != windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_BUFFER
            || read.is_some_and(|r| r.Begin > r.End || r.End as u64 > width) {
            tracing::error!(width, "invalid CPU readback range");
            return None;
        }
        let Some(claim) = Claim::acquire(identity.as_raw() as usize) else {
            tracing::error!("duplicate CPU readback mapping rejected");
            return None;
        };
        let mut data = std::ptr::null_mut();
        unsafe { resource.Map(0, read.map(std::ptr::from_ref), Some(&mut data)).ok()?; }
        if data.is_null() {
            unsafe { resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })); }
            return None;
        }
        Some(Self { _claim: claim, resource: resource.clone(), address: data as usize })
    }

    pub(crate) fn resource(&self) -> &ID3D12Resource { &self.resource }
    pub(crate) fn address(&self) -> usize { self.address }
    pub(crate) fn ptr(&self) -> *const u8 { self.address as *const u8 }
}
impl Drop for ReadMapping {
    fn drop(&mut self) {
        // Read-only mapping: never report CPU writes to the driver.
        unsafe { self.resource.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mapping_claim_is_exclusive_until_drop() {
        let first = Claim::acquire(usize::MAX).unwrap();
        assert!(Claim::acquire(usize::MAX).is_none());
        let other = Claim::acquire(usize::MAX - 1).unwrap();
        drop(first);
        let again = Claim::acquire(usize::MAX).unwrap();
        assert!(Claim::acquire(usize::MAX - 1).is_none());
        drop((again, other));
        assert!(Claim::acquire(usize::MAX - 1).is_some());
    }
}
