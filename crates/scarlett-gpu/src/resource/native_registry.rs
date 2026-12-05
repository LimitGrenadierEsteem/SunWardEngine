//! native registry.
use super::*;

/// Guest object identity is separate from the serial of its host backing.
/// The registry lock prevents destruction while acquiring a nonzero COM ref.
#[cfg(windows)]
#[derive(Default)]
pub(super) struct NativeResourceRegistry {
    pub(super) next: u64,
    pub(super) objects: std::collections::BTreeMap<usize, u64>,
}
#[cfg(windows)]
pub(super) fn native_registry() -> &'static std::sync::Mutex<NativeResourceRegistry> {
    static REGISTRY: std::sync::OnceLock<std::sync::Mutex<NativeResourceRegistry>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}
#[cfg(windows)]
pub(super) fn register_native_identity(guest: usize) {
    let mut r = native_registry().lock().unwrap_or_else(|e| e.into_inner());
    r.next = r
        .next
        .checked_add(1)
        .expect("resource generation exhausted");
    let generation = r.next;
    r.objects.insert(guest, generation);
}
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeTextureToken {
    pub(super) guest: usize,
    pub(super) generation: u64,
    pub(super) serial: u64,
}
// Audit only: correlate a materialized descriptor with the current guest
// generation and exact backing serial. Never pin or re-enter host creation
// from the descriptor lock; absence of evidence is not retirement proof.
#[cfg(windows)]
pub(crate) fn audit_alias_descriptor(
    guest: This,
    copy: &HostTexture,
    slot: usize,
    kind: &'static str,
) {
    if !crate::rt_alias::runtime::enabled() || !crate::rt_alias::writable(copy.flags()) {
        return;
    }
    let generation = native_registry()
        .lock()
        .ok()
        .and_then(|r| r.objects.get(&(guest as usize)).copied());
    crate::rt_alias::runtime::descriptor(guest as usize, generation, copy.serial, slot, kind);
}
/// Owns the host wrapper, not merely a COM pointer. The caller must retain
/// this lease for the complete GPU submission (including all queue fences).
#[cfg(windows)]
pub struct NativeTextureLease {
    pub(super) token: NativeTextureToken,
    pub(super) host: std::sync::Arc<HostTexture>,
}
#[cfg(windows)]
impl NativeTextureLease {
    pub fn token(&self) -> NativeTextureToken {
        self.token
    }
    pub fn allocation_id(&self) -> Option<u64> {
        crate::lifetime_notice::allocation_id(self.resource())
    }
    pub(crate) fn keep_on(&self, list: &crate::host::HostList) {
        list.keep_texture(&self.host);
    }
    pub fn resource(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        &self.host.texture
    }
}
#[cfg(windows)]
pub(super) struct GuestResourcePin(pub(super) This);
#[cfg(windows)]
impl Drop for GuestResourcePin {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}
#[cfg(windows)]
pub(super) fn acquire_native_texture(
    guest: usize,
    expected: Option<NativeTextureToken>,
    make: bool,
) -> Option<NativeTextureLease> {
    let (pin, generation) = {
        let registry = native_registry().lock().unwrap_or_else(|e| e.into_inner());
        let generation = *registry.objects.get(&guest)?;
        if expected.is_some_and(|t| t.guest != guest || t.generation != generation) {
            return None;
        }
        let this = guest as This;
        // SAFETY: registration is removed before the allocation is destroyed.
        if !unsafe { object::try_pin_live(this) } {
            return None;
        }
        (GuestResourcePin(this), generation)
    };
    let host = if make {
        host_copy(pin.0)
    } else {
        made_copy(pin.0)
    }?;
    // A cropped or sparse host copy cannot stand in for the full FFX texture.
    if host.base != 0 || host.tiled.is_some() {
        return None;
    }
    let token = NativeTextureToken {
        guest,
        generation,
        serial: host.serial,
    };
    if expected.is_some_and(|t| t != token) {
        return None;
    }
    if crate::rt_alias::writable(host.flags()) {
        crate::rt_alias::runtime::native_token(guest, generation, host.serial);
    }
    Some(NativeTextureLease { token, host })
}
#[cfg(windows)]
pub(crate) fn ffx_texture(guest: usize) -> Option<NativeTextureLease> {
    acquire_native_texture(guest, None, true)
}
#[cfg(windows)]
impl NativeTextureLease {
    pub(crate) fn settle_ffx(&self, list: &crate::host::HostList, write: bool) {
        list.settle(&self.host, if write { 0x8 } else { 0x40 });
    }
    pub(crate) fn allows_uav(&self) -> bool {
        self.host.flags() & 4 != 0
    }
}
/// Capture a live, already materialized full texture. Does not create or
/// transition resources. A later rebind must validate the captured token.
#[cfg(windows)]
pub fn capture_native_texture(guest: usize) -> Option<NativeTextureLease> {
    acquire_native_texture(guest, None, false)
}
#[cfg(windows)]
pub fn resolve_native_texture(token: NativeTextureToken) -> Option<NativeTextureLease> {
    acquire_native_texture(token.guest, Some(token), false)
}

/// Identity of a range in one guest buffer and native backing.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBufferToken {
    pub(super) guest: usize,
    pub(super) generation: u64,
    pub(super) shadow_id: u64,
    // Both positions are relative to their respective resource. A token
    // must not depend on the caller's guest virtual address.
    pub(super) resource_offset: u64,
    pub(super) native_offset: u64,
    pub(super) len: u64,
}
/// Retains the native backing. Does not guarantee freshness or resource state.
#[cfg(windows)]
pub struct NativeBufferLease {
    pub(super) token: NativeBufferToken,
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) offset: u64,
    pub(super) gpu: u64,
}
#[cfg(windows)]
impl NativeBufferLease {
    pub fn token(&self) -> NativeBufferToken {
        self.token
    }
    pub fn allocation_id(&self) -> Option<u64> {
        crate::lifetime_notice::allocation_id(self.resource())
    }
    pub(crate) fn keep_on(&self, list: &crate::host::HostList) {
        list.keep_native_buffer(&self.shadow);
    }
    /// Translate a native GPU VA only within this validated, retained lease.
    /// No inference from unrelated addresses or unowned backing allocations.
    pub fn offset_for_gpu_range(&self, address: u64, len: u64) -> Option<u64> {
        if len == 0 {
            return None;
        }
        let delta = address.checked_sub(self.gpu)?;
        if delta.checked_add(len)? > self.len() {
            return None;
        }
        self.offset.checked_add(delta)
    }
    pub fn resource(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        &self.shadow.buffer
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn gpu_address(&self) -> u64 {
        self.gpu
    }
    /// Offset in the guest resource's declared extent, not a CPU pointer.
    pub fn resource_offset(&self) -> u64 {
        self.token.resource_offset
    }
    pub fn len(&self) -> u64 {
        self.token.len
    }
    pub fn is_empty(&self) -> bool {
        self.token.len == 0
    }
}
#[cfg(windows)]
pub(super) fn acquire_native_buffer(
    guest: usize,
    address: u64,
    len: u64,
    expected: Option<NativeBufferToken>,
) -> Option<NativeBufferLease> {
    acquire_buffer_range(guest, address, len, false, expected)
}

#[cfg(windows)]
fn acquire_buffer_range(
    guest: usize,
    value: u64,
    len: u64,
    by_offset: bool,
    expected: Option<NativeBufferToken>,
) -> Option<NativeBufferLease> {
    if len == 0 {
        return None;
    }
    let (pin, generation) = {
        let registry = native_registry().lock().unwrap_or_else(|e| e.into_inner());
        let generation = *registry.objects.get(&guest)?;
        if expected.is_some_and(|t| t.guest != guest || t.generation != generation) {
            return None;
        }
        let this = guest as This;
        if !unsafe { object::try_pin_live(this) } {
            return None;
        }
        (GuestResourcePin(this), generation)
    };
    let r = resource(pin.0);
    if r.desc.dimension != BUFFER {
        return None;
    }
    let start = r.data() as u64;
    let (address, resource_offset) =
        checked_resource_range(start, r.desc.width, value, len, by_offset)?;
    let shadow = crate::shadow::native_owned_copy(guest, start, address, len)?;
    let (base, _) = shadow.span();
    let span = shadow.native_span(address, len)?;
    let (gpu, offset) = (span.gpu, span.offset);
    if offset < address.checked_sub(base)? {
        return None;
    }
    let token = NativeBufferToken {
        guest,
        generation,
        shadow_id: shadow.id(),
        resource_offset,
        native_offset: offset,
        len,
    };
    if expected.is_some_and(|t| t != token) {
        return None;
    }
    Some(NativeBufferLease {
        token,
        shadow,
        offset,
        gpu,
    })
}
/// Validate relative and legacy absolute requests using the same contract.
/// The complete declared resource and requested range must not overflow.
fn checked_resource_range(
    base: u64,
    width: u64,
    value: u64,
    len: u64,
    by_offset: bool,
) -> Option<(u64, u64)> {
    if base == 0 || len == 0 {
        return None;
    }
    base.checked_add(width)?;
    let relative = if by_offset {
        value
    } else {
        value.checked_sub(base)?
    };
    if relative.checked_add(len)? > width {
        return None;
    }
    Some((base.checked_add(relative)?, relative))
}

#[cfg(test)]
mod resource_range_tests {
    use super::*;
    #[test]
    fn relative_and_legacy_requests_agree() {
        assert_eq!(
            checked_resource_range(0x1000, 256, 32, 64, true),
            Some((0x1020, 32))
        );
        assert_eq!(
            checked_resource_range(0x1000, 256, 0x1020, 64, false),
            Some((0x1020, 32))
        );
        assert_eq!(
            checked_resource_range(0x2000, 256, 32, 64, true),
            Some((0x2020, 32))
        );
        assert_eq!(
            checked_resource_range(0x1000, 256, 255, 1, true),
            Some((0x10ff, 255))
        );
    }
    #[test]
    fn rejects_empty_unowned_and_wrapped_ranges() {
        assert!(checked_resource_range(0, 256, 0, 1, true).is_none());
        assert!(checked_resource_range(0x1000, 256, 0, 0, true).is_none());
        assert!(checked_resource_range(0x1000, 256, 255, 2, true).is_none());
        assert!(checked_resource_range(0x1000, 256, 0xfff, 1, false).is_none());
        assert!(checked_resource_range(0x1000, 256, u64::MAX, 2, true).is_none());
        assert!(checked_resource_range(u64::MAX - 8, 16, 0, 1, true).is_none());
    }
}

/// Resolve only a materialized range of a known guest resource. Does not
/// allocate a mirror, refresh its contents, or transition its state.
#[cfg(windows)]
pub fn capture_native_buffer(guest: usize, address: u64, len: u64) -> Option<NativeBufferLease> {
    acquire_native_buffer(guest, address, len, None)
}
#[cfg(windows)]
pub fn resolve_native_buffer(token: NativeBufferToken) -> Option<NativeBufferLease> {
    acquire_buffer_range(
        token.guest,
        token.resource_offset,
        token.len,
        true,
        Some(token),
    )
}

/// Native resource + byte range API. The caller does not pass guest CPU
/// addresses; the same pinned object and backing generation are verified.
#[cfg(windows)]
pub fn capture_native_buffer_offset(
    guest: usize,
    offset: u64,
    len: u64,
) -> Option<NativeBufferLease> {
    acquire_buffer_range(guest, offset, len, true, None)
}
