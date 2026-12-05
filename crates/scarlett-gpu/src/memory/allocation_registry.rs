//! Opt-in committed-buffer ownership accounting. Requested/aligned bytes
//! are not a measurement of WDDM residency or physical page occupancy.
use std::collections::HashMap;
use crate::resource::pc_native_profile::Domain;
#[path = "allocation_lifetime.rs"]
mod lifetime;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    Texture,
    Shadow,
    Scratch,
    Readback,
    Upload,
    Other,
}
const CLASSES: usize = 6;
pub(crate) const NAMES: [&str; CLASSES] = [
    "texture", "shadow", "scratch", "readback", "upload", "other",
];
#[derive(Clone, Copy, Debug)]
struct Entry {
    class: Class,
    domain: Domain,
    bytes: u64,
    owner: &'static str,
    line: u32,
    committed: bool,
    committed_ms: Option<u64>,
}
#[derive(Default)]
struct Registry {
    entries: HashMap<u64, Entry>,
    flights: HashMap<u64, HashMap<FenceKey, u32>>,
}
static LIFETIMES: [lifetime::Stats; CLASSES] = [const { lifetime::Stats::new() }; CLASSES];
const SHARDS: usize = 16;
static REGISTRY: [Mutex<Option<Registry>>; SHARDS] = [const { Mutex::new(None) }; SHARDS];
static NEXT: AtomicU64 = AtomicU64::new(1);
static ATTACH_FAILED: AtomicU64 = AtomicU64::new(0);
static PENDING: super::memory_reservation::Budget = super::memory_reservation::Budget::new();

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        lifetime::enabled()
            || std::env::var_os("SCARLETT_ALLOCATION_OWNERSHIP").is_some_and(|v| v == "1")
    })
}
pub(crate) fn tracking_enabled() -> bool {
    crate::resource::pc_native_profile::enabled() || enabled()
}
pub(crate) fn domain_of(id:u64) -> Option<Domain> {
    with(id, |r| r.entries.get(&id).filter(|e|e.committed).map(|e|e.domain))
}
pub(crate) fn class_for(file: &str, fallback: Class) -> Class {
    let mut parts = file.rsplit(['/', '\\']);
    let name = parts.next().unwrap_or(file);
    if name == "shadow.rs" {
        return Class::Shadow;
    }
    if name == "texture.rs" || name == "pool.rs" {
        return Class::Texture;
    }
    for part in parts {
        if part == "shadow" {
            return Class::Shadow;
        }
        if part == "texture" {
            return Class::Texture;
        }
    }
    fallback
}
fn with<R>(id: u64, f: impl FnOnce(&mut Registry) -> R) -> R {
    f(REGISTRY[id as usize % SHARDS]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Registry::default))
}
pub(crate) struct Pending {
    id: u64,
    credit: super::memory_reservation::Lease<'static>,
}
pub(crate) struct Token {
    id: u64,
}
impl Token {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FenceKey {
    pub timeline: usize,
    pub value: u64,
    pub kind: usize,
}
static UNRESOLVED_RELEASES: AtomicU64 = AtomicU64::new(0);
pub(crate) fn record_fence(id: u64, key: FenceKey) -> bool {
    if key.timeline == 0 || key.value == 0 || key.value == u64::MAX || key.kind >= 3 {
        return false;
    }
    with(id, |r| {
        if !r.entries.get(&id).is_some_and(|e| e.committed) {
            return false;
        }
        let n = r.flights.entry(id).or_default().entry(key).or_default();
        let Some(next) = n.checked_add(1) else {
            return false;
        };
        *n = next;
        true
    })
}
pub(crate) fn complete_fence(id: u64, key: FenceKey, observed: u64) -> bool {
    if observed == u64::MAX || observed < key.value {
        return false;
    }
    with(id, |r| {
        let Some(keys) = r.flights.get_mut(&id) else {
            return false;
        };
        let Some(n) = keys.get_mut(&key) else {
            return false;
        };
        *n -= 1;
        if *n == 0 {
            keys.remove(&key);
        }
        if keys.is_empty() {
            r.flights.remove(&id);
        }
        true
    })
}
impl Drop for Token {
    fn drop(&mut self) {
        with(self.id, |r| {
            if r.flights.remove(&self.id).is_some() {
                UNRESOLVED_RELEASES.fetch_add(1, Relaxed);
            }
            if let Some(e) = r.entries.remove(&self.id) {
                if let Some(at) = e.committed_ms {
                    LIFETIMES[e.class as usize]
                        .release(e.bytes, lifetime::now_ms().saturating_sub(at));
                }
            }
        });
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        if self.id != 0 {
            with(self.id, |r| {
                if let Some(e) = r.entries.remove(&self.id) {
                    if lifetime::enabled() {
                        LIFETIMES[e.class as usize].rollback.fetch_add(1, Relaxed);
                    }
                }
            });
        }
    }
}
impl Pending {
    #[cfg(test)]
    pub(crate) fn commit(self) -> Token { self.commit_with_domain(Domain::Unknown) }
    pub(crate) fn commit_with_domain(mut self, domain: Domain) -> Token {
        let id = self.id;
        with(id, |r| {
            let e = r.entries.get_mut(&id).expect("pending allocation owner");
            e.committed = true;
            e.domain = domain;
            if lifetime::enabled() {
                e.committed_ms = Some(lifetime::now_ms());
                LIFETIMES[e.class as usize].commit(e.bytes);
            }
        });
        self.id = 0;
        self.credit.release();
        Token { id }
    }
}
/// Mandatory allocations are observed, not refused on stale OS samples.
/// The existing staging admission policy remains responsible for enforcement.
pub(crate) fn begin(
    class: Class,
    bytes: u64,
    owner: &'static std::panic::Location<'static>,
) -> Option<Pending> {
    if !tracking_enabled() {
        return None;
    }
    begin_inner(class, bytes, owner.file(), owner.line())
}
fn begin_inner(class: Class, bytes: u64, owner: &'static str, line: u32) -> Option<Pending> {
    let bytes = bytes.max(1);
    let credit = PENDING.reserve(bytes, u64::MAX)?;
    let id = NEXT
        .fetch_update(Relaxed, Relaxed, |n| n.checked_add(1))
        .ok()?;
    with(id, |r| {
        r.entries.insert(
            id,
            Entry {
                class,
                domain: Domain::Unknown,
                bytes,
                owner,
                line,
                committed: false,
                committed_ms: None,
            },
        );
    });
    Some(Pending { id, credit })
}
pub(crate) fn attach_failed() {
    ATTACH_FAILED.fetch_add(1, Relaxed);
}
pub(crate) fn report() {
    if !tracking_enabled() {
        return;
    }
    // No OS/COM calls while holding this lock. Do not block telemetry.
    let Ok(shards) = REGISTRY
        .iter()
        .map(|s| s.try_lock())
        .collect::<Result<Vec<_>, _>>()
    else {
        return;
    };
    let mut pending = [0u64; CLASSES];
    let mut live = [0u64; CLASSES];
    let mut count = [0u64; CLASSES];
    let mut dependencies = [0u64; 3];
    let mut domains = [0u64; 4];
    let mut largest: Option<(u64, Entry)> = None;
    let lifetime_on = lifetime::enabled();
    let now = if lifetime_on { lifetime::now_ms() } else { 0 };
    let mut sites: HashMap<(usize, &str, u32), (u64, u64, u64, u64)> = HashMap::new();
    for r in shards.iter().filter_map(|s| s.as_ref()) {
        for keys in r.flights.values() {
            for (key, n) in keys {
                dependencies[key.kind] += u64::from(*n);
            }
        }
        for (&id, &e) in &r.entries {
            let i = e.class as usize;
            if e.committed {
                domains[e.domain as usize] = domains[e.domain as usize].saturating_add(e.bytes);
                live[i] = live[i].saturating_add(e.bytes);
                count[i] += 1;
                if let Some(at) = e.committed_ms {
                    let age = now.saturating_sub(at);
                    let s = sites.entry((i, e.owner, e.line)).or_default();
                    s.0 = s.0.saturating_add(e.bytes);
                    s.1 += 1;
                    s.2 = s.2.max(age);
                    if age >= 120000 {
                        s.3 = s.3.saturating_add(e.bytes);
                    }
                }
                if largest.is_none_or(|(_, old)| e.bytes > old.bytes) {
                    largest = Some((id, e));
                }
            } else {
                pending[i] = pending[i].saturating_add(e.bytes);
            }
        }
    }
    drop(shards);
    tracing::info!(target:"scarlett_gpu::allocation_ownership",
        local_preferred_bytes=domains[0],system_preferred_bytes=domains[1],
        unified_preferred_bytes=domains[2],unknown_bytes=domains[3],
        "native_allocation_domains (requested bytes, not residency)");
    let [
        descriptor_operands,
        descriptor_truncated,
        descriptor_missing,
    ] = crate::fence_ownership::descriptor_snapshot_stats();
    tracing::info!(target:"scarlett_gpu::allocation_ownership",descriptor_operands,descriptor_truncated,descriptor_missing,"descriptor allocation closure observations");
    tracing::info!(target:"scarlett_gpu::allocation_ownership", graphics=dependencies[0],compute=dependencies[1],copy=dependencies[2],unresolved_releases=UNRESOLVED_RELEASES.load(Relaxed),quarantined=crate::fence_ownership::quarantined(),recovered=crate::fence_ownership::recovered(),"allocation_fences_observed");
    for i in 0..CLASSES {
        tracing::info!(target:"scarlett_gpu::allocation_ownership", class=NAMES[i],
            pending_bytes=pending[i], committed_bytes=live[i], allocations=count[i],
            attach_failed=ATTACH_FAILED.load(Relaxed), "allocation_ownership");
    }
    if lifetime_on {
        for (i, s) in LIFETIMES.iter().enumerate() {
            tracing::info!(target:"scarlett_gpu::allocation_ownership",class=NAMES[i],
                allocated_bytes=s.allocated.load(Relaxed),released_bytes=s.released.load(Relaxed),
                peak_live_bytes=s.peak.load(Relaxed),created=s.created.load(Relaxed),destroyed=s.destroyed.load(Relaxed),
                rollbacks=s.rollback.load(Relaxed),max_age_ms=s.max_age_ms.load(Relaxed),
                age_bins=?s.age.each_ref().map(|n|n.load(Relaxed)),"allocation_lifetime");
        }
        let mut sites: Vec<_> = sites.into_iter().collect();
        sites.sort_unstable_by_key(|(_, s)| std::cmp::Reverse(s.0));
        for ((class, owner, line), (bytes, count, oldest_ms, aged_bytes)) in
            sites.into_iter().take(16)
        {
            tracing::info!(target:"scarlett_gpu::allocation_ownership",class=NAMES[class],owner,line,bytes,count,oldest_ms,aged_bytes,"allocation_live_site");
        }
    }
    if let Some((id, e)) = largest {
        tracing::info!(target:"scarlett_gpu::allocation_ownership", id, bytes=e.bytes,
            owner=e.owner,line=e.line,class=NAMES[e.class as usize],"largest_owned_buffer");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_timeline_completion_and_device_removed() {
        let t = begin_inner(Class::Shadow, 4096, "fence-test", 1)
            .unwrap()
            .commit();
        let id = t.id;
        let a = FenceKey {
            timeline: 1,
            value: 8,
            kind: 0,
        };
        let b = FenceKey {
            timeline: 2,
            value: 8,
            kind: 2,
        };
        assert!(record_fence(id, a));
        assert!(record_fence(id, b));
        assert!(!complete_fence(id, a, u64::MAX));
        assert!(!complete_fence(id, a, 7));
        assert!(complete_fence(id, a, 8));
        assert!(!complete_fence(id, a, 9));
        assert!(with(id, |r| r.flights[&id].contains_key(&b)));
        assert!(complete_fence(id, b, 8));
        assert!(!with(id, |r| r.flights.contains_key(&id)));
    }
    #[test]
    fn pending_rollback_and_unique_lifetime() {
        let p = begin_inner(Class::Shadow, 4096, "test", 1).unwrap();
        let id = p.id;
        assert!(!with(id, |r| r.entries[&id].committed));
        drop(p);
        assert!(!with(id, |r| r.entries.contains_key(&id)));
        let p = begin_inner(Class::Scratch, 8192, "test", 2).unwrap();
        let t = p.commit();
        assert_ne!(id, t.id);
        assert!(with(t.id, |r| r.entries[&t.id].committed));
        let id = t.id;
        drop(t);
        assert!(!with(id, |r| r.entries.contains_key(&id)));
    }
    #[test]
    fn com_resource_clone_retains_allocation_token() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        let host = crate::host::host().expect("D3D12 host required");
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: valid buffer description and output slot.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut resource,
                )
                .unwrap();
        }
        let resource = resource.unwrap();
        let pending = begin_inner(Class::Readback, 4096, "com-test", 1).unwrap();
        let id = pending.id;
        crate::lifetime_notice::watch_allocation(&resource, Some(pending));
        assert!(with(id, |r| r.entries[&id].committed));
        assert_eq!(crate::lifetime_notice::allocation_id(&resource), Some(id));
        let clone = resource.clone();
        drop(resource);
        assert!(with(id, |r| r.entries.contains_key(&id)));
        let fence: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
        let mut audit =
            crate::fence_ownership::Audit::begin_inner(&fence, 1, 0, [&clone; 1024], true);
        drop(clone);
        assert!(with(id, |r| r.entries.contains_key(&id)));
        assert!(with(id, |r| r.flights.contains_key(&id)));
        // CPU signal deliberately used only for the lifetime test, not
        // as a substitute for completion of real submitted GPU commands.
        unsafe {
            fence.Signal(1).unwrap();
        }
        audit.mark_signalled();
        audit.complete();
        assert!(!with(id, |r| r.entries.contains_key(&id)));
    }
    #[test]
    fn classifies_extracted_modules() {
        assert_eq!(
            class_for("src\\shadow\\registry.rs", Class::Other),
            Class::Shadow
        );
        assert_eq!(
            class_for("src/texture/ahead.rs", Class::Upload),
            Class::Texture
        );
        assert_eq!(class_for("src/host.rs", Class::Scratch), Class::Scratch);
    }
}
