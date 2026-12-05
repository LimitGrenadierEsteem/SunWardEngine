//! Opt-in private CPU detiling. Never writes the live staging buffer on a
//! worker. Only the normal, serialized detile path can consume a result.
use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{
    OnceLock, Weak,
    mpsc::{self, SyncSender},
};

const MAX_JOBS: usize = 8;
const MAX_TEXTURE: usize = 2 << 20;
const MAX_BYTES: u64 = 24 << 20;
static CREDIT: crate::memory_reservation::Budget = crate::memory_reservation::Budget::new();
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct AllocationIdentityToken {
    address: usize,
    serial: u64,
    allocation: Option<u64>,
}
impl AllocationIdentityToken {
    fn capture(s: &Staging) -> Self {
        Self {
            address: std::ptr::from_ref(s) as usize,
            serial: s.serial,
            allocation: crate::lifetime_notice::allocation_id(&s.buffer),
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ResourceContentGeneration {
    mapping: (u64, u64),
}
impl ResourceContentGeneration {
    fn capture() -> Self {
        Self {
            mapping: crate::watch::mapping_generation(),
        }
    }
    fn stable(self, now: Self) -> bool {
        self == now && self.mapping.0.is_multiple_of(2)
    }
}
#[derive(Clone, Copy, Debug)]
struct CopyRegion {
    offset: usize,
    row_bytes: usize,
    pitch: usize,
    height: usize,
    depth: usize,
    depth_pitch: usize,
}
impl CopyRegion {
    fn new(
        offset: usize,
        row_bytes: usize,
        pitch: usize,
        height: usize,
        depth: usize,
        footprint_rows: usize,
        total: usize,
    ) -> Option<Self> {
        if row_bytes == 0
            || height == 0
            || depth == 0
            || row_bytes > pitch
            || height > footprint_rows
        {
            return None;
        }
        let depth_pitch = pitch.checked_mul(footprint_rows)?;
        let end = offset
            .checked_add((depth - 1).checked_mul(depth_pitch)?)?
            .checked_add((height - 1).checked_mul(pitch)?)?
            .checked_add(row_bytes)?;
        if end > total {
            return None;
        }
        Some(Self {
            offset,
            row_bytes,
            pitch,
            height,
            depth,
            depth_pitch,
        })
    }
    fn rows(self) -> impl Iterator<Item = (usize, usize)> {
        (0..self.depth).flat_map(move |z| {
            (0..self.height).map(move |y| {
                (
                    self.offset + z * self.depth_pitch + y * self.pitch,
                    self.row_bytes,
                )
            })
        })
    }
}
struct PreparedTextureTicket {
    owner: Weak<Staging>,
    identity: AllocationIdentityToken,
    generation: ResourceContentGeneration,
    source: Vec<u8>,
    linear: Vec<u8>,
    regions: Vec<CopyRegion>,
    _credit: crate::memory_reservation::Lease<'static>,
}
struct Job {
    owner: Arc<Staging>,
    identity: AllocationIdentityToken,
    generation: ResourceContentGeneration,
    credit: crate::memory_reservation::Lease<'static>,
}
#[derive(Default)]
struct State {
    pending: Vec<AllocationIdentityToken>,
    ready: VecDeque<PreparedTextureTicket>,
}
static STATE: OnceLock<Mutex<State>> = OnceLock::new();
fn state() -> &'static Mutex<State> {
    STATE.get_or_init(Default::default)
}
static WORKER: OnceLock<Option<SyncSender<Job>>> = OnceLock::new();

/// Private, unpublished CPU tickets can be discarded under pressure.
/// Pending workers retain their own credits until they finish/decline.
pub(crate) fn trim_idle_pressure() -> u64 {
    let Some(state) = STATE.get() else {
        return 0;
    };
    let tickets = {
        let Ok(mut s) = state.try_lock() else {
            return 0;
        };
        std::mem::take(&mut s.ready)
    };
    let bytes = tickets
        .iter()
        .map(|t| (t.source.len() + t.linear.len()) as u64)
        .sum();
    drop(tickets);
    bytes
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_TEXTURE_PREPARED_TICKET").is_some_and(|v| v == "1")
    })
}
/// Admit private CPU work earlier, while the list is being recorded.
/// No ticket is authoritative until submit-time validation succeeds.
pub(crate) fn enqueue_at_recording(owner: &Arc<Staging>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_TEXTURE_PREPARED_EARLY").is_some_and(|v| v == "1")
        })
    {
        enqueue(owner);
    }
}

fn worker() -> Option<&'static SyncSender<Job>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Job>(MAX_JOBS);
            std::thread::Builder::new()
                .name("Sunward private texture preparation".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let identity = job.identity;
                        let ticket = if crate::residency::pressured() {
                            None
                        } else {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(job)))
                                .ok()
                                .flatten()
                        };
                        // Recheck pressure after the expensive work. Release private
                        // allocations and credits outside the state mutex.
                        let mut ticket = ticket;
                        let evicted = {
                            let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
                            s.pending.retain(|p| *p != identity);
                            if !crate::residency::pressured()
                                && let Some(ready) = ticket.take()
                            {
                                let evicted = if s.ready.len() >= MAX_JOBS {
                                    s.ready.pop_front()
                                } else {
                                    None
                                };
                                s.ready.push_back(ready);
                                COUNTS[1].fetch_add(1, Relaxed);
                                evicted
                            } else {
                                COUNTS[2].fetch_add(1, Relaxed);
                                None
                            }
                        };
                        drop(evicted);
                        drop(ticket);
                    }
                })
                .ok()?;
            Some(tx)
        })
        .as_ref()
}
/// Admission does not wait for a worker or for a busy cache. Only private
/// preparation is speculative; the existing submit dependency checks remain.
pub(crate) fn enqueue(owner: &Arc<Staging>) {
    if !enabled()
        || owner.on_demand
        || owner.read == 0
        || owner.read > MAX_TEXTURE
        || owner.bytes == 0
        || owner.bytes > MAX_TEXTURE as u64
        || owner.footprints.len() > 64
        || crate::residency::pressured()
    {
        return;
    }
    let generation = ResourceContentGeneration::capture();
    if !generation.stable(generation) {
        return;
    }
    let identity = AllocationIdentityToken::capture(owner);
    let Some(tx) = worker() else {
        return;
    };
    let Ok(mut s) = state().try_lock() else {
        return;
    };
    s.ready
        .retain(|t| t.owner.strong_count() != 0 && t.generation.stable(generation));
    if s.pending.contains(&identity) || s.ready.iter().any(|t| t.identity == identity) {
        return;
    }
    if s.pending.len() >= MAX_JOBS {
        COUNTS[3].fetch_add(1, Relaxed);
        return;
    }
    let bytes = owner.bytes + owner.read as u64;
    let budget = if crate::residency::limited_host_ram() {
        MAX_BYTES / 4
    } else {
        MAX_BYTES
    };
    let credit = loop {
        if let Some(credit) = CREDIT.reserve(bytes, budget) {
            break credit;
        }
        if s.ready.pop_front().is_none() {
            COUNTS[3].fetch_add(1, Relaxed);
            return;
        }
    };
    let job = Job {
        owner: owner.clone(),
        identity,
        generation,
        credit,
    };
    if tx.try_send(job).is_ok() {
        s.pending.push(identity);
        COUNTS[0].fetch_add(1, Relaxed);
    } else {
        COUNTS[3].fetch_add(1, Relaxed);
    }
}
fn prepare(job: Job) -> Option<PreparedTextureTicket> {
    let Job {
        owner,
        identity,
        generation,
        credit,
    } = job;
    if !generation.stable(ResourceContentGeneration::capture()) {
        return None;
    }
    let mut source = vec![0; owner.read];
    if !crate::host::read_into(owner.memory, &mut source) {
        return None;
    }
    let mut linear = vec![0; owner.bytes as usize];
    let mut regions = Vec::with_capacity(owner.footprints.len());
    for (i, (fp, &rows)) in owner.footprints.iter().zip(&owner.rows).enumerate() {
        let (mip, slice) = owner.part(i);
        let pitch = fp.Footprint.RowPitch as usize;
        let offset = usize::try_from(fp.Offset).ok()?;
        let m = owner.layout.mips.get(mip as usize)?;
        let row_bytes = (m.width as usize).checked_mul(owner.layout.desc.element_bytes as usize)?;
        regions.push(CopyRegion::new(
            offset,
            row_bytes,
            pitch,
            m.height as usize,
            m.depth as usize,
            rows as usize,
            linear.len(),
        )?);
        let len = pitch
            .checked_mul(rows as usize)?
            .checked_mul(fp.Footprint.Depth as usize)?
            .min(linear.len().checked_sub(offset)?);
        owner
            .layout
            .detile(
                &source,
                mip,
                slice,
                linear.get_mut(offset..offset.checked_add(len)?)?,
                pitch,
                pitch.checked_mul(rows as usize)?,
            )
            .ok()?;
    }
    if !generation.stable(ResourceContentGeneration::capture()) {
        return None;
    }
    Some(PreparedTextureTicket {
        owner: Arc::downgrade(&owner),
        identity,
        generation,
        source,
        linear,
        regions,
        _credit: credit,
    })
}
fn matches_source(
    expected: &[u8],
    current: &[u8],
    generation: ResourceContentGeneration,
    now: ResourceContentGeneration,
) -> bool {
    generation.stable(now) && expected == current
}
/// Called only where the legacy path would already write the live staging
/// allocation, with its normal Last lock and dependency checks in force.
/// A cache miss or any mismatch runs the original detile implementation.
pub(super) fn consume(owner: &Staging, tiled: &[u8]) -> bool {
    if !enabled() || owner.on_demand {
        return false;
    }
    let identity = AllocationIdentityToken::capture(owner);
    let ticket = {
        let Ok(mut s) = state().try_lock() else {
            return false;
        };
        let Some(i) = s.ready.iter().position(|t| t.identity == identity) else {
            COUNTS[4].fetch_add(1, Relaxed);
            return false;
        };
        s.ready.remove(i).expect("known ready ticket")
    };
    if commit_ticket(owner, tiled, &ticket) {
        COUNTS[6].fetch_add(1, Relaxed);
        true
    } else {
        COUNTS[5].fetch_add(1, Relaxed);
        false
    }
}
fn commit_ticket(owner: &Staging, tiled: &[u8], ticket: &PreparedTextureTicket) -> bool {
    let now = ResourceContentGeneration::capture();
    if ticket.identity != AllocationIdentityToken::capture(owner)
        || !std::ptr::eq(ticket.owner.as_ptr(), owner)
        || ticket.linear.len() as u64 != owner.bytes
        || !matches_source(&ticket.source, tiled, ticket.generation, now)
        || !now.stable(ResourceContentGeneration::capture())
    {
        return false;
    }
    // Every region was validated against the immutable layout before the
    // ticket became ready. Copy only texel bytes, preserving row padding.
    for region in &ticket.regions {
        for (offset, len) in region.rows() {
            // SAFETY: identical allocation and validated footprint; only
            // the normal serialized detile caller writes staging memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ticket.linear.as_ptr().add(offset),
                    owner.data.add(offset),
                    len,
                );
            }
        }
    }
    owner.dirty.store(true, Relaxed);
    true
}
pub(super) fn report() {
    if enabled() {
        let [queued, ready, rejected, budget, miss, stale, committed] =
            COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
        tracing::info!(target:"scarlett_gpu::texture_prepared", queued, ready, rejected, budget, miss, stale, committed,
            credit=?CREDIT.snapshot(), "private texture preparation");
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prepared_ticket_requires_exact_bytes_and_stable_epoch() {
        let g = ResourceContentGeneration { mapping: (2, 9) };
        assert!(matches_source(&[1, 2], &[1, 2], g, g));
        assert!(!matches_source(&[1, 2], &[1, 3], g, g));
        assert!(!matches_source(&[1, 2], &[1], g, g));
        assert!(!matches_source(
            &[1, 2],
            &[1, 2],
            g,
            ResourceContentGeneration { mapping: (2, 10) }
        ));
        let odd = ResourceContentGeneration { mapping: (3, 9) };
        assert!(!matches_source(&[1, 2], &[1, 2], odd, odd));
    }
    #[test]
    fn prepared_ticket_preserves_padding_and_rejects_invalid_spans() {
        let r = CopyRegion::new(4, 3, 8, 2, 2, 3, 40).unwrap();
        assert_eq!(
            r.rows().collect::<Vec<_>>(),
            vec![(4, 3), (12, 3), (28, 3), (36, 3)]
        );
        assert!(CopyRegion::new(4, 3, 8, 2, 2, 3, 38).is_none());
        assert!(CopyRegion::new(usize::MAX, 3, 8, 2, 2, 3, 40).is_none());
        assert!(CopyRegion::new(4, 9, 8, 2, 2, 3, 40).is_none());
    }
    #[test]
    #[ignore = "requires native D3D12 staging"]
    fn prepared_ticket_native_commit_and_stale_fallback() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let _host = crate::host::host().expect("native D3D12 device");
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                whole,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!at.is_null());
        for i in 0..whole {
            unsafe {
                at.add(i).write((i.wrapping_mul(17) ^ (i >> 8)) as u8);
            }
        }
        let resource = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(resource, 0);
        let copy = crate::resource::host_copy(resource).unwrap();
        let owner = staging(resource, &copy, 0).expect("native staging");
        assert!(!owner.on_demand);
        let identity = AllocationIdentityToken::capture(&owner);
        let generation = ResourceContentGeneration::capture();
        let credit = CREDIT
            .reserve(owner.read as u64 + owner.bytes, MAX_BYTES)
            .unwrap();
        let ticket = prepare(Job {
            owner: owner.clone(),
            identity,
            generation,
            credit,
        })
        .expect("private preparation");
        let source = ticket.source.clone();
        let _last = owner.last.lock().unwrap();
        unsafe {
            std::ptr::write_bytes(owner.data, 0x7e, owner.bytes as usize);
        }
        assert!(owner.detile(&source));
        let baseline =
            unsafe { std::slice::from_raw_parts(owner.data, owner.bytes as usize) }.to_vec();
        unsafe {
            std::ptr::write_bytes(owner.data, 0x7e, owner.bytes as usize);
        }
        assert!(commit_ticket(&owner, &source, &ticket));
        assert_eq!(
            unsafe { std::slice::from_raw_parts(owner.data, owner.bytes as usize) },
            baseline.as_slice()
        );
        let mut changed = source;
        changed[0] ^= 0xff;
        assert!(!commit_ticket(&owner, &changed, &ticket));
        assert_eq!(
            unsafe { std::slice::from_raw_parts(owner.data, owner.bytes as usize) },
            baseline.as_slice()
        );
    }
    #[test]
    fn prepared_ticket_allocation_incarnation_is_part_of_identity() {
        let a = AllocationIdentityToken {
            address: 32,
            serial: 1,
            allocation: Some(5),
        };
        assert_ne!(a, AllocationIdentityToken { serial: 2, ..a });
        assert_ne!(
            a,
            AllocationIdentityToken {
                allocation: Some(6),
                ..a
            }
        );
        assert_ne!(
            a,
            AllocationIdentityToken {
                allocation: None,
                ..a
            }
        );
    }
}
