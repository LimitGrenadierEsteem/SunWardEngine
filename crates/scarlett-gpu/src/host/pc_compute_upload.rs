//! A bounded native COMPUTE queue for the host's own upload/hash prelude.
//! The existing DIRECT issue gate orders both directions. No arbitrary
//! guest list, placed heap, unknown alias, or mutable upload is rerouted.
use super::*;
use std::sync::atomic::AtomicU64;

static ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REUSED: AtomicU64 = AtomicU64::new(0);
static RETIRED: AtomicU64 = AtomicU64::new(0);
const MAX_IN_FLIGHT: usize = 4;
const MIN_BYTES: u64 = 64 << 10;

pub(crate) fn enable() {
    ENABLED.store(true, Ordering::Release);
}
fn selected(bytes: u64) -> bool {
    if !ENABLED.load(Ordering::Acquire) || pc_queue_order::selected() != Some(true) {
        return false;
    }
    // Small uploads stay on DIRECT unless explicitly requested for testing.
    match std::env::var("SCARLETT_PC_COMPUTE_UPLOAD").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => bytes >= MIN_BYTES,
    }
}
pub(super) fn stats() -> [u64; 4] {
    [SUBMISSIONS.load(Ordering::Relaxed),BYTES.load(Ordering::Relaxed),
     REUSED.load(Ordering::Relaxed),RETIRED.load(Ordering::Relaxed)]
}
pub(super) fn eligible(
    dirty: &[(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)],
    own: Option<&send::Own>,
) -> bool {
    let Some(own) = own else { return false; };
    let bytes = dirty.iter().flat_map(|(_,r)| r)
        .fold(0u64, |sum,&(a,b)| sum.saturating_add(b.saturating_sub(a) as u64));
    if !selected(bytes) || upcheck::on() || !pc_queue_order::buffer_heap(own.buffer(),D3D12_HEAP_TYPE_UPLOAD) {
        return false;
    }
    dirty.iter().all(|(shadow,ranges)| {
        shadow.carded() && pc_queue_order::device_local_buffer(&shadow.buffer)
            && shadow.card_sides().is_some_and(|(_,before,size)| {
                ranges.iter().all(|&(a,b)| a<b && (b as u64)<=size)
                    && before.is_none_or(pc_queue_order::device_local_buffer)
            })
    })
}

pub(super) struct ComputeUpload {
    queue: ID3D12CommandQueue,
    handoff: pc_queue_order::Handoff,
    fence: ID3D12Fence,
    last: u64,
    idle: Vec<Prelude>,
    pending: std::collections::HashMap<usize,(u64,crate::fence_ownership::Audit)>,
}
impl ComputeUpload {
    pub(super) fn new(host: &Host) -> windows::core::Result<Self> {
        unsafe {
            Ok(Self {
                queue:host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type:D3D12_COMMAND_LIST_TYPE_COMPUTE,..Default::default()
                })?,
                handoff:pc_queue_order::Handoff::new(&host.device)?,
                fence:host.device.CreateFence(0,D3D12_FENCE_FLAG_NONE)?,
                last:0,idle:Vec::new(),pending:std::collections::HashMap::new(),
            })
        }
    }
    pub(super) fn take(&mut self,host:&Host)->Option<Prelude> {
        if self.pending.len()>=MAX_IN_FLIGHT {return None;}
        if let Some(pair)=self.idle.pop() {
            REUSED.fetch_add(1,Ordering::Relaxed);
            return Some(pair);
        }
        unsafe {
            let allocator:ID3D12CommandAllocator=host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).ok()?;
            let list:ID3D12GraphicsCommandList=host.device.CreateCommandList(
                0,D3D12_COMMAND_LIST_TYPE_COMPUTE,&allocator,None).ok()?;
            list.Close().ok()?;
            Some((allocator,list))
        }
    }
    /// SAFETY: the pair contains our closed COMPUTE list, all operands are
    /// retained by the CardPlan through the covering DIRECT submission.
    /// No CPU fence wait is introduced. All work uses the existing
    /// buffer-state/transition contract and a separate native fence.
    pub(super) unsafe fn submit<'a>(
        &mut self,host:&Host,pair:&Prelude,bytes:u64,
        resources:impl IntoIterator<Item=&'a ID3D12Resource>,
    )->windows::core::Result<()> {
        let value=self.last.checked_add(1).filter(|v|*v!=u64::MAX)
            .unwrap_or_else(||fail(format_args!("PC compute upload fence exhausted")));
        let id=pair.0.as_raw() as usize;
        assert!(!self.pending.contains_key(&id),"compute allocator still owned");
        let lists=[Some(pair.1.cast::<ID3D12CommandList>()?)];
        let mut audit=crate::fence_ownership::Audit::begin(&self.fence,value,1,resources);
        {
            let gate=pc_queue_order::lock_direct();
            // The producer marker waits for all prior DIRECT work; the
            // subsequent DIRECT list and its fence cannot run before this.
            unsafe {self.handoff.enqueue(&gate,&host.queue,&self.queue,&self.fence,value,&lists)?;}
        }
        audit.mark_signalled();
        self.pending.insert(id,(value,audit));
        self.last=value;
        let n=SUBMISSIONS.fetch_add(1,Ordering::Relaxed)+1;
        BYTES.fetch_add(bytes,Ordering::Relaxed);
        if n==1 || n.is_multiple_of(1024) {
            tracing::info!(submissions=n,bytes=BYTES.load(Ordering::Relaxed),
                "PC native COMPUTE owned uploads");
        }
        Ok(())
    }
    /// Called only when the covering main submission has completed.
    /// Verify the actual compute fence again before returning the allocator
    /// or its CPU upload owner. A removed device is not completion.
    pub(super) fn retire(&mut self,host:&Host,pair:Prelude) {
        let id=pair.0.as_raw() as usize;
        let Some((target,audit))=self.pending.remove(&id) else {
            fail(format_args!("untracked PC compute upload allocator"));
        };
        let observed=unsafe {self.fence.GetCompletedValue()};
        if !crate::fence_completion::reached(observed,target) || observed>self.last
            || unsafe {host.device.GetDeviceRemovedReason()}.is_err() {
            fail(format_args!("PC compute upload incomplete: {observed}/{target}"));
        }
        audit.complete();
        RETIRED.fetch_add(1,Ordering::Relaxed);
        self.idle.push(pair);
    }
}

#[cfg(feature="diagnostics")]
pub(crate) fn production_probe(host: &Host) -> Result<(),String> {
    transfer_rounds(host,true,true)
}

#[cfg(feature="diagnostics")]
pub(in crate::host) fn transfer_rounds(host:&Host,ordered:bool,compute_expected:bool)->Result<(),String> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const LEN: usize = 2 << 20;
    const RESOURCE: usize = 0x5ca7_2026;
    if let Some(adapter) = host.adapter.as_ref() {
        let desc = unsafe { adapter.GetDesc() }.expect("adapter");
        eprintln!(
            "CARD_TRANSFER_ADAPTER: {}",
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0')
        );
    }
    if ordered {
        assert!(relay() && relay_exact(), "relay stage 2");
        assert_eq!(
            crate::device::enable_pc_queue_profile(),
            windows::Win32::Foundation::S_OK.0
        );
        assert_eq!(pc_queue_order::selected(), Some(true), "discrete adapter");
        assert!(relay_copy());
    } else {
        assert!(!relay());
    }
    assert!(crate::shadow::cards() && send::own());
    let initial_handoffs = pc_queue_order::handoffs();
    let initial_compute=stats();
    // A real write-watched title allocation. The test owns it until all
    // lists and the registered shadow have been released.
    struct Title(usize);
    impl Drop for Title {
        fn drop(&mut self) {
            crate::shadow::unregister(RESOURCE, self.0 as u64);
            unsafe {
                VirtualFree(self.0 as *mut _, 0, MEM_RELEASE);
            }
        }
    }
    let base = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            LEN,
            MEM_RESERVE | MEM_COMMIT | 0x20_0000,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(base, 0);
    let allocation = Title(base);
    let title = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, LEN) };
    for (i, b) in title.iter_mut().enumerate() {
        *b = (i * 31 + i / 251) as u8;
    }
    let mut expected = title.to_vec();
    crate::shadow::register(RESOURCE, base as u64, LEN as u64);
    let shadow = crate::shadow::find(base as u64, LEN as u64).expect("registered shadow");
    assert!(shadow.carded(), "test needs a device-local copy");
    assert!(!shadow.card_has_before(), "new shadow");
    shadow.keep_stores();
    let mut identity = 0usize;
    for round in 0..3 {
        if round != 0 {
            // Two changed dwords in one piece and a bulk run in another.
            for off in [4096, 4132] {
                title[off..off + 4].fill(0x71 + round);
                expected[off..off + 4].fill(0x71 + round);
            }
            title[128 * 1024..128 * 1024 + 1024].fill(0x51 + round);
            expected[128 * 1024..128 * 1024 + 1024].fill(0x51 + round);
        }
        let prior = crate::atomic_stats::read(&send::STATS);
        let passes = crate::atomic_stats::read(&CARD_PASSES);
        let list = host.new_list().expect("recording");
        let (upload, up) = host.upload_buffer(4096).expect("upload");
        let (seen, out) = host.shared_buffer(LEN as u64).expect("test readback");
        let a = 8192usize;
        let b = 4 * (64 << 10) + 128;
        let value = 0xb0 + round;
        unsafe {
            std::ptr::write_bytes(up, value, 128);
        }
        shadow.refresh(&list, base as u64, LEN as u64);
        // Separate ranges of the same shadow exercise reuse of the two
        // hash root bindings, without joining undeclared bytes.
        let writes = if ordered {
            vec![a, a + 128, b, b + 192]
        } else {
            (0..10).map(|i| a + i * (64 << 10)).collect::<Vec<_>>()
        };
        for at in writes.iter().copied() {
            shadow.gpu_writes(&list, (base + at) as u64, 64);
            unsafe {
                list.list
                    .CopyBufferRegion(&shadow.buffer, at as u64, &upload, 0, 64);
            }
            expected[at..at + 64].fill(value);
        }
        unsafe {
            list.list.ResourceBarrier(&[transition(
                &shadow.buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list
                .CopyBufferRegion(&seen, 0, &shadow.buffer, 0, LEN as u64);
            list.list.ResourceBarrier(&[transition(
                &shadow.buffer,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
        list.close();
        if ordered {
            host.execute_own(&list);
        } else {
            host.execute(&[&list]);
        }
        settle_now(WHY_SYNC);
        unsafe { host.device.GetDeviceRemovedReason() }.expect("device alive");
        let (_, hash, _) = shadow.card_sides().expect("card sides");
        let raw = hash.expect("initialized hash backing").as_raw() as usize;
        if round == 0 {
            identity = raw;
        } else {
            assert_eq!(raw, identity);
        }
        let gpu = unsafe { std::slice::from_raw_parts(out, LEN) };
        assert!(gpu == expected, "GPU bytes, round {round}");
        assert!(title == expected, "landed title bytes, round {round}");
        let after = crate::atomic_stats::read(&send::STATS);
        let after_passes = crate::atomic_stats::read(&CARD_PASSES);
        assert!(
            after_passes[2] >= passes[2] + writes.len() as u64,
            "every declaration compared"
        );
        if round != 0 {
            assert!(after[0] > prior[0], "bulk bytes uploaded");
            assert!(after[2] > prior[2], "scatter words uploaded");
        }
        eprintln!(
            "CARD_TRANSFER_ROUND: {round} bulk_bytes={} scatter_words={} rehash_passes={} compare_passes={} exact=true",
            after[0] - prior[0],
            after[2] - prior[2],
            after_passes[0] - passes[0],
            after_passes[2] - passes[2]
        );
    }
    if ordered {
        let handoffs = pc_queue_order::handoffs() - initial_handoffs;
        assert!(handoffs >= 3, "actual ordered COPY path used");
        println!("ORDERED_RELAY_PASS handoffs={handoffs} same_piece_fragments=true");
    }
    let after=stats();
    let delta=std::array::from_fn::<_,4,_>(|i|after[i]-initial_compute[i]);
    if compute_expected {
        assert!(delta[0]>=3 && delta[3]==delta[0] && delta[2]>=1,
            "actual COMPUTE uploads and retired/reused slots required: {delta:?}");
    }
    drop(shadow);
    drop(allocation);
    if compute_expected {
        println!("PC_COMPUTE_UPLOAD_PROBE PASS submissions={} bytes={} reused={} retired={} rounds=3 exact=true",
            delta[0],delta[1],delta[2],delta[3]);
    }
    eprintln!(
        "CARD_TRANSFER_PASS: rounds=3 stable_hash=true gpu_readback=true title_readback=true scatter=true bulk=true"
    );
    Ok(())
}
