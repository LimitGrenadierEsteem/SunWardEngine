//! Bounded diagnostic history. Never used to authorize reuse.
//! A GPU VA may name several generations over time; a match is not proof of cause.
use super::*;
use crate::allocation_registry::FenceKey;
use std::fmt::Write as _;

const RETIRED_LIMIT: usize = 4096;
const EVENT_LIMIT: usize = 16384;
const MATCH_LIMIT: usize = 8;
const EVENT_MATCH_LIMIT: usize = 8;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics")
            && (crate::host::dred_any()
                || std::env::var_os("SCARLETT_STAGING_ATTRIBUTION").is_some_and(|v| v == "1"))
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Retired {
    pub owner: RangeOwner,
    pub tick: u64,
}

pub(super) fn contains(base: u64, len: u64, va: u64) -> bool {
    base != 0
        && len != 0
        && base
            .checked_add(len)
            .is_some_and(|end| va >= base && va < end)
}

pub(super) fn retire(history: &mut VecDeque<Retired>, owner: RangeOwner, tick: u64) {
    if owner.gpu_va.is_none() {
        return;
    }
    if history.len() == RETIRED_LIMIT {
        history.pop_front();
    }
    history.push_back(Retired { owner, tick });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagingFencePhase {
    Retained,
    Signalled,
    Completed,
    Unresolved,
}

#[derive(Clone, Copy, Debug)]
struct Event {
    allocation: u64,
    key: FenceKey,
    phase: StagingFencePhase,
    observed: Option<u64>,
    tick: u64,
}

fn push_event(events: &mut VecDeque<Event>, event: Event) {
    if events.len() == EVENT_LIMIT {
        events.pop_front();
    }
    events.push_back(event);
}
static EVENTS: Mutex<VecDeque<Event>> = Mutex::new(VecDeque::new());
static RECORDED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

pub(super) fn event(
    allocation: u64,
    key: FenceKey,
    phase: StagingFencePhase,
    observed: Option<u64>,
) {
    if !enabled() || allocation == 0 {
        return;
    }
    // Optional tracing never stalls submission on the diagnostic lock.
    let Ok(mut events) = EVENTS.try_lock() else {
        DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    push_event(
        &mut events,
        Event {
            allocation,
            key,
            phase,
            observed,
            tick: now(),
        },
    );
    RECORDED.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn stats() -> [u64; 3] {
    [
        RECORDED.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed),
        RECORDED
            .load(Ordering::Relaxed)
            .saturating_sub(EVENT_LIMIT as u64),
    ]
}

fn append_owner(text: &mut String, label: &str, owner: &RangeOwner, tick: Option<u64>) {
    let p = owner.piece;
    let _ = write!(
        text,
        "; staging {label} allocation_id={} block={} block_generation={} offset={:#x} bytes={} gpu_va={:#x} state={:?} retired_ms={tick:?}",
        p.allocation,
        p.block,
        p.generation,
        p.start,
        p.len,
        owner.gpu_va.unwrap_or(0),
        owner.state
    );
}

fn append_events(text: &mut String, ids: &[u64], all_recent: bool) {
    let Ok(events) = EVENTS.try_lock() else {
        text.push_str("; staging fence history busy");
        return;
    };
    for event in events
        .iter()
        .rev()
        .filter(|e| all_recent || ids.contains(&e.allocation))
        .take(EVENT_MATCH_LIMIT)
    {
        let _ = write!(
            text,
            "; staging fence allocation_id={} timeline={:#x} kind={} target={} phase={:?} observed={:?} tick_ms={}",
            event.allocation,
            event.key.timeline,
            event.key.kind,
            event.key.value,
            event.phase,
            event.observed,
            event.tick
        );
    }
    let _ = write!(
        text,
        "; staging fence history recorded/dropped/evicted={:?}",
        stats()
    );
}

pub(super) fn owners_at<B: Clone>(pool: &Pool<B>, va: u64) -> (Vec<RangeOwner>, Vec<Retired>) {
    let active = pool
        .ownership
        .iter()
        .flat_map(|m| m.values())
        .filter(|o| o.gpu_va.is_some_and(|base| contains(base, o.piece.len, va)))
        .take(MATCH_LIMIT)
        .copied()
        .collect();
    let retired = pool
        .retired
        .iter()
        .rev()
        .filter(|r| {
            r.owner
                .gpu_va
                .is_some_and(|base| contains(base, r.owner.piece.len, va))
        })
        .take(MATCH_LIMIT)
        .copied()
        .collect();
    (active, retired)
}

// Checked only at diagnostic telemetry cadence, not on allocation.
pub(super) fn validate(pool: &Pool<Upload>) -> [u64; 6] {
    let Some(owners) = &pool.ownership else {
        return [0; 6];
    };
    let (mut bound, mut owned, mut queued, mut queued_count, mut invalid) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    for (&id, o) in owners {
        let p = o.piece;
        owned = owned.saturating_add(p.len);
        if o.state != ReturnState::Held {
            queued = queued.saturating_add(p.len);
            queued_count += 1;
        }
        if o.gpu_va.is_some() {
            bound += 1;
        }
        let valid = id == p.allocation
            && pool
                .blocks
                .get(p.block)
                .and_then(Option::as_ref)
                .is_some_and(|b| {
                    b.generation == p.generation
                        && b.free.can_give(p.start, p.len, b.capacity)
                        && b.memory.3 != 0
                        && b.memory.3.checked_add(p.start) == o.gpu_va
                });
        if !valid {
            invalid += 1;
        }
    }
    let free: u64 = pool.blocks.iter().flatten().map(|b| b.free.bytes()).sum();
    let timed: u64 = pool.resting.iter().map(|(_, _, p)| p.len).sum();
    let cooling = timed.saturating_add(pool.fenced.bytes());
    let mask = (u64::from(pool.capacity().checked_sub(free) != Some(owned)))
        | (u64::from(queued_count != pool.ownership_queued) << 1)
        | (u64::from(queued != cooling) << 2)
        | (u64::from(invalid != 0) << 3);
    [owners.len() as u64, bound, owned, queued, invalid, mask]
}

pub(super) fn fault_context(va: Option<u64>) -> String {
    if !enabled() {
        return String::new();
    }
    let mut text = String::new();
    let mut ids = Vec::new();
    if let Some(va) = va {
        // Device removal can be reported while an allocator lock is held.
        // Never block here, and never query the driver for VA.
        match STAGING.try_lock() {
            Ok(pool) => {
                let (active, retired) = owners_at(&pool, va);
                let block = pool.blocks.iter().enumerate().find_map(|(i, b)| {
                    let b = b.as_ref()?;
                    contains(b.memory.3, b.capacity, va).then_some((
                        i,
                        b.generation,
                        b.memory.3,
                        b.capacity,
                    ))
                });
                drop(pool);
                if let Some((i, generation, base, bytes)) = block {
                    let _ = write!(
                        text,
                        "; staging live block={i} generation={generation} base={base:#x} bytes={bytes}"
                    );
                }
                for owner in active {
                    ids.push(owner.piece.allocation);
                    append_owner(&mut text, "active", &owner, None);
                }
                for r in retired {
                    ids.push(r.owner.piece.allocation);
                    append_owner(&mut text, "retired candidate", &r.owner, Some(r.tick));
                }
                if ids.is_empty() {
                    text.push_str("; staging VA has no tracked allocation match");
                }
                text.push_str(
                    "; staging address attribution is historical, not proof of fault cause",
                );
            }
            Err(_) => text.push_str("; staging VA registry busy"),
        }
    } else {
        text.push_str("; staging fault VA unavailable; recent fence events are context only");
    }
    append_events(&mut text, &ids, va.is_none());
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn address_history_distinguishes_active_and_retired_generations() {
        let mut p = Pool::new(8);
        let (old, _, _) = p.take(512, 512, 0, || Some(1u64)).unwrap();
        assert!(p.bind_gpu_va(old, 0x10000));
        assert!(p.give_fenced(old, 42));
        assert!(!p.reclaim_fenced(41));
        let (live, retired) = owners_at(&p, 0x10000);
        assert_eq!(live[0].state, ReturnState::Fenced);
        assert!(retired.is_empty());
        assert!(p.reclaim_fenced(42));
        let (next, _, _) = p.take(512, 512, 0, || Some(1u64)).unwrap();
        assert_eq!((next.block, next.start), (old.block, old.start));
        assert!(p.bind_gpu_va(next, 0x10000));
        let (live, retired) = owners_at(&p, 0x101ff);
        assert_eq!(live[0].piece, next);
        assert_eq!(retired[0].owner.piece, old);
        assert_eq!(retired[0].owner.state, ReturnState::Fenced);
        assert!(owners_at(&p, 0x10200).0.is_empty());
        assert!(owners_at(&p, 0x10200).1.is_empty());
        assert!(!contains(u64::MAX - 1, 4, u64::MAX));
        assert!(!p.bind_gpu_va(old, 0x10000));
        assert!(!p.bind_gpu_va(next, 0x20000));
    }
    #[test]
    #[ignore = "fresh D3D12 process with SCARLETT_STAGING_ATTRIBUTION=1"]
    fn native_staging_va_and_retired_history() {
        assert!(enabled());
        assert!(crate::host::made_host().is_none());
        let host = crate::host::host().expect("D3D12 device");
        let (piece, buffer, offset, _) = super::super::staging(host, 512)
            .unwrap()
            .expect("pooled upload");
        let va = unsafe { buffer.GetGPUVirtualAddress() }
            .checked_add(offset)
            .unwrap();
        let id = piece.allocation_id();
        let active = fault_context(Some(va));
        assert!(
            active.contains(&format!("staging active allocation_id={id} ")),
            "{active}"
        );
        assert_eq!(super::super::staging_ownership_validation()[5], 0);
        {
            let _guard = lock(&STAGING);
            assert!(fault_context(Some(va)).contains("staging VA registry busy"));
        }
        drop(buffer);
        drop(piece); // No GPU operation has named this range.
        assert!(fault_context(Some(va)).contains("state=Timed"));
        std::thread::sleep(std::time::Duration::from_millis(REST + 20));
        lock(&STAGING).reclaim_ranges(now());
        let retired = fault_context(Some(va));
        assert!(
            retired.contains(&format!("staging retired candidate allocation_id={id} ")),
            "{retired}"
        );
        assert!(!retired.contains(&format!("staging active allocation_id={id} ")));
        assert_eq!(super::super::staging_ownership_validation()[5], 0);
        assert!(fault_context(None).contains("fault VA unavailable"));
        println!("staging retired attribution: {retired}");
    }

    #[test]
    fn bounded_histories_evict_oldest_without_retaining_resources() {
        let mut events = VecDeque::new();
        let key = FenceKey {
            timeline: 1,
            value: 2,
            kind: 0,
        };
        for id in 0..EVENT_LIMIT as u64 + 1 {
            push_event(
                &mut events,
                Event {
                    allocation: id,
                    key,
                    phase: StagingFencePhase::Retained,
                    observed: None,
                    tick: 0,
                },
            );
        }
        assert_eq!(events.len(), EVENT_LIMIT);
        assert_eq!(events.front().unwrap().allocation, 1);
        let mut retired = VecDeque::new();
        for id in 0..RETIRED_LIMIT as u64 + 1 {
            let piece = Piece {
                block: 0,
                generation: 1,
                allocation: id,
                start: 0,
                len: 512,
            };
            retire(
                &mut retired,
                RangeOwner {
                    piece,
                    state: ReturnState::Fenced,
                    gpu_va: Some(0x10000),
                },
                id,
            );
        }
        assert_eq!(retired.len(), RETIRED_LIMIT);
        assert_eq!(retired.front().unwrap().owner.piece.allocation, 1);
    }
}
