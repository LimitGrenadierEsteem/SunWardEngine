//! Bounded observation of writes to section-backed physical byte ranges.
//! Not a completeness proof: a write fault opens a block, and subsequent
//! stores can bypass this observer. No copy-elision decisions may use it.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

const PAGE: u64 = 4096;
const MAX_PAGES: usize = 65536;
const MAX_EVENT_PAGES: u64 = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct PageKey {
    incarnation: u64,
    index: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Source {
    CpuFault,
    CpuBeside,
    Storage,
    GpuLanding,
    GpuBeside,
    RuntimeWrite,
}

#[derive(Clone, Copy, Debug)]
struct Stamp {
    generation: u64,
    source: Source,
}

#[derive(Default)]
struct Registry {
    pages: HashMap<PageKey, Stamp>,
    generation: u64,
}

impl Registry {
    fn record(&mut self, incarnation: u64, offset: u64, len: usize, source: Source) -> bool {
        if incarnation == 0 || len == 0 {
            return false;
        }
        let Some(end) = offset.checked_add(len as u64) else {
            return false;
        };
        let (first, last) = (offset / PAGE, (end - 1) / PAGE);
        let count = last - first + 1;
        if count > MAX_EVENT_PAGES {
            return false;
        }
        let new = (first..=last)
            .filter(|&index| !self.pages.contains_key(&PageKey { incarnation, index }))
            .count();
        if self.pages.len() + new > MAX_PAGES || self.pages.try_reserve(new).is_err() {
            return false;
        }
        let Some(generation) = self.generation.checked_add(1) else {
            return false;
        };
        self.generation = generation;
        for index in first..=last {
            self.pages
                .insert(PageKey { incarnation, index }, Stamp { generation, source });
        }
        true
    }
}

static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_PHYSICAL_DIRTY_OBSERVE").is_some_and(|v| v == "1")
    })
}

pub(super) fn note(at: usize, len: usize, source: Source) {
    if !enabled() || len == 0 {
        return;
    }
    COUNTS[source as usize].fetch_add(1, Relaxed);
    let epoch = super::mapping_generation();
    let Some((incarnation, offset)) = crate::inplace::physical_identity_now(at, len) else {
        COUNTS[6].fetch_add(1, Relaxed);
        return;
    };
    // Never block a fault handler on the observer lock.
    let Ok(mut r) = REGISTRY
        .get_or_init(|| Mutex::new(Registry::default()))
        .try_lock()
    else {
        COUNTS[7].fetch_add(1, Relaxed);
        return;
    };
    if epoch != super::mapping_generation()
        || epoch.0 & 1 != 0
        || !r.record(incarnation, offset, len, source)
    {
        COUNTS[7].fetch_add(1, Relaxed);
    }
}

/// Called while the source retains its actual section allocation.
pub(super) fn note_storage(section: usize, offset: u64, len: usize) {
    if !enabled() || len == 0 {
        return;
    }
    COUNTS[Source::Storage as usize].fetch_add(1, Relaxed);
    let Some(incarnation) = crate::inplace::physical_section_now(section, offset, len) else {
        COUNTS[6].fetch_add(1, Relaxed);
        return;
    };
    let Ok(mut r) = REGISTRY
        .get_or_init(|| Mutex::new(Registry::default()))
        .try_lock()
    else {
        COUNTS[7].fetch_add(1, Relaxed);
        return;
    };
    if !r.record(incarnation, offset, len, Source::Storage) {
        COUNTS[7].fetch_add(1, Relaxed);
    }
}

pub(crate) fn line() {
    if !enabled() {
        return;
    }
    let counts = COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    let state = REGISTRY
        .get()
        .and_then(|r| r.try_lock().ok())
        .map(|r| (r.pages.len(), r.generation));
    tracing::info!(target:"scarlett_gpu::physical_dirty", cpu_fault=counts[0], cpu_beside=counts[1],
        storage=counts[2], gpu_landing=counts[3], gpu_beside=counts[4], runtime_write=counts[5],
        unresolved=counts[6], rejected=counts[7], registry=?state, complete=false,
        "physical dirty observations");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_and_incarnation_are_distinct() {
        let mut r = Registry::default();
        assert!(r.record(1, 4095, 2, Source::Storage));
        assert_eq!(r.pages.len(), 2);
        assert!(r.record(1, 4096, 1, Source::GpuBeside));
        assert_eq!(
            r.pages[&PageKey {
                incarnation: 1,
                index: 0
            }]
                .generation,
            1
        );
        let last = r.pages[&PageKey {
            incarnation: 1,
            index: 1,
        }];
        assert_eq!(last.generation, 2);
        assert!(matches!(last.source, Source::GpuBeside));
        assert!(r.record(2, 4096, 1, Source::CpuFault));
        assert_eq!(r.pages.len(), 3);
        assert_eq!(
            r.pages[&PageKey {
                incarnation: 1,
                index: 1
            }]
                .generation,
            2
        );
        assert!(!r.record(1, u64::MAX, 2, Source::Storage));
        assert!(!r.record(
            1,
            0,
            (MAX_EVENT_PAGES + 1) as usize * PAGE as usize,
            Source::Storage
        ));
        assert_eq!(r.generation, 3);
    }
}
