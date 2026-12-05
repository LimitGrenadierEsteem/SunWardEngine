//! Immutable journal publication and thread-local snapshot validation.
use super::super::journal::Ahead;
use super::{ShardedPages, enabled};
use std::{
    cell::RefCell,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering::SeqCst},
    },
};

pub(in crate::watch) struct Snapshot {
    pub(in crate::watch) pages: ShardedPages,
    pub(in crate::watch) ahead: Ahead,
    pub(in crate::watch) asking: u64,
}
pub(super) struct Publication {
    pub(super) revision: AtomicU64,
    pub(super) current: RwLock<Option<Arc<Snapshot>>>,
}
impl Publication {
    pub(super) const fn new() -> Self {
        Self {
            revision: AtomicU64::new(0),
            current: RwLock::new(None),
        }
    }
    pub(super) fn begin(&self) {
        self.revision.fetch_add(1, SeqCst);
    }
    pub(super) fn finish(&self, value: Option<Snapshot>) {
        let next = value.map(Arc::new);
        let retired = {
            let mut current = self.current.write().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *current, next)
        };
        self.revision.fetch_add(1, SeqCst);
        // Old COW history is destroyed outside the publication lock.
        drop(retired);
    }
    pub(super) fn valid(&self, epoch: u64) -> bool {
        epoch & 1 == 0 && self.revision.load(SeqCst) == epoch
    }
}
static PUBLISHED: Publication = Publication::new();
thread_local! {
    static CACHE: RefCell<(u64,Option<Arc<Snapshot>>)> = const { RefCell::new((u64::MAX,None)) };
}
pub(in crate::watch) fn begin() {
    PUBLISHED.begin();
}
pub(in crate::watch) fn finish(value: Option<Snapshot>) {
    PUBLISHED.finish(value);
}
/// Cache only immutable data; an odd or changed revision always falls back.
/// Mapping changes are checked even when the legacy mapping switch is off.
pub(in crate::watch) fn with_snapshot<R>(
    mut f: impl FnMut(&Snapshot, (u64, u64)) -> Option<R>,
) -> Option<R> {
    if !enabled() {
        return None;
    }
    let epoch = PUBLISHED.revision.load(SeqCst);
    let mapping = super::super::mapping_generation();
    if epoch & 1 != 0 || mapping.0 & 1 != 0 {
        return None;
    }
    CACHE.with(|cache| {
        let mut cache = cache.try_borrow_mut().ok()?;
        if cache.0 != epoch {
            let current = PUBLISHED.current.try_read().ok()?;
            *cache = (epoch, current.clone());
        }
        let result = f(cache.1.as_deref()?, mapping)?;
        (PUBLISHED.valid(epoch) && mapping == super::super::mapping_generation()).then_some(result)
    })
}
