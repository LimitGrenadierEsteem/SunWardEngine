//! Bounded per-worker scratch, with independent fallbacks for nested refreshes.
use std::cell::RefCell;

#[derive(Default)]
pub(super) struct PlanScratch {
    pub(super) runs: Vec<(usize, usize, bool)>,
    pub(super) again_at: Vec<(usize, u64)>,
    pub(super) masks: Vec<u16>,
    pub(super) filtered: Vec<(usize, usize, bool)>,
    pub(super) parallel: Vec<(usize, usize, bool)>,
}
thread_local! {
    static PLAN:RefCell<PlanScratch>=RefCell::new(PlanScratch::default());
}
fn trim<T>(v: &mut Vec<T>, limit: usize) {
    v.clear();
    if v.capacity() > limit {
        *v = Vec::new();
    }
}
pub(super) fn with_plan<R>(work: impl FnOnce(&mut PlanScratch) -> R) -> R {
    PLAN.with(|slot| {
        let Ok(mut held) = slot.try_borrow_mut() else {
            return work(&mut PlanScratch::default());
        };
        let result = work(&mut held);
        trim(&mut held.runs, 8192);
        trim(&mut held.again_at, 8192);
        trim(&mut held.masks, 16384);
        trim(&mut held.filtered, 8192);
        trim(&mut held.parallel, 8192);
        result
    })
}

#[derive(Default)]
pub(super) struct CopyScratch {
    pub(super) title: Vec<u8>,
    pub(super) words: Vec<(usize, usize)>,
}
thread_local! {
    static COPY:RefCell<CopyScratch>=RefCell::new(CopyScratch::default());
}
pub(super) fn with_copy<R>(work: impl FnOnce(&mut CopyScratch) -> R) -> R {
    COPY.with(|slot| {
        let Ok(mut held) = slot.try_borrow_mut() else {
            return work(&mut CopyScratch::default());
        };
        let result = work(&mut held);
        trim(&mut held.words, 8192);
        result
    })
}
#[cfg(test)]
#[test]
fn nested_copy_scratch_is_independent() {
    with_copy(|s| {
        s.title.resize(65536, 1);
        s.words.push((0, 4));
        with_copy(|t| assert!(t.words.is_empty()));
        assert_eq!(s.words, [(0, 4)]);
    });
    with_copy(|s| assert!(s.words.is_empty() && s.title.capacity() >= 65536));
}

#[cfg(test)]
#[test]
fn nested_plans_do_not_alias_and_oversized_storage_is_released() {
    with_plan(|s| {
        s.runs.push((1, 2, true));
        let addr = s.runs.as_ptr();
        with_plan(|t| {
            t.runs.push((9, 10, false));
            assert_ne!(t.runs.as_ptr(), addr);
        });
        assert_eq!(s.runs, [(1, 2, true)]);
    });
    with_plan(|s| {
        assert!(s.runs.is_empty());
        assert!(s.runs.capacity() > 0);
        s.parallel.reserve(16385);
    });
    with_plan(|s| assert_eq!(s.parallel.capacity(), 0));
}
