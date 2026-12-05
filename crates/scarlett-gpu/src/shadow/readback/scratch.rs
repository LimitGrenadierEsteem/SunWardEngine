//! Reuse per-thread readback merge buffers; nested calls stay independent.
use std::cell::RefCell;

#[derive(Default)]
pub(super) struct BackScratch {
    pub(super) title: Vec<u8>,
    pub(super) mask: Vec<u8>,
    pub(super) was: Vec<u8>,
}
thread_local! {
    static BACK:RefCell<BackScratch>=RefCell::new(BackScratch::default());
}
pub(super) fn with_back<R>(work: impl FnOnce(&mut BackScratch) -> R) -> R {
    BACK.with(|slot| {
        let Ok(mut held) = slot.try_borrow_mut() else {
            return work(&mut BackScratch::default());
        };
        let result = work(&mut held);
        let BackScratch { title, mask, was } = &mut *held;
        for v in [title, mask, was] {
            v.clear();
            if v.capacity() > 2 * super::PIECE {
                *v = Vec::new();
            }
        }
        result
    })
}

#[cfg(test)]
#[test]
fn merge_scratch_is_reused_and_nested_calls_do_not_alias() {
    let ptr = with_back(|s| {
        s.title.resize(65536, 7);
        let ptr = s.title.as_ptr() as usize;
        with_back(|t| {
            t.title.resize(65536, 9);
            assert_ne!(t.title.as_ptr() as usize, ptr);
        });
        assert!(s.title.iter().all(|&b| b == 7));
        s.was.reserve(262144);
        ptr
    });
    with_back(|s| {
        assert_eq!(s.title.as_ptr() as usize, ptr);
        assert!(s.title.is_empty());
        assert_eq!(s.was.capacity(), 0);
    });
}
