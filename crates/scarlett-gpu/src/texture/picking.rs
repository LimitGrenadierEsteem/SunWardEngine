//! Scoped, nestable hint for texture uploads selected by heap index.
use std::cell::Cell;

thread_local! {
    /// Mapped bytes found during the current upload (MAX: not queried).
    pub(crate) static PICKING:Cell<Option<u64>>=const{Cell::new(None)};
}

/// Keep an outer hint intact across nested staging and restore on unwind.
#[inline]
pub(crate) fn with_picking<R>(there: u64, work: impl FnOnce() -> R) -> R {
    struct Restore<'a>(&'a Cell<Option<u64>>, Option<u64>);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    PICKING.with(|cell| {
        let _restore = Restore(cell, cell.replace(Some(there)));
        work()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_and_unwound_picking_restores_the_original_hint() {
        assert_eq!(PICKING.get(), None);
        with_picking(17, || {
            assert_eq!(PICKING.get(), Some(17));
            let x = with_picking(42, || PICKING.get());
            assert_eq!(x, Some(42));
            assert_eq!(PICKING.get(), Some(17));
            let err = std::panic::catch_unwind(|| with_picking(99, || panic!("test unwind")));
            assert!(err.is_err());
            assert_eq!(PICKING.get(), Some(17));
        });
        assert_eq!(PICKING.get(), None);
    }
}
