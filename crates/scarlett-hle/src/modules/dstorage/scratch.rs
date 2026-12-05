//! Bounded worker-local scratch for compressed reads and scattered pages.
//! Requests keep exclusive ownership of their buffer until completion.
use super::{E_OUTOFMEMORY, HRESULT};
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};

/// Retain at most two one-MiB buffers per worker.
const CACHE_MAX: usize = 1 << 20;
thread_local! {
    static CACHE: RefCell<[Vec<u8>; 2]> = const { RefCell::new([Vec::new(),Vec::new()]) };
}

/// Smallest spare that fits; if neither fits, grow the larger spare
/// instead of reallocating the smaller one. Preserve the other buffer
/// for nested decompression and scattered-page writes.
fn choose_spare(capacities: [usize; 2], len: usize) -> usize {
    let [a, b] = capacities;
    match (a >= len, b >= len) {
        (true, true) => usize::from(b < a),
        (true, false) => 0,
        (false, true) => 1,
        (false, false) => usize::from(b > a),
    }
}

pub(super) struct Scratch(Vec<u8>);

impl Scratch {
    pub(super) fn new(len: usize) -> Result<Self, HRESULT> {
        // An empty request does not need to borrow a worker's spare.
        if len == 0 {
            return Ok(Self(Vec::new()));
        }
        let mut bytes = if len <= CACHE_MAX {
            CACHE.with(|cache| {
                let mut s = cache.borrow_mut();
                let i = choose_spare([s[0].capacity(), s[1].capacity()], len);
                std::mem::take(&mut s[i])
            })
        } else {
            Vec::new()
        };
        bytes.clear();
        // Keep all initialized-byte and short/error-read semantics unchanged.
        bytes.try_reserve_exact(len).map_err(|_| E_OUTOFMEMORY)?;
        bytes.resize(len, 0);
        Ok(Self(bytes))
    }

    pub(super) fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }
}

impl Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.0.capacity() == 0 || self.0.capacity() > CACHE_MAX {
            return;
        }
        // No TLS borrow survives a request, so nested scratch buffers never
        // alias. Keep the two largest spares, and don't panic during TLS teardown.
        let _ = CACHE.try_with(|cache| {
            let mut s = cache.borrow_mut();
            let i = usize::from(s[1].capacity() < s[0].capacity());
            let spare = &mut s[i];
            if spare.capacity() < self.0.capacity() {
                self.0.clear();
                *spare = std::mem::take(&mut self.0);
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_selects_best_fit_or_largest_undersized_spare() {
        assert_eq!(choose_spare([4096, 8192], 2048), 0);
        assert_eq!(choose_spare([8192, 4096], 2048), 1);
        assert_eq!(choose_spare([4096, 8192], 6000), 1);
        assert_eq!(choose_spare([8192, 4096], 6000), 0);
        assert_eq!(choose_spare([4096, 8192], 10000), 1);
        assert_eq!(choose_spare([8192, 4096], 10000), 0);
    }

    #[test]
    fn scratch_reuses_initialized_storage_without_aliasing_or_unbounded_retention() {
        std::thread::spawn(|| {
            let mut first = Scratch::new(4096).unwrap();
            let first_ptr = first.as_ptr();
            first.fill(0x5a);
            drop(first);
            let mut reused = Scratch::new(2048).unwrap();
            assert_eq!(reused.as_ptr(), first_ptr);
            assert!(reused.iter().all(|&b| b == 0));
            reused.fill(0xa5);
            let mut nested = Scratch::new(8192).unwrap();
            assert_ne!(nested.as_ptr(), reused.as_ptr());
            nested.fill(0x33);
            assert!(reused.iter().all(|&b| b == 0xa5));
            drop(nested);
            drop(reused);
            let large = Scratch::new(CACHE_MAX + 1).unwrap();
            drop(large);
            CACHE.with(|cache| {
                let spare = cache.borrow();
                assert!(spare.iter().any(|b| b.capacity() >= 8192));
                assert!(spare.iter().all(|b| b.capacity() <= CACHE_MAX));
                assert!(spare.iter().all(Vec::is_empty));
            });
        })
        .join()
        .unwrap();
    }

    #[test]
    fn nested_requests_reuse_both_buffers() {
        std::thread::spawn(|| {
            let a = Scratch::new(4096).unwrap();
            let b = Scratch::new(8192).unwrap();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            drop(a);
            drop(b);
            for _ in 0..32 {
                let a = Scratch::new(4096).unwrap();
                let b = Scratch::new(8192).unwrap();
                assert_eq!(a.as_ptr(), pa);
                assert_eq!(b.as_ptr(), pb);
                assert!(a.iter().chain(b.iter()).all(|&x| x == 0));
            }
        })
        .join()
        .unwrap();
    }
    #[test]
    fn zero_scratch_leaves_worker_cache_available() {
        std::thread::spawn(|| {
            let buffer = Scratch::new(4096).unwrap();
            let at = buffer.as_ptr();
            drop(buffer);
            let empty = Scratch::new(0).unwrap();
            assert!(empty.is_empty());
            assert_eq!(empty.0.capacity(), 0);
            let next = Scratch::new(4096).unwrap();
            assert_eq!(next.as_ptr(), at);
        }).join().unwrap();
    }
    #[test]
    fn worker_scratch_is_thread_local() {
        let first = Scratch::new(1024).unwrap();
        drop(first);
        let capacity = std::thread::spawn(|| {
            CACHE.with(|cache| cache.borrow().iter().map(Vec::capacity).sum::<usize>())
        })
        .join()
        .unwrap();
        assert_eq!(capacity, 0);
    }
}
