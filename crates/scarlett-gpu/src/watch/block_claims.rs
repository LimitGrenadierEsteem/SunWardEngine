//! block claims.
use super::*;

/// The blocks a thread holding [`GUARDS`] shared is changing the state of
/// (renderer port #6, [`port_guard`]): a bit each, set by who changes it
/// ([`Claims`]).
pub(super) static BUSY: Bits = Bits::new();

// Wait on the stable bitmap word, not on a separately allocated per-page
// object. Pieces are never freed. Timeout covers spurious wakes and ABA.
fn parked_claims() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_CLAIM_PARK").is_some_and(|v| v == "1"))
}
const WAIT_BUCKETS: usize = 64;
static WAITERS: [std::sync::atomic::AtomicUsize; WAIT_BUCKETS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; WAIT_BUCKETS];
fn wait_bucket(word: usize) -> &'static std::sync::atomic::AtomicUsize {
    &WAITERS[(word ^ (word >> 10)) & (WAIT_BUCKETS - 1)]
}
fn wait_busy_word(block: usize) {
    use std::sync::atomic::Ordering::SeqCst;
    let word = block / 64;
    let Some(piece) = BUSY.piece(word) else {
        return;
    };
    let slot = &piece[word % Bits::WORDS];
    let waiters = wait_bucket(word);
    waiters.fetch_add(1, SeqCst);
    struct Waiting(&'static std::sync::atomic::AtomicUsize);
    impl Drop for Waiting {
        fn drop(&mut self) {
            self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let _waiting = Waiting(waiters);
    let current = slot.load(SeqCst);
    if current & (1u64 << (block % 64)) == 0 {
        return;
    }
    let _phase = crate::slow_profile::scope("watch_claim", "park", 1, "blocks");
    // SAFETY: stable aligned atomic word and live comparison value.
    unsafe {
        windows_sys::Win32::System::Threading::WaitOnAddress(
            std::ptr::from_ref(slot).cast(),
            (&raw const current).cast(),
            8,
            2,
        );
    }
}

/// Call outside GUARDS after failed all-or-nothing acquisition. The
/// address list may become stale: never acquire ownership from it here.
pub(super) fn park_contended(blocks: &[usize]) -> bool {
    if !parked_claims() {
        return false;
    }
    if let Some(&block) = blocks.iter().find(|&&b| BUSY.any(b, b + 1)) {
        wait_busy_word(block);
    }
    true
}

fn release_claims(first: usize, last: usize, notify: bool) {
    BUSY.clear_range(first, last);
    if notify {
        for word in first / 64..last.div_ceil(64) {
            if wait_bucket(word).load(std::sync::atomic::Ordering::SeqCst) == 0 {
                continue;
            }
            if let Some(piece) = BUSY.piece(word) {
                // SAFETY: word belongs to a permanently published piece.
                unsafe {
                    windows_sys::Win32::System::Threading::WakeByAddressAll(
                        std::ptr::from_ref(&piece[word % Bits::WORDS]).cast(),
                    );
                }
            }
        }
    }
}

/// Claims of blocks ([`BUSY`]), let go when dropped.
pub(super) struct Claims {
    inline: [(usize, usize); 8],
    len: usize,
    overflow: Vec<(usize, usize)>,
}

impl Claims {
    /// The claims of `blocks` (in order, each once), waited for one after
    /// the other: who waits holds only claims of lower blocks.
    pub(super) fn wait_for(blocks: &[usize]) -> Claims {
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut claims = Self::none();
        let mut spun = 0u64;
        for &block in blocks {
            let mut tries = 0u32;
            while !BUSY.try_set(block) {
                tries += 1;
                spun += 1;
                if tries < 64 {
                    std::hint::spin_loop();
                } else if parked_claims() {
                    wait_busy_word(block);
                } else {
                    std::thread::yield_now();
                }
            }
            claims.push(block);
        }
        if spun != 0 {
            port6_count(P6_CLAIM_SPINS, spun);
        }
        claims
    }

    /// The claim of `block` if it is free; nothing waited for.
    pub(super) fn try_one(&mut self, block: usize) -> bool {
        let got = BUSY.try_set(block);
        if got {
            self.push(block);
        } else {
            port6_count(P6_CLAIMS_MISSED, 1);
        }
        got
    }

    /// All-or-nothing acquisition. A failed attempt drops every partial
    /// claim before the caller releases GUARDS and retries.
    pub(super) fn try_all(blocks: &[usize]) -> Option<Claims> {
        debug_assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        let mut claims = Self::none();
        let mut at = 0;
        while at < blocks.len() {
            let first = blocks[at];
            let mut end = at + 1;
            while end < blocks.len()
                && blocks[end] / 64 == first / 64
                && blocks[end] == blocks[end - 1] + 1
            {
                end += 1;
            }
            let last = blocks[end - 1] + 1;
            if end - at > 1 {
                let mask = in_word(first / 64 * 64, first, last);
                match BUSY.try_mask(first / 64, mask) {
                    Some(true) => {
                        claims.push_range(first, last);
                        at = end;
                        continue;
                    }
                    // Keep the original per-block acquisition on contention
                    // or first use of a sparse piece.
                    _ => {}
                }
            }
            for &block in &blocks[at..end] {
                if !claims.try_one(block) {
                    return None;
                }
            }
            at = end;
        }
        Some(claims)
    }

    pub(super) fn none() -> Claims {
        Claims {
            inline: [(0, 0); 8],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, block: usize) {
        self.push_range(block, block + 1);
    }
    fn push_range(&mut self, first: usize, end: usize) {
        let last = if !self.overflow.is_empty() {
            self.overflow.last_mut()
        } else {
            self.inline[..self.len].last_mut()
        };
        if let Some(last) = last
            && last.1 == first
        {
            last.1 = end;
            return;
        }
        let range = (first, end);
        if self.len < self.inline.len() {
            self.inline[self.len] = range;
            self.len += 1;
        } else {
            self.overflow.push(range);
        }
    }

    pub(super) fn holds(&self, block: usize) -> bool {
        self.inline[..self.len]
            .iter()
            .chain(&self.overflow)
            .any(|&(first, last)| first <= block && block < last)
    }
}

#[cfg(test)]
#[test]
fn try_all_releases_partial_claims() {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };
    let address =
        unsafe { VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(address, 0);
    let b = address / BLOCK;
    let occupied = Claims::try_all(&[b + 1]).unwrap();
    assert!(Claims::try_all(&[b, b + 1, b + 2]).is_none());
    let free = Claims::try_all(&[b, b + 2]).expect("partial claim must be rolled back");
    drop(free);
    drop(occupied);
    let complete = Claims::try_all(&[b, b + 1, b + 2]).unwrap();
    drop(complete);
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}

impl Drop for Claims {
    fn drop(&mut self) {
        let notify = parked_claims();
        for &(first, last) in self.inline[..self.len].iter().chain(&self.overflow) {
            release_claims(first, last, notify);
        }
    }
}

#[cfg(test)]
#[test]
fn contiguous_claims_compact_and_release_without_touching_neighbor() {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };
    let address =
        unsafe { VirtualAlloc(std::ptr::null(), 130 * BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(address, 0);
    let b = address / BLOCK;
    let neighbor = Claims::try_all(&[b + 129]).unwrap();
    let mut claims = Claims::none();
    for at in b..b + 128 {
        assert!(claims.try_one(at));
    }
    assert!(claims.holds(b + 127));
    assert!(!claims.holds(b + 129));
    assert_eq!(claims.len, 1);
    assert!(claims.overflow.is_empty());
    drop(claims);
    assert!(!BUSY.any(b, b + 128));
    assert!(BUSY.any(b + 129, b + 130));
    drop(neighbor);
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}

#[cfg(test)]
#[test]
fn batch_claim_rolls_back_across_words_and_preserves_owner() {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };
    let address =
        unsafe { VirtualAlloc(std::ptr::null(), 256 * BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(address, 0);
    let b = (address / BLOCK).next_multiple_of(64);
    let blocks = (b..b + 128).collect::<Vec<_>>();
    let warm = Claims::try_all(&blocks).unwrap();
    drop(warm);
    let held = Claims::try_all(&[b + 70]).unwrap();
    assert!(Claims::try_all(&blocks).is_none());
    assert!(!BUSY.any(b, b + 70));
    assert!(BUSY.any(b + 70, b + 71));
    assert!(!BUSY.any(b + 71, b + 128));
    drop(held);
    let claim = Claims::try_all(&blocks).unwrap();
    assert_eq!(claim.len, 1);
    assert!(claim.holds(b + 127));
    drop(claim);
    assert!(!BUSY.any(b, b + 128));
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}

#[cfg(test)]
#[test]
fn parked_word_claim_releases_and_can_be_reacquired() {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    };
    let address =
        unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    assert_ne!(address, 0);
    let b = address / BLOCK;
    assert!(BUSY.try_set(b));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        s.spawn(move || {
            tx.send(()).unwrap();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !BUSY.try_set(b) {
                assert!(std::time::Instant::now() < until);
                wait_busy_word(b);
            }
            release_claims(b, b + 1, true);
        });
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        release_claims(b, b + 1, true);
    });
    assert!(!BUSY.any(b, b + 1));
    assert_ne!(unsafe { VirtualFree(address as *mut _, 0, MEM_RELEASE) }, 0);
}
