//! fault opening.
use super::*;

/// Opens the guarded block at `at` for a write of the title's that faulted
/// there (or is about to be made), and notes it opened: how many blocks were
/// opened (0: it was not guarded, or another thread opened it first), and how
/// long the guards' lock was waited for.
///
/// With renderer port #6 the lock is taken shared and the claims of the block
/// and of its page's other views are waited for, in order: the block's state
/// is changed by nobody else meanwhile, and other faults go on beside this.
pub(super) fn open_faulted(at: usize) -> (usize, std::time::Duration) {
    let block = at / BLOCK;
    let began = std::time::Instant::now();
    if !port_guard() {
        let g = guards();
        let waited = began.elapsed();
        let opened = open(&g, at, at + 1);
        if opened != 0 {
            g.opened(block);
        }
        return (opened, waited);
    }
    static RETRY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let retry = *RETRY
        .get_or_init(|| std::env::var_os("SCARLETT_FAULT_CLAIM_RETRY").is_none_or(|v| v != "0"));
    open_faulted_shared(at, began, retry, || {})
}

#[cfg(test)]
#[test]
fn fault_retry_releases_guards_before_waiting() {
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile,
    };
    let section = unsafe {
        CreateFileMappingW(
            -1isize as _,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            BLOCK as u32,
            std::ptr::null(),
        )
    };
    assert!(!section.is_null());
    let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK) }.Value as usize;
    assert_ne!(view, 0);
    assert!(guard(view, view + BLOCK).is_some());
    let g = guards_shared();
    let owner = Claims::try_all(&[view / BLOCK]).unwrap();
    let (arrived, seen) = std::sync::mpsc::channel();
    let (resume, go) = std::sync::mpsc::channel();
    let thread = std::thread::spawn(move || {
        open_faulted_shared(view, std::time::Instant::now(), true, || {
            arrived.send(()).unwrap();
            go.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        })
    });
    seen.recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    drop(owner);
    drop(g);
    // The faulting thread is paused in the retry, outside both guards and claims.
    let exclusive = GUARDS
        .try_write()
        .expect("fault retry must not hold GUARDS");
    drop(exclusive);
    resume.send(()).unwrap();
    assert_eq!(thread.join().unwrap().0, 1);
    unsafe {
        (view as *mut u8).write_volatile(19);
    }
    title_memory_unmapping(view, BLOCK);
    unsafe {
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: view as *mut _,
        });
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
}

fn open_faulted_shared(
    at: usize,
    began: std::time::Instant,
    retry: bool,
    mut on_retry: impl FnMut(),
) -> (usize, std::time::Duration) {
    use super::telemetry::{Phase, phase};
    let block = at / BLOCK;
    let mut g = guards_shared();
    let waited = began.elapsed();
    port6_count(P6_FAULT_WAIT_NS, waited.as_nanos() as u64);
    let single = [block];
    let mut aliases: Option<Vec<usize>> = None;
    let mut retries = 0u32;
    loop {
        let views = aliases.as_deref().unwrap_or(&single);
        let _claims = if retry {
            match phase(Phase::Claim, || Claims::try_all(views)) {
                Some(claims) => claims,
                None => {
                    // No partial claims survive a failed attempt. Never wait
                    // for another claimant while retaining GUARDS.
                    drop(g);
                    on_retry();
                    retries = retries.saturating_add(1);
                    phase(Phase::Retry, || {
                        if retries <= 8 {
                            std::thread::yield_now();
                        } else if !super::block_claims::park_contended(views) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    });
                    g = guards_shared();
                    // Mapping/alias state may have changed while unlocked.
                    // Restart with the fault address and resolve fresh aliases.
                    aliases = None;
                    continue;
                }
            }
        } else {
            phase(Phase::Claim, || Claims::wait_for(views))
        };
        if !g.protected.contains(block) {
            return (0, waited);
        }
        let given = if g.aliased.contains(block) {
            // (The views as the table has them now, as `open` looks them up;
            // a view mapped after this opens what is guarded of the page
            // again, holding the lock alone: `views_mapped`.)
            let now = phase(Phase::Alias, || {
                let mut now: Vec<usize> = crate::inplace::pages_of(block * BLOCK)
                    .into_iter()
                    .map(|p| p / BLOCK)
                    .collect();
                now.push(block);
                now.sort_unstable();
                now.dedup();
                now
            });
            if now.iter().any(|b| views.binary_search(b).is_err()) {
                // Their claims too, in order: again.
                aliases = Some(now);
                continue;
            }
            Some(now)
        } else {
            None
        };
        let opened = phase(Phase::Open, || open_given(&g, at, at + 1, given.as_deref()));
        if opened != 0 {
            phase(Phase::Opened, || g.opened(block));
            port6_count(P6_FAULTS, 1);
        }
        return (opened, waited);
    }
}
