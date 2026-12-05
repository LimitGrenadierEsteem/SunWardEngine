//! sync worker.
use super::*;

/// Whether [`sync_heaps`] is done (`SCARLETT_HEAP_SYNC=0`: not).
#[cfg(windows)]
pub(super) fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`SCARLETT_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
pub(super) fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        sync_on() && std::env::var_os("SCARLETT_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0")
    })
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`SCARLETT_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
pub(super) fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("SCARLETT_HEAP_SYNC_EARLY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
pub(super) static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) =
    (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(pub(super) Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new()
            .name("scarlett-heap-sync".into())
            .spawn(|| {
                crate::cores::keep_on_fast_cores("scarlett-heap-sync");
                // (The submitting thread waits for its rounds.)
                let mut priority = crate::cores::Priority::new();
                let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
                /// A round is over, however it ends.
                struct Over;
                impl Drop for Over {
                    fn drop(&mut self) {
                        SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                        SYNC_ROUNDS.1.notify_all();
                    }
                }
                // Between the rounds asked for, while submissions come.
                let mut last = std::time::Instant::now();
                loop {
                    let mut r = rounds();
                    let mut asked = r.0 != r.1;
                    while !asked {
                        let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500)
                        else {
                            r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                            asked = r.0 != r.1;
                            continue;
                        };
                        let (back, over) = SYNC_ROUNDS
                            .1
                            .wait_timeout(r, every)
                            .unwrap_or_else(|e| e.into_inner());
                        r = back;
                        asked = r.0 != r.1;
                        if over.timed_out() {
                            break;
                        }
                    }
                    drop(r);
                    priority.keep();
                    let _over = asked.then(|| {
                        last = std::time::Instant::now();
                        Over
                    });
                    let _round = crate::timeline::span(if asked {
                        "the heaps' records, for a submission"
                    } else {
                        "the heaps' records, early"
                    });
                    let _profile =
                        crate::prep_profile::span(crate::prep_profile::Scope::HeapWorkerRound);
                    let _ = std::panic::catch_unwind(sync_heaps);
                }
            });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let _profile = crate::slow_profile::scope("submission", "SyncedHeaps::drop", mine, "round");
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS
                .1
                .wait(rounds)
                .unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(
            began.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}
