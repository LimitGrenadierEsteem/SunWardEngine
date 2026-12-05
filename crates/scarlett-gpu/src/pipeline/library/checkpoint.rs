//! checkpoint.
use super::*;

/// How often the saver thread looks for pipelines not yet on disk
/// (`SCARLETT_LIBRARY_SAVE_S`, seconds; 0 turns it off).
pub(super) fn saver_every() -> Option<std::time::Duration> {
    let s = std::env::var("SCARLETT_LIBRARY_SAVE_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(30);
    (s > 0).then(|| std::time::Duration::from_secs(s))
}

/// Whether the saver thread writes the library now: something was added and
/// either enough pipelines are waiting or the last save is old enough.
pub(crate) fn saver_due(
    added: u64,
    since_save: std::time::Duration,
    every: std::time::Duration,
) -> bool {
    const ENOUGH: u64 = 64;
    added > 0 && (added >= ENOUGH || since_save >= every)
}

/// A thread that keeps the library on disk while the title runs. The
/// workers' saves skip pipelines added within 20 s of the last save and
/// pipelines made off the workers, and the save at a clean exit never
/// comes when the game is killed (bench, the launcher's Stop, a crash):
/// those pipelines were made again on every start.
pub(super) fn start_saver() {
    let Some(every) = saver_every() else { return };
    let spawned = std::thread::Builder::new()
        .name("scarlett-library-saver".into())
        .spawn(move || {
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            let tick = std::time::Duration::from_secs(5).min(every);
            let mut last = std::time::Instant::now();
            loop {
                std::thread::sleep(tick);
                let added = library().map_or(0, |library| library.added.load(Ordering::Relaxed));
                if checkpoint_due(
                    added,
                    USED_CHANGED.load(Ordering::Acquire),
                    last.elapsed(),
                    every,
                ) {
                    save(true);
                    last = std::time::Instant::now();
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline library saver");
    }
}

/// Coalesced checkpoint requests from PSO workers. A single dedicated
/// I/O worker owns the expensive serialization, never a compiling worker.
pub(crate) fn request_checkpoint() {
    use std::sync::mpsc::{SyncSender, TrySendError, sync_channel};
    static SENDER: OnceLock<Option<SyncSender<()>>> = OnceLock::new();
    let sender = SENDER.get_or_init(|| {
        let (send, receive) = sync_channel::<()>(1);
        let spawned = std::thread::Builder::new()
            .name("scarlett-library-checkpoint".into())
            .spawn(move || {
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
                while receive.recv().is_ok() {
                    save(false);
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error=%e, "checkpoint worker unavailable");
            None
        } else {
            Some(send)
        }
    });
    if let Some(sender) = sender {
        match sender.try_send(()) {
            Ok(()) | Err(TrySendError::Full(())) => {}
            Err(TrySendError::Disconnected(())) => tracing::warn!("checkpoint worker disconnected"),
        }
    }
    // Existing periodic saver and explicit shutdown save remain the fallback.
}

/// Saves what the library holds once the host device is removed: the
/// process usually ends soon after, without a clean exit.
pub(crate) fn save_on_removal() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !DONE.swap(true, Ordering::Relaxed) {
        // A driver failure can occur while another checkpoint is in progress.
        // Never wait on its publication lock from the removal path.
        save_impl(true, false);
    }
}

/// A metadata-only change needs a checkpoint even when every PSO is a cache hit.
pub(super) fn checkpoint_due(
    added: u64,
    metadata: bool,
    elapsed: std::time::Duration,
    every: std::time::Duration,
) -> bool {
    saver_due(added, elapsed, every) || (metadata && elapsed >= every)
}

/// Claim the dirty bit before capturing a snapshot. Failure re-arms it;
/// a concurrent change after the claim remains dirty for the next checkpoint.
pub(super) fn checkpoint_metadata(
    dirty: &AtomicBool,
    write: impl FnOnce() -> std::io::Result<()>,
) -> std::io::Result<bool> {
    if !dirty.swap(false, Ordering::AcqRel) {
        return Ok(false);
    }
    match write() {
        Ok(()) => Ok(true),
        Err(e) => {
            dirty.store(true, Ordering::Release);
            Err(e)
        }
    }
}

/// Serialize the entire publication transaction, including renames. Worker
/// saves never queue behind an ongoing checkpoint; forced saves wait.
pub(crate) fn save(now: bool) {
    save_impl(now, now);
}

pub(super) fn save_impl(now: bool, wait_for_checkpoint: bool) {
    static SAVE: Mutex<()> = Mutex::new(());
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);
    let Some(dir) = DIR.get() else { return };
    let _save = if wait_for_checkpoint {
        SAVE.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match SAVE.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        }
    };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "pipeline cache directory unavailable");
        return;
    }
    match checkpoint_metadata(&USED_CHANGED, || {
        let mut early: Vec<String> = used().iter().flatten().cloned().collect();
        early.sort_unstable();
        let mut slow: Vec<String> = slow_ones()
            .iter()
            .flatten()
            .map(|(key, ms)| format!("{key} {ms}"))
            .collect();
        slow.sort_unstable();
        write_atomically(&dir.join(EARLY_FILE), early.join("\n").as_bytes())?;
        write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes())?;
        tracing::info!(
            early = early.len(),
            slow = slow.len(),
            "pipeline prewarm metadata checkpoint"
        );
        Ok(())
    }) {
        Ok(_) => {}
        Err(e) => tracing::warn!(error = %e, "pipeline prewarm checkpoint failed; will retry"),
    }
    let Some(library) = library() else { return };
    let tmp = dir.join(LIBRARY_FILE).with_extension("tmp");
    let (bytes, added) = {
        let _all = one_call();
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        let added = library.added.load(Ordering::Relaxed);
        if added == 0 {
            return;
        }
        let size = unsafe { library.library.GetSerializedSize() };
        let _call = call("serialise", "the whole library");
        if let Err(e) = serialise(&library.library, &tmp, size) {
            tracing::warn!(error = %e, "host pipeline library not serialised; will retry");
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        (size, added)
    };
    let in_use = VIEW[0].load(Ordering::Relaxed) != 0;
    let written = if replaces_mapped(in_use) {
        replace_library(dir, &tmp)
    } else {
        std::fs::rename(&tmp, dir.join(NEXT_FILE))
    };
    match written {
        Ok(()) => {
            // Acknowledge only the serialized generation, not concurrent stores.
            library.added.fetch_sub(added, Ordering::Relaxed);
            SAVED.store(bytes as u64, Ordering::Relaxed);
            let in_place = !dir.join(NEXT_FILE).exists();
            if in_place && in_use {
                REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
                REPLACED[0].fetch_add(1, Ordering::Relaxed);
            }
            tracing::info!(
                bytes,
                added,
                made = MADE.load(Ordering::Relaxed),
                loaded = LOADED.load(Ordering::Relaxed),
                "host pipeline library saved"
            );
        }
        Err(e) => {
            tracing::warn!(error = %e, "host pipeline library publication failed; will retry")
        }
    }
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `SCARLETT_LIBRARY_MAP=0`).
pub(super) fn serialise(
    library: &ID3D12PipelineLibrary1,
    tmp: &std::path::Path,
    size: usize,
) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
pub(super) fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dir.join(LIBRARY_FILE))
        .or_else(|_| std::fs::rename(tmp, dir.join(NEXT_FILE)))
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
pub(super) fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = (|| {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}
