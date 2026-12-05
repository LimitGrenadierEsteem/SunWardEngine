//! locking.
use super::*;

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
pub(super) fn same_name(name: &str) -> MutexGuard<'static, ()> {
    // Keep identical names serialized, but permit an isolated A/B test
    // of fewer collisions between unrelated pipeline names.
    static LOADING: [Mutex<()>; 1024] = [const { Mutex::new(()) }; 1024];
    static SHARDS: OnceLock<usize> = OnceLock::new();
    let shards = *SHARDS.get_or_init(|| {
        std::env::var("SCARLETT_LIBRARY_LOCK_SHARDS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| matches!(n, 64 | 256 | 1024))
            .unwrap_or(64)
    });
    let at = name.bytes().fold(0usize, |h, b| {
        h.wrapping_mul(31).wrapping_add(usize::from(b))
    });
    LOADING[at % shards]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// With `SCARLETT_LIBRARY_LOCK=1`: held by every library call, as before.
pub(super) fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("SCARLETT_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Whether mesh pipelines are made one at a time on `device` (see the
/// module's notes): on AMD cards unless `SCARLETT_MESH_MAKE_ONE=0`, on every
/// card with `=1`.
pub(crate) fn mesh_one_at_a_time(device: &ID3D12Device) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let switch = std::env::var("SCARLETT_MESH_MAKE_ONE").ok();
        let on = one_at_a_time_for(switch.as_deref(), || crate::indirect::amd(device));
        tracing::info!(
            on,
            "mesh pipelines made one at a time (SCARLETT_MESH_MAKE_ONE)"
        );
        on
    })
}

/// The switch's value (`None`: unset), and whether the card is AMD's.
pub(super) fn one_at_a_time_for(switch: Option<&str>, amd: impl FnOnce() -> bool) -> bool {
    match switch {
        Some("0") => false,
        Some("1") => true,
        _ => amd(),
    }
}

/// Runs `make`, alone among the makes that are also `alone`.
pub(crate) fn made_alone<T>(alone: bool, make: impl FnOnce() -> T) -> T {
    static MAKING: Mutex<()> = Mutex::new(());
    let _one = alone.then(|| MAKING.lock().unwrap_or_else(|e| e.into_inner()));
    make()
}
