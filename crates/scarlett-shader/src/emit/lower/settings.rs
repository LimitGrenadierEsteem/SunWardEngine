//! Host-specific lowering policy and scoped translation modes.
use crate::native::{NativeProgram, StageIo};
use std::cell::Cell;
use std::thread::LocalKey;

/// Restore the previous thread-local mode on every exit, including unwinding.
fn with_flag<R>(flag: &'static LocalKey<Cell<bool>>, f: impl FnOnce() -> R) -> R {
    struct Restore {
        flag: &'static LocalKey<Cell<bool>>,
        before: bool,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            self.flag.set(self.before);
        }
    }
    let _restore = Restore {
        flag,
        before: flag.replace(true),
    };
    f()
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

pub(super) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `SCARLETT_GROUP_SYNC=0` ([`super::super::group_sync`]).
pub(super) fn meeting_mode() -> u32 {
    if super::super::group_sync() == 0 {
        8
    } else {
        1 | 8
    }
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

/// The ABI of the per-wave rendezvous: one wrapping atomic arrival counter per
/// logical wave64, with a TGSM release/acquire fence around each group of 64 arrivals.
pub(in crate::emit) const WAVE64_PAIR_SYNC_ABI: u32 = 1;

static HOST_WAVE64_PAIR_SYNC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Enables per-logical-wave rendezvous on NVIDIA wave32 hardware. This backend
/// relies on forward progress of the resident warps in a thread group, as described
/// by NVIDIA's execution model; D3D12 alone does not provide that guarantee.
/// The device sets this only for NVIDIA hardware with min=max=32 and WaveOps.
pub fn set_host_wave64_pair_sync(on: bool) {
    HOST_WAVE64_PAIR_SYNC.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `SCARLETT_WAVE64_PAIR_SYNC=0` disables the backend; `=1` explicitly selects it
/// for offline translation/diagnostics. Otherwise the verified device capability
/// decides. An offline override does not establish a non-NVIDIA progress guarantee.
pub(in crate::emit) fn wave64_pair_sync() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE64_PAIR_SYNC.get() {
        return on;
    }
    match std::env::var_os("SCARLETT_WAVE64_PAIR_SYNC") {
        Some(v) if v == "0" => false,
        Some(v) if v == "1" => true,
        _ => HOST_WAVE64_PAIR_SYNC.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Every rendezvous has exactly 64 participants. A partial final guest wave must
/// never use the arrival counter (it could not complete its generation).
pub(in crate::emit) fn paired_wave64(native: &NativeProgram) -> bool {
    native.wave64
        && host_max_wave() == 32
        && wave64_pair_sync()
        && super::super::group_sync() != 0
        && matches!(native.io, StageIo::Cs(cs)
            if cs.threads.iter().try_fold(1u32, |size, &axis| size.checked_mul(axis))
                .is_some_and(|group| group > 64 && group <= 1024 && group % 64 == 0))
}

#[cfg(test)]
thread_local! {
    /// A test's explicit rendezvous capability, independent of other test threads.
    pub(in crate::emit) static TEST_WAVE64_PAIR_SYNC: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(in crate::emit) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&LOCAL_ANY, || with_local_waves(f))
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(in crate::emit) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    with_flag(&LOCAL_WAVES, f)
}

/// `SCARLETT_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`super::Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`super::Lower::half_sum`]) is always exact.
pub(super) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `SCARLETT_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::super::own_bits`]).
pub(super) fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// What the translator was told of the host, for a cache's key: the widest
/// wave, the view heap's limit, where the raw twins of its views start, and
/// what it writes for the console's own hardware, whether a raw view's size is
/// asked through a handle of its own, and the per-wave rendezvous backend ABI.
pub fn host_settings() -> [u32; 7] {
    [
        host_max_wave(),
        super::super::shader::view_heap_limit(),
        super::super::shader::raw_views(),
        host_rdna(),
        u32::from(raw_size_own_handle()),
        // Compatibility signature ABI 2 (scalar per-vertex transport).
        // Native hardware barycentrics keep their existing fingerprint.
        if super::super::host_barycentrics(){1}else{2},
        if wave64_pair_sync() {
            WAVE64_PAIR_SYNC_ABI
        } else {
            0
        },
    ]
}

static HOST_RDNA4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host is an AMD RDNA 4 card
/// ([`raw_size_own_handle`]).
pub fn set_host_rdna4(on: bool) {
    HOST_RDNA4.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`raw_size_own_handle`], for its thread only.
    pub(in crate::emit) static TEST_RAW_SIZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What `SCARLETT_RAW_SIZE_HANDLE` (or `VICTORY_RAW_SIZE_HANDLE`) asks:
/// `1` on, `0` off, anything else the host's default.
pub(super) fn raw_size_asked(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// Whether a raw view's size is asked through a handle of its own (see
/// `GetDimensions` of a raw view in [`super::Lower`]): on RDNA 4 hosts, where AMD's
/// compiler faults without it (#73); `SCARLETT_RAW_SIZE_HANDLE=0` / `=1` off
/// or on on any host. Part of the translation: the shader cache keys on it
/// ([`host_settings`]). Ported from avatarmanz/VIctory-7900XTX#357 (GPL-3.0).
pub(in crate::emit) fn raw_size_own_handle() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_RAW_SIZE.get() {
        return on;
    }
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let value = std::env::var("SCARLETT_RAW_SIZE_HANDLE")
            .or_else(|_| std::env::var("VICTORY_RAW_SIZE_HANDLE"))
            .ok();
        raw_size_asked(value.as_deref())
    });
    asked.unwrap_or_else(|| HOST_RDNA4.load(std::sync::atomic::Ordering::Relaxed))
}

/// The spin-wait cut of fx-shaderperf (`SCARLETT_SPIN_LIMIT`) is not taken on
/// this branch (approximate: a wait cut short reads tiles before they are
/// written); loops keep the 4,096 turns. Kept as a stub so `Lower::is_spin`'s
/// caller stays as picked, and the cache key keeps its four values.
pub fn spin_limit() -> Option<u32> {
    None
}

static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(in crate::emit) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The bits of [`super::super::rdna`] that count on this host.
pub(in crate::emit) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) {
        super::super::rdna_float()
    } else {
        0
    }
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`super::Lower::interp`]).
pub(in crate::emit) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(super) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`SCARLETT_FIRST_HALF=0`: refused again, as before).
pub(in crate::emit) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    with_flag(&FIRST_HALF_PAIRS, translate)
}

/// Whether programs with console lanes in groups of several host waves take their console
/// threads from a group counter (`ticket`). `SCARLETT_THREAD_TICKET=0`: as before.
pub(super) fn ticket_on() -> bool {
    std::env::var_os("SCARLETT_THREAD_TICKET").is_none_or(|v| v != "0")
}

pub(in crate::emit) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(in crate::emit) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn translation_modes_restore_on_nested_exit_and_unwind() {
        assert!(!LOCAL_WAVES.get() && !LOCAL_ANY.get() && !FIRST_HALF_PAIRS.get());
        assert_eq!(
            with_local_waves(|| {
                assert!(LOCAL_WAVES.get() && !LOCAL_ANY.get());
                with_local_waves_any(|| {
                    assert!(LOCAL_WAVES.get() && LOCAL_ANY.get());
                    with_first_half_pairs(|| assert!(FIRST_HALF_PAIRS.get()));
                    assert!(!FIRST_HALF_PAIRS.get());
                });
                assert!(LOCAL_WAVES.get() && !LOCAL_ANY.get());
                7
            }),
            7
        );
        let stopped = std::panic::catch_unwind(|| {
            with_local_waves_any(|| with_first_half_pairs(|| panic!("intentional test unwind")))
        });
        assert!(stopped.is_err());
        assert!(!LOCAL_WAVES.get() && !LOCAL_ANY.get() && !FIRST_HALF_PAIRS.get());
    }

    #[test]
    fn modes_and_needed_blocks_are_thread_local() {
        with_local_waves_any(|| {
            need(3);
            need(3);
            need(9);
            std::thread::scope(|s| {
                s.spawn(|| {
                    assert!(!LOCAL_WAVES.get() && !LOCAL_ANY.get());
                    assert!(take_needs().is_empty());
                    need(17);
                    assert_eq!(take_needs(), vec![17]);
                })
                .join()
                .unwrap();
            });
            assert_eq!(take_needs(), vec![3, 9]);
        });
        assert!(take_needs().is_empty());
    }
}
