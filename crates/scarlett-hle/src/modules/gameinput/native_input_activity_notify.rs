//! Fresh mouse movement updates the title's existing activity bookkeeping.
//! No action values, player selection, device registry, or control queues change.
//! Notify runs only after native pointer delivery releases all consumer/Rust locks.
use super::super::pc;
use super::PointerSnapshot;
use std::time::{Duration, Instant};
pub(super) const MAX_MOTION_AGE: Duration = pc::HOST_MOTION_FRESHNESS;

#[derive(Clone, Copy, Debug)]
enum Source {
    Host {
        serial: u64,
        context: pc::MouseContext,
    },
    Fixture {
        sequence: u64,
    },
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Notification {
    source: Source,
    focus_epoch: u64,
    capture_epoch: u64,
    window: usize,
    axes: u8,
    observed: Instant,
    scope_token: u64,
    fixture_deadline: Option<Instant>,
}
impl Notification {
    fn code(self) -> u32 {
        if self.axes & 1 != 0 { 0x100a } else { 0x100b }
    }
    pub(super) fn fixture_deadline(&mut self, deadline: Instant) {
        self.fixture_deadline = Some(deadline);
    }
    fn valid_at(self, now: Instant) -> bool {
        fresh(self.observed, now)
            && match self.source {
                Source::Host { .. } => true,
                Source::Fixture { .. } => self.fixture_deadline.is_some_and(|end| now < end),
            }
    }
}
#[derive(Clone, Copy)]
struct FixtureSample {
    pointer: PointerSnapshot,
    capture_epoch: u64,
    observed: Instant,
    scope_token: u64,
}
#[derive(Default)]
pub(super) struct Provenance {
    host_serial: u64,
    fixture: Option<FixtureSample>,
    scope_token: u64,
}
fn fresh(observed: Instant, now: Instant) -> bool {
    now.checked_duration_since(observed)
        .is_some_and(|v| v <= MAX_MOTION_AGE)
}
fn host_matches(m: pc::HostPointerMotion, p: PointerSnapshot, focus: u64, capture: u64) -> bool {
    m.context.epoch == focus
        && p.epoch == focus
        && m.capture_epoch == capture
        && m.context.window == p.window
        && m.context.rect[2].checked_sub(m.context.rect[0]) == i32::try_from(p.width).ok()
        && m.context.rect[3].checked_sub(m.context.rect[1]) == i32::try_from(p.height).ok()
        && m.axes != 0
        && m.axes & !3 == 0
        && super::valid_pointer(p)
}
impl Provenance {
    /// The caller snapshots this atomic token before entering its Rust state lock.
    pub(super) fn scope(&mut self, token: u64) {
        self.scope_token = token;
    }

    /// Consume even while ineligible. Never defer old motion until focus returns.
    pub(super) fn host(
        &mut self,
        motion: Option<pc::HostPointerMotion>,
        pointer: Option<PointerSnapshot>,
        focus: u64,
        capture: u64,
        eligible: bool,
        now: Instant,
    ) -> Option<Notification> {
        let m = motion?;
        let newer = m.serial > self.host_serial;
        self.host_serial = self.host_serial.max(m.serial);
        if !newer || !eligible || !fresh(m.observed, now) {
            return None;
        }
        let p = pointer?;
        if !host_matches(m, p, focus, capture) {
            return None;
        }
        Some(Notification {
            source: Source::Host {
                serial: m.serial,
                context: m.context,
            },
            focus_epoch: focus,
            capture_epoch: capture,
            window: p.window,
            axes: m.axes,
            observed: m.observed,
            scope_token: self.scope_token,
            fixture_deadline: None,
        })
    }
    /// TestInput emits one accepted ordered row per poll. Its sequence proves
    /// freshness independently of Frame generation and coordinate replays.
    pub(super) fn fixture(
        &mut self,
        pointer: Option<PointerSnapshot>,
        focus: u64,
        capture: u64,
        eligible: bool,
        now: Instant,
    ) -> Option<Notification> {
        let Some(p) = pointer.filter(|p| super::valid_pointer(*p) && p.epoch == focus) else {
            self.fixture = None;
            return None;
        };
        let previous = self.fixture.replace(FixtureSample {
            pointer: p,
            capture_epoch: capture,
            observed: now,
            scope_token: self.scope_token,
        })?;
        if !eligible
            || previous.capture_epoch != capture
            || previous.scope_token != self.scope_token
            || !super::same_surface(previous.pointer, p)
            || previous.pointer.sequence.checked_add(1) != Some(p.sequence)
            || !fresh(previous.observed, now)
        {
            return None;
        }
        let axes = u8::from(p.x != previous.pointer.x) | (u8::from(p.y != previous.pointer.y) << 1);
        if axes == 0 {
            return None;
        }
        Some(Notification {
            source: Source::Fixture {
                sequence: p.sequence,
            },
            focus_epoch: focus,
            capture_epoch: capture,
            window: p.window,
            axes,
            observed: now,
            scope_token: self.scope_token,
            fixture_deadline: None,
        })
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{MaybeUninit, size_of};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowInfo, WINDOWINFO,
    };
    const CONTEXT: usize = 0x0ab7_78d0;
    const CONTEXT_VTABLE: usize = 0x0619_1238;
    const CONTEXT_MUTEX: usize = CONTEXT + 0x268;
    const LAST_SOURCE: usize = CONTEXT + 0x3844;
    const DEVICE: usize = 0x09ab_1bc0;
    const DEVICE_VTABLE: usize = 0x065f_2100;
    const DEVICE_TABLE: usize = 0x09ab_14c8;
    const EMPTY_SOURCE: usize = 0x09ab_14c0;
    const ACTIVITY: usize = 0x0223_2ad0;
    const LOCK: usize = 0x0000_4b40;
    const UNLOCK: usize = 0x04d9_dab0;
    type NativeLock = unsafe extern "win64" fn(usize);
    type Activity = unsafe extern "win64" fn(usize, u32);
    struct Bridge {
        base: usize,
        logs: AtomicU32,
    }
    static BRIDGE: OnceLock<Bridge> = OnceLock::new();

    pub(in super::super) fn configure(
        base: usize,
        size: usize,
        identity: &mut Option<super::super::LoaderTlsIdentity>,
    ) -> Result<(), ()> {
        // Caller already requires fixed PC profile/native-on. The actual
        // attachment is checked anew for every notification.
        if !matches!(
            std::env::var("SCARLETT_PC_NATIVE_SUBSCRIBE")
                .unwrap_or_default()
                .as_str(),
            "on" | "cursor-test"
        ) {
            return Ok(());
        }
        let signatures: [(usize, usize, u64, &[(usize, u8)]); 5] = [
            (ACTIVITY, 0x5f, 0x6af6_9131_5d6f_2676, &[]),
            (0x0223_2b30, 0x20, 0xa757_45ce_489a_b92f, &[]),
            (0x052b_36c0, 0x1b, 0x25e6_9d13_37cf_c190, &[]),
            (LOCK, 0xc9, 0x6435_c8d5_0012_83b4, &[(0x12, 0)]),
            (UNLOCK, 0x33, 0x7925_2be3_7cd4_a042, &[]),
        ];
        for (rva, length, expected, sites) in signatures {
            let actual = rva
                .checked_add(length)
                .filter(|end| *end <= size)
                .and_then(|_| read_bytes(base.checked_add(rva)?, length))
                .and_then(|bytes| {
                    super::super::guarded_code_hash(
                        base, size, rva, &bytes, sites, identity, read_bytes,
                    )
                });
            if actual != Some(expected) {
                tracing::warn!(rva, "native pointer activity skipped: code mismatch");
                return Err(());
            }
        }
        for (rva, length) in [
            (CONTEXT, 0x384c),
            (CONTEXT_VTABLE, 8),
            (DEVICE, 0x28),
            (DEVICE_VTABLE, 0x50),
            (DEVICE_TABLE, 32 * size_of::<usize>()),
            (EMPTY_SOURCE, 4),
        ] {
            if rva.checked_add(length).is_none_or(|end| end > size)
                || base.checked_add(size).is_none()
            {
                return Err(());
            }
        }
        BRIDGE
            .set(Bridge {
                base,
                logs: AtomicU32::new(0),
            })
            .map_err(|_| ())?;
        tracing::info!("native fresh-pointer activity notification configured");
        Ok(())
    }
    struct ContextLock<'a>(&'a Bridge);
    impl ContextLock<'_> {
        fn acquire(b: &Bridge) -> ContextLock<'_> {
            // Native2232ff0 takes this outer mutex before consumerab77b98.
            // The caller has already ended every consumer/Rust lock scope.
            let enter: NativeLock = unsafe { std::mem::transmute(b.base + LOCK) };
            unsafe { enter(b.base + CONTEXT_MUTEX) };
            ContextLock(b)
        }
    }
    impl Drop for ContextLock<'_> {
        fn drop(&mut self) {
            let leave: NativeLock = unsafe { std::mem::transmute(self.0.base + UNLOCK) };
            unsafe { leave(self.0.base + CONTEXT_MUTEX) };
        }
    }
    fn scope_still_valid(n: Notification) -> bool {
        if !n.valid_at(Instant::now())
            || pc::activity_scope_token() != n.scope_token
            || pc::focus_epoch() != n.focus_epoch
            || pc::capture_epoch() != n.capture_epoch
            || pc::text_entry_active()
            || super::super::super::cursor_locked()
        {
            return false;
        }
        match n.source {
            Source::Host { serial, context } => {
                if unsafe { GetForegroundWindow() } as usize != n.window {
                    return false;
                }
                pc::host_pointer_motion().is_some_and(|m| {
                    m.serial >= serial && m.context == context && m.capture_epoch == n.capture_epoch
                })
            }
            // Parent rechecks TestInput::active immediately before calling us.
            Source::Fixture { .. } => true,
        }
    }
    /// Native device update thread only; never a timer/UI thread. Index comes
    /// from the existing subscription's exact attachment accessor.
    pub(in super::super) fn notify(index: u8, n: Notification) {
        let Some(b) = BRIDGE.get() else { return };
        if index >= 32 || n.axes == 0 || !scope_still_valid(n) {
            return;
        }
        let context_lock = ContextLock::acquire(b);
        // Acquiring the native mutex may block. Recheck age and the atomic
        // scope token now; no pc INPUT/Rust mutex is taken under this lock.
        if !n.valid_at(Instant::now())
            || pc::activity_scope_token() != n.scope_token
            || pc::capture_epoch() != n.capture_epoch
            || pc::text_entry_active()
            || super::super::super::cursor_locked()
            || (matches!(n.source, Source::Host { .. })
                && unsafe { GetForegroundWindow() } as usize != n.window)
        {
            return;
        }
        if let Source::Host { context, .. } = n.source {
            // Prove geometry now, even if WM_MOVE/WM_SIZE or the next host
            // poll has not yet observed an OS window move/resize.
            let mut info: WINDOWINFO = unsafe { std::mem::zeroed() };
            info.cbSize = size_of::<WINDOWINFO>() as u32;
            if unsafe { GetWindowInfo(n.window as *mut c_void, &mut info) } == 0
                || [
                    info.rcClient.left,
                    info.rcClient.top,
                    info.rcClient.right,
                    info.rcClient.bottom,
                ] != context.rect
            {
                return;
            }
        }
        if read_copy::<usize>(b.base + CONTEXT) != Some(b.base + CONTEXT_VTABLE)
            || read_copy::<usize>(b.base + DEVICE) != Some(b.base + DEVICE_VTABLE)
            || read_copy::<u32>(b.base + EMPTY_SOURCE) != Some(0x00f0_00ff)
        {
            return;
        }
        let Some(devices) = read_copy::<[usize; 32]>(b.base + DEVICE_TABLE) else {
            return;
        };
        if devices[usize::from(index)] != b.base + DEVICE
            || devices.iter().filter(|p| **p == b.base + DEVICE).count() != 1
        {
            return;
        }
        let packed = n.code() << 8 | u32::from(index);
        let before = read_copy::<u32>(b.base + LAST_SOURCE);
        let activity: Activity = unsafe { std::mem::transmute(b.base + ACTIVITY) };
        unsafe { activity(b.base + CONTEXT, packed) };
        let after = read_copy::<u32>(b.base + LAST_SOURCE);
        drop(context_lock);
        if after == Some(packed) && b.logs.fetch_add(1, Ordering::Relaxed) < 16 {
            let fixture_sequence = match n.source {
                Source::Fixture { sequence } => Some(sequence),
                Source::Host { .. } => None,
            };
            tracing::info!(
                thread = unsafe { GetCurrentThreadId() },
                mouse_index = index,
                physical_code = n.code(),
                ?fixture_sequence,
                ?before,
                ?after,
                "native mouse movement activity recorded"
            );
        }
    }
    fn read_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
        if address < 0x10000 || address.checked_add(length).is_none() {
            return None;
        }
        let mut bytes = vec![0; length];
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                bytes.as_mut_ptr().cast(),
                length,
                &mut count,
            )
        };
        (ok != 0 && count == length).then_some(bytes)
    }
    fn read_copy<T: Copy>(address: usize) -> Option<T> {
        if address < 0x10000 || address.checked_add(size_of::<T>()).is_none() {
            return None;
        }
        let mut value = MaybeUninit::<T>::uninit();
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                value.as_mut_ptr().cast(),
                size_of::<T>(),
                &mut count,
            )
        };
        (ok != 0 && count == size_of::<T>()).then(|| unsafe { value.assume_init() })
    }
}
#[cfg(windows)]
pub(super) use platform::{configure, notify};

#[cfg(test)]
mod tests {
    use super::*;
    fn pointer(sequence: u64, x: f32, y: f32) -> PointerSnapshot {
        PointerSnapshot {
            sequence,
            epoch: 7,
            window: 55,
            x,
            y,
            width: 1000,
            height: 500,
            buttons: 0,
            wheel_x: 0,
            wheel_y: 0,
        }
    }
    fn motion(serial: u64, observed: Instant) -> pc::HostPointerMotion {
        pc::HostPointerMotion {
            serial,
            context: pc::MouseContext {
                window: 55,
                rect: [10, 20, 1010, 520],
                epoch: 7,
            },
            capture_epoch: 9,
            axes: 1,
            observed,
        }
    }
    #[test]
    fn host_movement_is_once_only_and_ineligible_motion_is_discarded() {
        let now = Instant::now();
        let mut state = Provenance::default();
        let p = Some(pointer(10, 0.2, 0.3));
        assert!(
            state
                .host(Some(motion(1, now)), p, 7, 9, false, now)
                .is_none()
        );
        assert!(
            state
                .host(Some(motion(1, now)), p, 7, 9, true, now)
                .is_none()
        );
        assert_eq!(
            state
                .host(Some(motion(2, now)), p, 7, 9, true, now)
                .unwrap()
                .code(),
            0x100a
        );
        assert!(
            state
                .host(Some(motion(2, now)), p, 7, 9, true, now)
                .is_none()
        );
    }
    #[test]
    fn host_sample_uses_observation_time_after_the_concurrent_collector_read() {
        let plan_time = Instant::now();
        let collected = plan_time + Duration::from_millis(2);
        let motion_now = collected + Duration::from_millis(1);
        let mut state = Provenance::default();
        let p = Some(pointer(10, 0.2, 0.3));
        // A sample newer than the planning clock is still current when read.
        assert!(!fresh(collected, plan_time));
        assert!(
            state
                .host(Some(motion(1, collected)), p, 7, 9, true, motion_now)
                .is_some()
        );
    }

    #[test]
    fn stale_or_wrong_scope_motion_never_activates_later() {
        let start = Instant::now();
        let now = start + MAX_MOTION_AGE + Duration::from_millis(1);
        let mut state = Provenance::default();
        let p = Some(pointer(10, 0.2, 0.3));
        assert!(
            state
                .host(Some(motion(1, start)), p, 7, 9, true, now)
                .is_none()
        );
        assert!(
            state
                .host(Some(motion(1, now)), p, 7, 9, true, now)
                .is_none()
        );
        assert!(
            state
                .host(Some(motion(2, now)), p, 7, 10, true, now)
                .is_none()
        );
        assert!(
            state
                .host(Some(motion(2, now)), p, 7, 9, true, now)
                .is_none()
        );
        let mut changed = pointer(11, 0.2, 0.3);
        changed.window = 56;
        assert!(
            state
                .host(Some(motion(3, now)), Some(changed), 7, 9, true, now)
                .is_none()
        );
    }
    #[test]
    fn fixture_requires_new_ordered_xy_not_buttons_or_replay() {
        let now = Instant::now();
        let mut state = Provenance::default();
        let first = pointer(1, 0.2, 0.3);
        assert!(state.fixture(Some(first), 7, 9, true, now).is_none());
        assert!(state.fixture(Some(first), 7, 9, true, now).is_none());
        let mut click = pointer(2, 0.2, 0.3);
        click.buttons = 1;
        click.wheel_y = 120;
        assert!(state.fixture(Some(click), 7, 9, true, now).is_none());
        let next = pointer(3, 0.2, 0.4);
        assert_eq!(
            state.fixture(Some(next), 7, 9, true, now).unwrap().code(),
            0x100b
        );
        assert!(state.fixture(Some(next), 7, 9, true, now).is_none());
    }
    #[test]
    fn fixture_expiry_gaps_and_scope_changes_rebase() {
        let now = Instant::now();
        let mut state = Provenance::default();
        state.fixture(Some(pointer(1, 0.1, 0.1)), 7, 9, true, now);
        assert!(
            state
                .fixture(Some(pointer(3, 0.2, 0.2)), 7, 9, true, now)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(4, 0.3, 0.3)), 7, 10, true, now)
                .is_none()
        );
        assert!(state.fixture(None, 7, 10, true, now).is_none());
        assert!(
            state
                .fixture(Some(pointer(5, 0.4, 0.4)), 7, 10, true, now)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(6, 0.5, 0.5)), 7, 10, false, now)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(6, 0.5, 0.5)), 7, 10, true, now)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(7, 0.6, 0.6)), 7, 10, true, now)
                .is_some()
        );
    }
    #[test]
    fn fixture_scope_change_rebases_even_if_test_window_and_epochs_match() {
        let now = Instant::now();
        let mut state = Provenance::default();
        state.scope(5);
        state.fixture(Some(pointer(1, 0.1, 0.1)), 7, 9, true, now);
        state.scope(6); // real client moved/resized without changing focus
        assert!(
            state
                .fixture(Some(pointer(2, 0.2, 0.2)), 7, 9, true, now)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(3, 0.3, 0.3)), 7, 9, true, now)
                .is_some()
        );
    }

    #[test]
    fn fixture_lease_is_required_and_rechecked_after_mutex_wait() {
        let now = Instant::now();
        let mut state = Provenance::default();
        state.fixture(Some(pointer(1, 0.1, 0.1)), 7, 9, true, now);
        let mut n = state
            .fixture(Some(pointer(2, 0.2, 0.2)), 7, 9, true, now)
            .unwrap();
        assert!(!n.valid_at(now));
        n.fixture_deadline(now + Duration::from_millis(20));
        assert!(n.valid_at(now));
        // The same notification is invalid if native mutex acquisition waited.
        assert!(!n.valid_at(now + Duration::from_millis(20)));
    }

    #[test]
    fn stalled_fixture_transition_is_not_revived() {
        let now = Instant::now();
        let mut state = Provenance::default();
        state.fixture(Some(pointer(1, 0.1, 0.1)), 7, 9, true, now);
        let later = now + MAX_MOTION_AGE + Duration::from_millis(1);
        assert!(
            state
                .fixture(Some(pointer(2, 0.2, 0.2)), 7, 9, true, later)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(2, 0.2, 0.2)), 7, 9, true, later)
                .is_none()
        );
        assert!(
            state
                .fixture(Some(pointer(3, 0.3, 0.3)), 7, 9, true, later)
                .is_some()
        );
    }
}
