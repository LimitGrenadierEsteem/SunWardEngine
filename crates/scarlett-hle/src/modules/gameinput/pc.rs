//! PC input policy and host pointer state. The guest ABI remains GameInput v0.
//! Mouse positions are cumulative deltas, never Windows screen coordinates.
//! Reference: Microsoft GameInputMouseState, Appendix v0 (40 bytes on x64).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use super::{A, B, DOWN, LEFT, MouseState, RIGHT, UP};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Profile {
    #[default]
    Auto,
    Pc,
    Xbox,
    PlayStation,
}

impl Profile {
    pub(super) fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "pc" => Some(Self::Pc),
            "xbox" => Some(Self::Xbox),
            "playstation" => Some(Self::PlayStation),
            _ => None,
        }
    }
}

pub(super) fn profile() -> Profile {
    static PROFILE: LazyLock<Profile> = LazyLock::new(|| {
        let Some(raw) = std::env::var("SCARLETT_INPUT_PROFILE").ok() else {
            return Profile::Auto;
        };
        Profile::parse(&raw).unwrap_or_else(|| {
            tracing::warn!(value = %raw, "invalid PC input profile; using auto");
            Profile::Auto
        })
    });
    *PROFILE
}

static TEXT_ENTRY: AtomicU32 = AtomicU32::new(0);
static CAPTURE_EPOCH: AtomicU64 = AtomicU64::new(0);
// An activity notification may wait for a native mutex. This token permits a
// final lock-free scope check without taking INPUT under that native lock.
static ACTIVITY_SCOPE: AtomicU64 = AtomicU64::new(0);

pub(super) fn activity_scope_token() -> u64 {
    ACTIVITY_SCOPE.load(Ordering::Acquire)
}

fn change_activity_scope() {
    ACTIVITY_SCOPE.fetch_add(1, Ordering::AcqRel);
}

pub(super) fn capture_epoch() -> u64 {
    CAPTURE_EPOCH.load(Ordering::Acquire)
}
static NATIVE_MOUSE_READ: AtomicBool = AtomicBool::new(false);
static NATIVE_MOUSE_PREVIOUS: AtomicU64 = AtomicU64::new(0);
static NATIVE_MOUSE_UNTIL: AtomicU64 = AtomicU64::new(0);
static UI_TEXT_FOCUS_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Set only when the guest bridge has verified an actual editable text focus.
/// Native key/character readings stay enabled; controller emulation is suspended.
pub(super) fn set_ui_text_focus(active: bool) {
    UI_TEXT_FOCUS_UNTIL.store(
        if active {
            POINTER_CLOCK.elapsed().as_millis() as u64 + 5000
        } else {
            0
        },
        Ordering::Release,
    );
    if active {
        clear_menu();
    }
}

pub(super) fn ui_text_focused() -> bool {
    UI_TEXT_FOCUS_UNTIL.load(Ordering::Acquire) > POINTER_CLOCK.elapsed().as_millis() as u64
}
static POINTER_OWNER_UNTIL: AtomicU64 = AtomicU64::new(0);
static NATIVE_POINTER_OWNER_UNTIL: AtomicU64 = AtomicU64::new(0);
static NATIVE_POINTER_READY: AtomicBool = AtomicBool::new(false);
static POINTER_CLOCK: LazyLock<Instant> = LazyLock::new(Instant::now);

fn pointer_owned() -> bool {
    POINTER_OWNER_UNTIL.load(Ordering::Acquire) > POINTER_CLOCK.elapsed().as_millis() as u64
}

/// A validated guest UI target renews ownership on each Advance. The timeout
/// releases a disappeared target even if its teardown callback is missed.
pub(super) fn set_pointer_owner(active: bool) {
    let now = POINTER_CLOCK.elapsed().as_millis() as u64;
    let until = if active { now + 5000 } else { 0 };
    let previous = POINTER_OWNER_UNTIL.swap(until, Ordering::AcqRel);
    // Reacquiring an expired lease is a new ownership transition too.
    if previous <= now || !active {
        clear_menu();
    }
}

/// Native menus own mouse buttons while wheel scrolling continues to use the
/// verified bounded D-pad fallback until native wheel units are validated.
fn native_pointer_claimed(ready: bool, lease_until: u64, now: u64) -> bool {
    ready || lease_until > now
}

fn native_pointer_owned() -> bool {
    native_pointer_claimed(
        NATIVE_POINTER_READY.load(Ordering::Acquire),
        NATIVE_POINTER_OWNER_UNTIL.load(Ordering::Acquire),
        POINTER_CLOCK.elapsed().as_millis() as u64,
    )
}

/// The native installer calls this only after successful native-on installation,
/// before guest execution. PC profile is fixed for the process. The readiness
/// claim closes the first-click race before an update can establish its lease.
pub(super) fn mark_native_pointer_ready() {
    NATIVE_POINTER_READY.store(true, Ordering::Release);
    input().menu.discard_buttons(A | B);
}

pub(super) fn set_native_pointer_owner(active: bool) {
    let now = POINTER_CLOCK.elapsed().as_millis() as u64;
    let until = if active { now + 5000 } else { 0 };
    let previous = NATIVE_POINTER_OWNER_UNTIL.swap(until, Ordering::AcqRel);
    if (active && previous <= now) || (!active && previous > now) {
        let mut input = input();
        input.menu.discard_buttons(A | B);
        if !active {
            // A held native click cannot become a fallback click on release.
            input.armed = false;
        }
    }
}

/// Printable characters committed by the host message queue. This is separate
/// from held GameInput keys: the console title ignores their code_point field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct CharSnapshot {
    pub sequence: u64,
    pub epoch: u64,
    /// Latest pointer sequence at character commit, captured under INPUT's
    /// mutex. This preserves click-versus-type ordering across the two rings.
    pub pointer_sequence: u64,
    pub scalar: u32,
}

#[derive(Default)]
struct Characters {
    sequence: u64,
    epoch: u64,
    window: usize,
    high_surrogate: Option<(u16, u16)>,
    history: VecDeque<CharSnapshot>,
}

impl Characters {
    const CAPACITY: usize = 128;

    fn reset(&mut self, epoch: u64) {
        self.epoch = epoch;
        self.window = 0;
        self.high_surrogate = None;
        self.history.clear();
    }

    fn push(&mut self, scalar: u32, repeat: u16, pointer_sequence: u64) {
        // Enter, Backspace, Tab, and other controls are already delivered by the
        // guest key-event path; forwarding them again would duplicate actions.
        if char::from_u32(scalar).is_none_or(char::is_control) {
            return;
        }
        for _ in 0..usize::from(repeat.max(1)).min(Self::CAPACITY) {
            self.sequence = self.sequence.wrapping_add(1);
            if self.history.len() == Self::CAPACITY {
                self.history.pop_front();
            }
            self.history.push_back(CharSnapshot {
                sequence: self.sequence,
                epoch: self.epoch,
                pointer_sequence,
                scalar,
            });
        }
    }

    fn message(
        &mut self,
        window: usize,
        epoch: u64,
        scalar: u32,
        utf32: bool,
        repeat: u16,
        pointer_sequence: u64,
    ) {
        if self.window != window || self.epoch != epoch {
            self.reset(epoch);
            self.window = window;
        }
        // WM_UNICHAR's capability query is not a character and must not disturb
        // a pending UTF-16 pair.
        if utf32 && scalar == 0xffff {
            return;
        }
        if utf32 {
            self.high_surrogate = None;
            self.push(scalar, repeat, pointer_sequence);
            return;
        }
        let Ok(unit) = u16::try_from(scalar) else {
            self.high_surrogate = None;
            return;
        };
        match unit {
            0xd800..=0xdbff => self.high_surrogate = Some((unit, repeat.max(1))),
            0xdc00..=0xdfff => {
                if let Some((high, high_repeat)) = self.high_surrogate.take() {
                    let scalar =
                        0x10000 + ((u32::from(high) - 0xd800) << 10) + (u32::from(unit) - 0xdc00);
                    self.push(scalar, high_repeat.min(repeat.max(1)), pointer_sequence);
                }
            }
            _ => {
                // A malformed/unpaired surrogate is discarded, never exposed
                // to the guest as an invalid Unicode scalar.
                self.high_surrogate = None;
                self.push(u32::from(unit), repeat, pointer_sequence);
            }
        }
    }

    fn events(&self, after_sequence: u64) -> Vec<CharSnapshot> {
        self.history
            .iter()
            .filter(|event| event.sequence > after_sequence)
            .copied()
            .collect()
    }
}

pub(super) fn char_events(after_sequence: u64) -> Vec<CharSnapshot> {
    input().characters.events(after_sequence)
}

pub(super) fn latest_char_sequence() -> u64 {
    input().characters.sequence
}

/// The console window class has no default cursor. PC menus need a visible
/// pointer from the first frame, before mouse look has ever been toggled.
#[cfg(windows)]
pub(crate) fn should_show_pointer() -> bool {
    profile() == Profile::Pc && !super::cursor_locked()
}

/// Called after handle_window_message by lifecycle. Consuming WM_UNICHAR keeps
/// DefWindowProc from synthesizing a second WM_CHAR for the same input.
/// WM_CHAR itself remains forwarded through CallWindowProcW.
#[cfg(windows)]
pub(crate) fn unicode_message_result(message: u32, wparam: usize) -> Option<isize> {
    use windows_sys::Win32::UI::WindowsAndMessaging::WM_UNICHAR;
    (message == WM_UNICHAR && profile() == Profile::Pc).then_some(if wparam == 0xffff {
        1
    } else {
        0
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PointerSnapshot {
    pub sequence: u64,
    pub epoch: u64,
    pub window: usize,
    /// Normalized client coordinates, independent of the game's viewport size.
    pub x: f32,
    pub y: f32,
    pub width: u32,
    pub height: u32,
    pub buttons: u32,
    pub wheel_x: i64,
    pub wheel_y: i64,
}

pub(super) fn pointer_snapshot() -> Option<PointerSnapshot> {
    input().pointer
}

/// Non-consuming history: different guest movies must not drain one another's
/// input. The selected UI target tracks the last sequence it handled.
pub(super) fn pointer_events(after_sequence: u64) -> Vec<PointerSnapshot> {
    input()
        .pointer_history
        .iter()
        .filter(|event| event.sequence > after_sequence)
        .copied()
        .collect()
}

pub(super) fn focus_epoch() -> u64 {
    input().focus_epoch
}

pub(super) fn publish_pointer(
    context: Option<MouseContext>,
    position: (i32, i32),
    buttons: u32,
    physical_buttons: u32,
) {
    input().publish_pointer(context, position, buttons, physical_buttons);
}

pub(super) fn text_entry_active() -> bool {
    TEXT_ENTRY.load(Ordering::Acquire) != 0
}

pub(crate) struct TextEntryGuard;

pub(crate) fn begin_text_entry() -> TextEntryGuard {
    TEXT_ENTRY.fetch_add(1, Ordering::AcqRel);
    CAPTURE_EPOCH.fetch_add(1, Ordering::AcqRel);
    input().reset_focus();
    #[cfg(windows)]
    {
        super::CURSOR_LOCKED.store(false, Ordering::Release);
        super::LOOK_ACTIVE.store(false, Ordering::Release);
    }
    TextEntryGuard
}

impl Drop for TextEntryGuard {
    fn drop(&mut self) {
        TEXT_ENTRY.fetch_sub(1, Ordering::AcqRel);
        CAPTURE_EPOCH.fetch_add(1, Ordering::AcqRel);
        // The release click in a modal dialog must never confirm a game menu.
        input().reset_focus();
    }
}

pub(super) fn native_mouse_read() {
    if !NATIVE_MOUSE_READ.swap(true, Ordering::AcqRel) {
        tracing::info!("guest consumed native GameInput v0 mouse state");
    }
    let now = POINTER_CLOCK.elapsed().as_millis() as u64 + 1;
    let previous = NATIVE_MOUSE_PREVIOUS.swap(now, Ordering::AcqRel);
    // One capabilities probe is not proof of mouse-driven menu input. Only
    // repeated consumption temporarily suppresses controller-click emulation.
    if previous != 0 && now.saturating_sub(previous) < 1000 {
        NATIVE_MOUSE_UNTIL.store(now + 1000, Ordering::Release);
        clear_menu();
    }
}

pub(super) fn native_mouse_consumed() -> bool {
    NATIVE_MOUSE_UNTIL.load(Ordering::Acquire) > POINTER_CLOCK.elapsed().as_millis() as u64 + 1
}

/// Decodes the first Unicode scalar returned by ToUnicodeEx. Negative counts
/// identify a dead key, whose spacing character is still useful to the title.
pub(super) fn unicode_scalar(result: i32, text: &[u16]) -> (u32, bool) {
    if result == 0 || text.is_empty() {
        return (0, false);
    }
    let count = (result.unsigned_abs() as usize).min(text.len());
    let scalar = char::decode_utf16(text[..count].iter().copied())
        .next()
        .and_then(Result::ok)
        .map_or(0, u32::from);
    (scalar, result < 0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MouseContext {
    pub window: usize,
    pub rect: [i32; 4],
    pub epoch: u64,
}

pub(super) const HOST_MOTION_FRESHNESS: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, Debug)]
pub(super) struct HostPointerMotion {
    pub serial: u64,
    pub context: MouseContext,
    pub capture_epoch: u64,
    pub axes: u8,
    pub observed: Instant,
}

#[derive(Default)]
struct HostMotion {
    last: Option<(MouseContext, u64, (i32, i32), Instant)>,
    latest: Option<HostPointerMotion>,
    serial: u64,
}

impl HostMotion {
    fn reset(&mut self) -> bool {
        let existed = self.last.take().is_some() || self.latest.is_some();
        self.latest = None;
        existed
    }

    /// Only the real GetCursorPos polling path calls this. Window messages,
    /// fixture rows, native Frames and coordinate replay cannot stamp motion.
    /// A true result marks a changed or interrupted scope, not activity.
    fn sample(
        &mut self,
        context: Option<MouseContext>,
        position: (i32, i32),
        capture: u64,
        now: Instant,
    ) -> bool {
        let Some(context) = context.filter(|c| {
            c.window != 0
                && (c.rect[0]..c.rect[2]).contains(&position.0)
                && (c.rect[1]..c.rect[3]).contains(&position.1)
        }) else {
            return self.reset();
        };
        let previous = self.last.replace((context, capture, position, now));
        let Some((old_context, old_capture, old_position, observed)) = previous else {
            self.latest = None;
            return true;
        };
        if old_context != context
            || old_capture != capture
            || now
                .checked_duration_since(observed)
                .is_none_or(|gap| gap > HOST_MOTION_FRESHNESS)
        {
            self.latest = None;
            return true;
        }
        let axes =
            u8::from(position.0 != old_position.0) | (u8::from(position.1 != old_position.1) << 1);
        if axes != 0 {
            let Some(serial) = self.serial.checked_add(1) else {
                self.latest = None;
                return false;
            };
            self.serial = serial;
            self.latest = Some(HostPointerMotion {
                serial,
                context,
                capture_epoch: capture,
                axes,
                observed: now,
            });
        }
        false
    }
}

pub(super) fn host_pointer_motion() -> Option<HostPointerMotion> {
    input().motion.latest
}

/// Maintains the v0 cumulative counters while rebasing at focus, client or
/// capture changes. A held button never becomes a new click on refocus.
#[derive(Default)]
pub(super) struct NativeMouse {
    state: MouseState,
    context: Option<MouseContext>,
    position: Option<(i32, i32)>,
    previous_buttons: u32,
    captured_buttons: u32,
}

impl NativeMouse {
    pub(super) fn sample(
        &mut self,
        context: Option<MouseContext>,
        position: (i32, i32),
        down: u32,
        wheels: (i64, i64),
    ) -> MouseState {
        self.state.wheel_x = wheels.0;
        self.state.wheel_y = wheels.1;
        if context.is_none() {
            self.context = None;
            self.position = None;
            self.previous_buttons = down;
            self.captured_buttons = 0;
            self.state.buttons = 0;
            return self.state;
        }
        if self.context != context {
            self.context = context;
            self.position = Some(position);
            self.previous_buttons = down;
            self.captured_buttons = 0;
        } else {
            if let Some(previous) = self.position.replace(position) {
                self.state.position_x = self
                    .state
                    .position_x
                    .saturating_add(i64::from(position.0) - i64::from(previous.0));
                self.state.position_y = self
                    .state
                    .position_y
                    .saturating_add(i64::from(position.1) - i64::from(previous.1));
            }
            self.captured_buttons &= down;
            self.captured_buttons |= down & !self.previous_buttons;
            self.previous_buttons = down;
        }
        self.state.buttons = self.captured_buttons & 0x1f;
        self.state
    }
}

#[derive(Clone, Copy, Debug)]
enum Pulse {
    Idle,
    Press {
        buttons: u32,
        observed: bool,
        since: Instant,
        minimum_timestamp: u64,
    },
    Release {
        buttons: u32,
        observed: bool,
        since: Instant,
        minimum_timestamp: u64,
    },
}

impl Default for Pulse {
    fn default() -> Self {
        Self::Idle
    }
}

/// Each event stays pressed until consumed by the guest, followed by a consumed
/// release. This preserves short clicks even when a game frame takes 200 ms.
#[derive(Default)]
struct MenuQueue {
    pending: VecDeque<u32>,
    pulse: Pulse,
}

impl MenuQueue {
    const MAX_PENDING: usize = 16;
    const STALE: Duration = Duration::from_secs(1);

    fn clear(&mut self) {
        self.pending.clear();
        self.pulse = Pulse::Idle;
    }

    fn discard_buttons(&mut self, mask: u32) {
        self.pending.retain_mut(|buttons| {
            *buttons &= !mask;
            *buttons != 0
        });
        match self.pulse {
            Pulse::Press { buttons, .. } | Pulse::Release { buttons, .. }
                if buttons & mask != 0 =>
            {
                self.pulse = Pulse::Idle;
            }
            _ => {}
        }
    }

    fn push(&mut self, buttons: u32) {
        if buttons != 0 && self.pending.len() < Self::MAX_PENDING {
            self.pending.push_back(buttons);
        }
    }

    fn observe(&mut self, buttons: u32, reading_timestamp: u64) {
        match &mut self.pulse {
            Pulse::Press {
                buttons: wanted,
                observed,
                minimum_timestamp,
                ..
            } => {
                *observed |=
                    reading_timestamp >= *minimum_timestamp && buttons & *wanted == *wanted;
            }
            Pulse::Release {
                buttons: wanted,
                observed,
                minimum_timestamp,
                ..
            } => {
                *observed |= reading_timestamp >= *minimum_timestamp && buttons & *wanted == 0;
            }
            Pulse::Idle => {}
        }
    }

    fn step(&mut self, now: Instant) -> u32 {
        match self.pulse {
            Pulse::Press {
                buttons,
                observed,
                since,
                ..
            } if observed || now.saturating_duration_since(since) >= Self::STALE => {
                if !observed {
                    self.pending.clear();
                }
                self.pulse = Pulse::Release {
                    buttons,
                    observed: false,
                    since: now,
                    minimum_timestamp: super::now(),
                };
                return 0;
            }
            Pulse::Release {
                observed, since, ..
            } if observed || now.saturating_duration_since(since) >= Self::STALE => {
                if !observed {
                    self.pending.clear();
                }
                self.pulse = Pulse::Idle;
            }
            _ => {}
        }
        if matches!(self.pulse, Pulse::Idle)
            && let Some(buttons) = self.pending.pop_front()
        {
            self.pulse = Pulse::Press {
                buttons,
                observed: false,
                since: now,
                minimum_timestamp: super::now(),
            };
        }
        match self.pulse {
            Pulse::Press { buttons, .. } => buttons,
            _ => 0,
        }
    }
}

#[derive(Default)]
struct WindowInput {
    window: usize,
    hooked_window: usize,
    active: bool,
    armed: bool,
    down: u32,
    wheel_x: i64,
    wheel_y: i64,
    detent_x: i32,
    detent_y: i32,
    menu: MenuQueue,
    keyboard: Option<(usize, [u8; 256], usize)>,
    characters: Characters,
    focus_epoch: u64,
    pointer: Option<PointerSnapshot>,
    pointer_history: VecDeque<PointerSnapshot>,
    pointer_sequence: u64,
    motion: HostMotion,
    pointer_armed: bool,
    pointer_buttons: u32,
}

impl WindowInput {
    fn publish_pointer(
        &mut self,
        context: Option<MouseContext>,
        position: (i32, i32),
        buttons: u32,
        physical_buttons: u32,
    ) {
        if self
            .motion
            .sample(context, position, capture_epoch(), Instant::now())
        {
            change_activity_scope();
        }
        let Some(context) = context else {
            self.invalidate_pointer();
            return;
        };
        self.pointer_armed |= physical_buttons == 0;
        // The UI thread may dispatch WM_BUTTON messages after the input worker
        // has already observed a complete short physical click. Once hooked,
        // only those messages own button transitions in the UI event ring.
        // Native GameInput readings remain independently polled.
        if self.hooked_window != context.window {
            self.pointer_buttons = buttons;
        }
        self.record_pointer(
            context.window,
            context.rect,
            position.0 - context.rect[0],
            position.1 - context.rect[1],
            self.pointer_buttons,
        );
    }

    fn button_message(
        &mut self,
        window: usize,
        rect: [i32; 4],
        position: (i32, i32),
        bit: u32,
        released: bool,
        eligible: bool,
        menu_enabled: bool,
    ) {
        if self.window == window {
            if released {
                self.down &= !bit;
            } else {
                if eligible && self.down & bit == 0 && menu_enabled {
                    self.press(bit);
                }
                self.down |= bit;
            }
        }
        if eligible && self.pointer_armed {
            if released {
                self.pointer_buttons &= !bit;
            } else {
                self.pointer_buttons |= bit;
            }
            self.record_pointer(window, rect, position.0, position.1, self.pointer_buttons);
        }
    }

    fn record_character(&mut self, window: usize, scalar: u32, utf32: bool, repeat: u16) {
        self.characters.message(
            window,
            self.focus_epoch,
            scalar,
            utf32,
            repeat,
            self.pointer_sequence,
        );
    }

    fn invalidate_pointer(&mut self) {
        if self.motion.reset() || self.pointer.is_some() {
            change_activity_scope();
        }
        // Leaving the client area changes pointer availability, not keyboard
        // focus. Keep the focus epoch stable for an in-progress character pair.
        self.pointer = None;
        self.pointer_history.clear();
        self.pointer_armed = false;
        self.pointer_buttons = 0;
    }

    fn reset_focus(&mut self) {
        self.clear_menu();
        self.invalidate_pointer();
        self.focus_epoch = self.focus_epoch.wrapping_add(1);
        change_activity_scope();
        self.keyboard = None;
        self.characters.reset(self.focus_epoch);
    }

    fn record_pointer(&mut self, window: usize, rect: [i32; 4], x: i32, y: i32, buttons: u32) {
        let width = rect[2] - rect[0];
        let height = rect[3] - rect[1];
        if width <= 0 || height <= 0 || !(0..width).contains(&x) || !(0..height).contains(&y) {
            return;
        }
        let mut snapshot = PointerSnapshot {
            sequence: self.pointer_sequence,
            epoch: self.focus_epoch,
            window,
            x: x as f32 / width as f32,
            y: y as f32 / height as f32,
            width: width as u32,
            height: height as u32,
            buttons: buttons & 0x1f,
            wheel_x: self.wheel_x,
            wheel_y: self.wheel_y,
        };
        if self.pointer == Some(snapshot) {
            return;
        }
        self.pointer_sequence = self.pointer_sequence.wrapping_add(1);
        snapshot.sequence = self.pointer_sequence;
        self.pointer = Some(snapshot);
        if self.pointer_history.len() == 256 {
            self.pointer_history.pop_front();
        }
        self.pointer_history.push_back(snapshot);
    }

    fn clear_menu(&mut self) {
        self.active = false;
        self.armed = false;
        self.down = 0;
        self.detent_x = 0;
        self.detent_y = 0;
        self.menu.clear();
    }

    fn poll_menu(&mut self, window: usize, eligible: bool, down: u32, now: Instant) -> u32 {
        if !eligible || self.window != window {
            self.clear_menu();
            self.window = window;
            self.down = down;
            if !eligible {
                return 0;
            }
        }
        self.active = true;
        // Arm only after every relevant button has been released.
        if !self.armed {
            self.armed = down == 0;
            self.down = down;
            return 0;
        }
        // Fallback windows without lifecycle's hook still work by polling.
        if self.hooked_window != window {
            self.press(down & !self.down);
            self.down = down;
        }
        self.menu.step(now)
    }

    fn press(&mut self, pressed: u32) {
        self.press_with_ownership(pressed, native_pointer_owned());
    }

    fn press_with_ownership(&mut self, pressed: u32, native_owned: bool) {
        if !self.active || !self.armed || native_owned {
            return;
        }
        if pressed & 1 != 0 {
            self.menu.push(A);
        }
        if pressed & 2 != 0 {
            self.menu.push(B);
        }
    }

    fn wheel(&mut self, horizontal: bool, delta: i32, eligible: bool) {
        if !eligible {
            return;
        }
        if horizontal {
            self.wheel_x = self.wheel_x.saturating_add(i64::from(delta));
        } else {
            self.wheel_y = self.wheel_y.saturating_add(i64::from(delta));
        }
        if !self.active || !self.armed {
            return;
        }
        let total = if horizontal {
            &mut self.detent_x
        } else {
            &mut self.detent_y
        };
        *total = total.saturating_add(delta);
        let steps = (*total / 120).clamp(-16, 16);
        *total %= 120;
        let positive = if horizontal { RIGHT } else { UP };
        let negative = if horizontal { LEFT } else { DOWN };
        for _ in 0..steps.unsigned_abs() {
            self.menu.push(if steps > 0 { positive } else { negative });
        }
    }
}

static INPUT: LazyLock<Mutex<WindowInput>> = LazyLock::new(|| Mutex::new(WindowInput::default()));

fn input() -> std::sync::MutexGuard<'static, WindowInput> {
    INPUT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) fn clear_menu() {
    input().clear_menu();
}

pub(super) fn menu_buttons(window: usize, eligible: bool, down: u32, now: Instant) -> u32 {
    input().poll_menu(
        window,
        eligible
            && !text_entry_active()
            && !ui_text_focused()
            && !native_mouse_consumed()
            && !pointer_owned(),
        down,
        now,
    )
}

pub(super) fn observe_pad(buttons: u32, reading_timestamp: u64) {
    input().menu.observe(buttons, reading_timestamp);
}

pub(super) fn wheels() -> (i64, i64) {
    let input = input();
    (input.wheel_x, input.wheel_y)
}

#[cfg(windows)]
pub(super) fn keyboard_state(window: usize) -> Option<([u8; 256], usize)> {
    input()
        .keyboard
        .filter(|(owner, _, _)| *owner == window)
        .map(|(_, state, layout)| (state, layout))
}

/// Non-consuming window hook. It sees quick click edges and both wheel axes;
/// the guest's original window procedure continues receiving every message.
#[cfg(windows)]
pub(crate) fn handle_window_message(
    hwnd: windows_sys::Win32::Foundation::HWND,
    message: u32,
    wparam: usize,
    lparam: isize,
) {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyboardLayout, GetKeyboardState};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowInfo, GetWindowThreadProcessId, WINDOWINFO, WM_ACTIVATEAPP,
        WM_CAPTURECHANGED, WM_CHAR, WM_INPUTLANGCHANGE, WM_KEYDOWN, WM_KEYUP, WM_KILLFOCUS,
        WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDBLCLK, WM_MBUTTONDOWN,
        WM_MBUTTONUP, WM_MOUSEHWHEEL, WM_MOUSEWHEEL, WM_NCDESTROY, WM_RBUTTONDBLCLK,
        WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SETFOCUS, WM_SYSKEYDOWN, WM_SYSKEYUP, WM_UNICHAR,
        WM_XBUTTONDBLCLK, WM_XBUTTONDOWN, WM_XBUTTONUP,
    };
    let mut input = input();
    // Ignore background helper-window traffic when deciding which foreground
    // window has an authoritative message stream.
    if unsafe { GetForegroundWindow() == hwnd } {
        input.hooked_window = hwnd as usize;
    }
    if matches!(message, WM_KILLFOCUS | WM_CAPTURECHANGED | WM_NCDESTROY)
        || (message == WM_ACTIVATEAPP && wparam == 0)
        || message == WM_SETFOCUS
    {
        input.reset_focus();
    }
    if matches!(
        message,
        WM_KEYDOWN
            | WM_KEYUP
            | WM_SYSKEYDOWN
            | WM_SYSKEYUP
            | WM_CHAR
            | WM_SETFOCUS
            | WM_INPUTLANGCHANGE
    ) {
        let mut state = [0u8; 256];
        // SAFETY: called on our UI thread, with a full keyboard output buffer.
        unsafe {
            if GetKeyboardState(state.as_mut_ptr()) != 0 {
                let thread = GetWindowThreadProcessId(hwnd, std::ptr::null_mut());
                input.keyboard = Some((hwnd as usize, state, GetKeyboardLayout(thread) as usize));
            }
        }
    }
    if message == WM_CHAR || message == WM_UNICHAR {
        // lifecycle installs this callback with SetWindowLongPtrW, so Windows
        // delivers UTF-16 WM_CHAR even when the original title class was ANSI.
        // CallWindowProcW performs any conversion needed for the original proc.
        let eligible = unsafe { GetForegroundWindow() == hwnd }
            && profile() == Profile::Pc
            && !text_entry_active()
            && !super::cursor_locked();
        let epoch = input.focus_epoch;
        if eligible {
            if let Ok(scalar) = u32::try_from(wparam) {
                input.record_character(
                    hwnd as usize,
                    scalar,
                    message == WM_UNICHAR,
                    (lparam as u16).max(1),
                );
            }
        } else {
            input.characters.reset(epoch);
        }
        return;
    }
    if !matches!(
        message,
        WM_LBUTTONDOWN
            | WM_LBUTTONDBLCLK
            | WM_LBUTTONUP
            | WM_RBUTTONDOWN
            | WM_RBUTTONDBLCLK
            | WM_RBUTTONUP
            | WM_MBUTTONDOWN
            | WM_MBUTTONDBLCLK
            | WM_MBUTTONUP
            | WM_XBUTTONDOWN
            | WM_XBUTTONDBLCLK
            | WM_XBUTTONUP
            | WM_MOUSEWHEEL
            | WM_MOUSEHWHEEL
    ) {
        return;
    }
    let mut info = WINDOWINFO {
        cbSize: size_of::<WINDOWINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: read-only queries of the window that delivered this message.
    let foreground =
        unsafe { GetForegroundWindow() == hwnd && GetWindowInfo(hwnd, &mut info) != 0 };
    let rect = [
        info.rcClient.left,
        info.rcClient.top,
        info.rcClient.right,
        info.rcClient.bottom,
    ];
    let is_wheel = message == WM_MOUSEWHEEL || message == WM_MOUSEHWHEEL;
    // Button messages contain client coordinates, wheel messages screen coordinates.
    // Use event coordinates so a click is not displaced by later cursor movement.
    let x = (lparam as u16 as i16) as i32 - if is_wheel { rect[0] } else { 0 };
    let y = ((lparam as usize >> 16) as u16 as i16) as i32 - if is_wheel { rect[1] } else { 0 };
    let eligible = foreground
        && (0..rect[2] - rect[0]).contains(&x)
        && (0..rect[3] - rect[1]).contains(&y)
        && !text_entry_active()
        && !super::cursor_locked();
    if is_wheel {
        let delta = ((wparam >> 16) as u16 as i16) as i32;
        input.wheel(message == WM_MOUSEHWHEEL, delta, eligible);
        if eligible && input.pointer_armed {
            let buttons = input.pointer_buttons;
            input.record_pointer(hwnd as usize, rect, x, y, buttons);
        }
        return;
    }
    let bit = match message {
        WM_LBUTTONDOWN | WM_LBUTTONDBLCLK | WM_LBUTTONUP => 1,
        WM_RBUTTONDOWN | WM_RBUTTONDBLCLK | WM_RBUTTONUP => 2,
        WM_MBUTTONDOWN | WM_MBUTTONDBLCLK | WM_MBUTTONUP => 4,
        _ if (wparam >> 16) as u16 == 1 => 8,
        _ => 16,
    };
    let released = matches!(
        message,
        WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP | WM_XBUTTONUP
    );
    input.button_message(
        hwnd as usize,
        rect,
        (x, y),
        bit,
        released,
        eligible,
        !pointer_owned() && !native_mouse_consumed(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_native_route_owns_first_free_pointer_click_before_any_lease() {
        let now = Instant::now();
        let mut input = WindowInput::default();
        input.poll_menu(1, true, 0, now);
        // There has been no native update: the lease is still zero. A failed
        // install or probe leaves ready=false and normal fallback available.
        input.press_with_ownership(1, native_pointer_claimed(false, 0, 100));
        assert_eq!(input.menu.step(now), A);
        input.menu.clear();
        // Successful installation suppresses both confirm/back immediately.
        input.press_with_ownership(3, native_pointer_claimed(true, 0, 100));
        assert_eq!(input.menu.step(now), 0);
        assert!(input.menu.pending.is_empty());
        // Ownership does not suppress the independently validated wheel path.
        input.wheel(false, 120, true);
        assert_eq!(input.menu.step(now), UP);
        assert!(!native_pointer_claimed(false, 50, 100));
        assert!(native_pointer_claimed(false, 150, 100));
    }

    #[test]
    fn native_click_ownership_preserves_wheel_fallback() {
        let now = Instant::now();
        let mut queue = MenuQueue::default();
        queue.push(A);
        queue.push(UP);
        queue.push(B);
        queue.push(DOWN);
        queue.discard_buttons(A | B);
        assert_eq!(queue.step(now), UP);
        assert_eq!(
            queue.pending.iter().copied().collect::<Vec<_>>(),
            vec![DOWN]
        );
    }

    #[test]
    fn native_click_ownership_cancels_an_active_confirm_pulse() {
        let now = Instant::now();
        let mut queue = MenuQueue::default();
        queue.push(A);
        queue.push(UP);
        assert_eq!(queue.step(now), A);
        queue.discard_buttons(A | B);
        assert_eq!(queue.step(now), UP);
    }

    #[test]
    fn delayed_window_messages_do_not_duplicate_a_polled_quick_click() {
        let now = Instant::now();
        let rect = [0, 0, 800, 600];
        let context = Some(MouseContext {
            window: 1,
            rect,
            epoch: 0,
        });
        let mut input = WindowInput {
            hooked_window: 1,
            ..Default::default()
        };
        input.publish_pointer(context, (200, 200), 0, 0);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        // The worker observes a complete click before the UI dispatches it.
        input.publish_pointer(context, (200, 200), 1, 1);
        assert_eq!(input.poll_menu(1, true, 1, now), 0);
        input.publish_pointer(context, (200, 200), 0, 0);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        assert_eq!(input.pointer_history.len(), 1);
        // The actual queued messages create exactly one pair and one menu action.
        input.button_message(1, rect, (200, 200), 1, false, true, true);
        input.publish_pointer(context, (200, 200), 0, 0);
        assert_eq!(input.poll_menu(1, true, 0, now), A);
        assert_eq!(input.down, 1);
        assert_eq!(input.pointer.unwrap().buttons, 1);
        input.button_message(1, rect, (200, 200), 1, true, true, true);
        assert_eq!(
            input
                .pointer_history
                .iter()
                .map(|p| p.buttons)
                .collect::<Vec<_>>(),
            [0, 1, 0]
        );
        input.menu.observe(A, u64::MAX);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        input.menu.observe(0, u64::MAX);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        assert!(input.menu.pending.is_empty());

        // A different interleaving must not lose WM_DOWN just because a
        // physical-down poll ran first, nor invent an early release.
        input.publish_pointer(context, (200, 200), 1, 1);
        assert_eq!(input.poll_menu(1, true, 1, now), 0);
        input.button_message(1, rect, (200, 200), 1, false, true, true);
        assert_eq!(input.poll_menu(1, true, 1, now), A);
        input.publish_pointer(context, (200, 200), 0, 0);
        assert_eq!(input.poll_menu(1, true, 0, now), A);
        assert_eq!(input.down, 1);
        input.button_message(1, rect, (200, 200), 1, true, true, true);
        assert_eq!(input.down, 0);
        input.menu.observe(A, u64::MAX);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        input.menu.observe(0, u64::MAX);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        assert!(input.menu.pending.is_empty());
    }

    #[test]
    fn committed_characters_retain_their_order_relative_to_focus_clicks() {
        let mut input = WindowInput::default();
        let rect = [0, 0, 800, 600];
        input.record_pointer(1, rect, 100, 100, 0);
        let before_click = input.pointer_sequence;
        input.record_character(1, b'a' as u32, false, 1);
        input.record_pointer(1, rect, 200, 200, 1);
        input.record_pointer(1, rect, 200, 200, 0);
        let after_click = input.pointer_sequence;
        input.record_character(1, 0xd83d, false, 1);
        input.record_character(1, 0xde00, false, 1);
        let events = input.characters.events(0);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].pointer_sequence, before_click);
        assert_eq!(events[1].pointer_sequence, after_click);
        assert_eq!(events[1].scalar, 0x1f600);
        assert!(before_click < after_click);
        input.invalidate_pointer();
        input.record_character(1, b'b' as u32, false, 1);
        assert_eq!(
            input.characters.events(0).last().unwrap().pointer_sequence,
            after_click
        );
    }

    #[test]
    fn committed_characters_pair_utf16_and_accept_valid_utf32() {
        let mut chars = Characters::default();
        chars.message(1, 7, 0x61, false, 1, 0);
        chars.message(1, 7, 0x044f, false, 1, 0);
        chars.message(1, 7, 0xd83d, false, 1, 0);
        assert_eq!(chars.history.len(), 2);
        chars.message(1, 7, 0xde00, false, 1, 0);
        chars.message(1, 7, 0x1f642, true, 1, 0);
        assert_eq!(
            chars
                .events(0)
                .iter()
                .map(|event| event.scalar)
                .collect::<Vec<_>>(),
            [0x61, 0x044f, 0x1f600, 0x1f642]
        );
        assert!(chars.events(0).iter().all(|event| event.epoch == 7));
        assert_eq!(chars.events(2).len(), 2);
        assert_eq!(chars.events(2).len(), 2); // reading is non-consuming
    }

    #[test]
    fn character_controls_probes_and_malformed_surrogates_do_not_duplicate_input() {
        let mut chars = Characters::default();
        for scalar in [0, 8, 9, 13, 0x1b, 0x7f] {
            chars.message(1, 1, scalar, false, 1, 0);
        }
        chars.message(1, 1, 0xffff, true, 1, 0);
        chars.message(1, 1, 0xdc00, false, 1, 0);
        chars.message(1, 1, 0xd800, false, 1, 0);
        chars.message(1, 1, 0x62, false, 1, 0);
        chars.message(1, 1, 0xdfff, true, 1, 0);
        chars.message(1, 1, 0x110000, true, 1, 0);
        assert_eq!(
            chars
                .events(0)
                .iter()
                .map(|event| event.scalar)
                .collect::<Vec<_>>(),
            [0x62]
        );
    }

    #[test]
    fn focus_or_modal_reset_discards_characters_and_pending_surrogate() {
        let mut chars = Characters::default();
        chars.message(1, 3, 0x61, false, 1, 0);
        chars.message(1, 3, 0xd83d, false, 1, 0);
        let previous_sequence = chars.sequence;
        chars.reset(4);
        chars.message(1, 4, 0xde00, false, 1, 0);
        assert!(chars.events(0).is_empty());
        chars.message(1, 4, 0x62, false, 1, 0);
        assert!(chars.history[0].sequence > previous_sequence);
        assert_eq!(chars.history[0].epoch, 4);
        chars.message(2, 4, 0x63, false, 1, 0);
        assert_eq!(
            chars
                .events(0)
                .iter()
                .map(|event| event.scalar)
                .collect::<Vec<_>>(),
            [0x63]
        );
    }

    #[test]
    fn character_repeat_and_history_are_bounded() {
        let mut chars = Characters::default();
        chars.message(1, 1, 0x61, false, 3, 0);
        assert_eq!(chars.history.len(), 3);
        chars.message(1, 1, 0x62, true, u16::MAX, 0);
        assert_eq!(chars.history.len(), Characters::CAPACITY);
        assert!(chars.history.iter().all(|event| event.scalar == 0x62));
        let last = chars.sequence;
        assert!(chars.events(last).is_empty());
    }

    #[test]
    fn profiles_are_explicit_and_unknown_values_are_rejected() {
        assert_eq!(Profile::parse(" PC "), Some(Profile::Pc));
        assert_eq!(Profile::parse("playStation"), Some(Profile::PlayStation));
        assert_eq!(Profile::parse("xbox"), Some(Profile::Xbox));
        assert_eq!(Profile::parse("auto"), Some(Profile::Auto));
        assert_eq!(Profile::parse("keyboard"), None);
        assert_eq!(Profile::parse(""), None);
    }

    #[test]
    fn unicode_translation_handles_surrogates_dead_keys_and_invalid_output() {
        assert_eq!(unicode_scalar(1, &[b'A' as u16]), (65, false));
        assert_eq!(unicode_scalar(1, &[0x044f]), (0x044f, false));
        assert_eq!(unicode_scalar(2, &[0xd83d, 0xde00]), (0x1f600, false));
        assert_eq!(unicode_scalar(-1, &[0x00b4]), (0x00b4, true));
        assert_eq!(unicode_scalar(0, &[65]), (0, false));
        assert_eq!(unicode_scalar(1, &[0xd83d]), (0, false));
    }

    fn context(window: usize) -> Option<MouseContext> {
        Some(MouseContext {
            window,
            rect: [10, 20, 810, 620],
            epoch: 0,
        })
    }

    #[test]
    fn native_mouse_accumulates_without_jumping_after_focus_or_capture_changes() {
        let mut mouse = NativeMouse::default();
        assert_eq!(
            mouse.sample(context(1), (100, 100), 0, (0, 0)),
            MouseState::default()
        );
        let moved = mouse.sample(context(1), (110, 93), 1, (120, -240));
        assert_eq!(
            (moved.position_x, moved.position_y, moved.buttons),
            (10, -7, 1)
        );
        let hidden = mouse.sample(None, (500, 500), 1, (120, -240));
        assert_eq!(
            (hidden.position_x, hidden.position_y, hidden.buttons),
            (10, -7, 0)
        );
        let refocused = mouse.sample(context(1), (500, 500), 1, (120, -240));
        assert_eq!(refocused.buttons, 0);
        assert_eq!((refocused.position_x, refocused.position_y), (10, -7));
        mouse.sample(context(1), (500, 500), 0, (120, -240));
        assert_eq!(
            mouse.sample(context(1), (500, 500), 1, (120, -240)).buttons,
            1
        );
        assert_eq!(
            mouse.sample(context(2), (900, 900), 1, (120, -240)).buttons,
            0
        );
    }

    #[test]
    fn native_mouse_rebases_when_window_moves_or_resizes() {
        let mut mouse = NativeMouse::default();
        mouse.sample(context(1), (100, 100), 0, (0, 0));
        let changed = Some(MouseContext {
            window: 1,
            rect: [20, 30, 820, 630],
            epoch: 0,
        });
        let value = mouse.sample(changed, (500, 400), 0, (0, 0));
        assert_eq!((value.position_x, value.position_y), (0, 0));
    }

    #[test]
    fn quick_click_waits_for_guest_consumption_and_release() {
        let now = Instant::now();
        let mut queue = MenuQueue::default();
        queue.push(A);
        assert_eq!(queue.step(now), A);
        assert_eq!(queue.step(now + Duration::from_millis(400)), A);
        queue.push(A);
        queue.observe(A, u64::MAX);
        assert_eq!(queue.step(now + Duration::from_millis(408)), 0);
        assert_eq!(queue.step(now + Duration::from_millis(600)), 0);
        queue.observe(0, u64::MAX);
        assert_eq!(queue.step(now + Duration::from_millis(608)), A);
        queue.observe(A, u64::MAX);
        assert_eq!(queue.step(now + Duration::from_millis(616)), 0);
        queue.observe(0, u64::MAX);
        assert_eq!(queue.step(now + Duration::from_millis(624)), 0);
    }

    #[test]
    fn historical_pad_reading_cannot_acknowledge_a_newer_click() {
        let now = Instant::now();
        let mut queue = MenuQueue::default();
        queue.push(A);
        assert_eq!(queue.step(now), A);
        if let Pulse::Press {
            minimum_timestamp, ..
        } = &mut queue.pulse
        {
            *minimum_timestamp = 1000;
        }
        queue.observe(A, 999);
        assert_eq!(queue.step(now), A);
        queue.observe(A, 1000);
        assert_eq!(queue.step(now), 0);
    }

    #[test]
    fn unconsumed_events_expire_and_never_replay_a_backlog() {
        let now = Instant::now();
        let mut queue = MenuQueue::default();
        queue.push(A);
        queue.push(B);
        assert_eq!(queue.step(now), A);
        assert_eq!(queue.step(now + Duration::from_secs(2)), 0);
        assert_eq!(queue.step(now + Duration::from_secs(4)), 0);
        assert!(queue.pending.is_empty());
    }

    #[test]
    fn menu_focus_reset_and_held_button_cannot_click_through() {
        let now = Instant::now();
        let mut input = WindowInput::default();
        assert_eq!(input.poll_menu(1, true, 1, now), 0);
        assert_eq!(input.poll_menu(1, true, 1, now), 0);
        assert_eq!(input.poll_menu(1, true, 0, now), 0);
        assert_eq!(input.poll_menu(1, true, 1, now), A);
        assert_eq!(input.poll_menu(1, false, 1, now), 0);
        assert_eq!(input.poll_menu(1, true, 1, now), 0);
        assert!(input.menu.pending.is_empty());
    }

    #[test]
    fn pointer_history_preserves_short_clicks_without_draining_other_readers() {
        let mut input = WindowInput::default();
        let rect = [10, 20, 810, 620];
        input.record_pointer(1, rect, 200, 150, 0);
        input.record_pointer(1, rect, 200, 150, 1);
        input.record_pointer(1, rect, 200, 150, 0);
        let values: Vec<_> = input.pointer_history.iter().map(|p| p.buttons).collect();
        assert_eq!(values, [0, 1, 0]);
        assert_eq!(input.pointer.unwrap().x, 0.25);
        assert_eq!(input.pointer.unwrap().y, 0.25);
        let last = input.pointer.unwrap().sequence;
        input.record_pointer(1, rect, 200, 150, 0);
        assert_eq!(input.pointer.unwrap().sequence, last);
        input.reset_focus();
        assert!(input.pointer.is_none());
        assert!(input.pointer_history.is_empty());
        assert_ne!(input.focus_epoch, 0);
    }

    #[test]
    fn native_mouse_focus_epoch_prevents_between_poll_refocus_clicks() {
        let mut mouse = NativeMouse::default();
        mouse.sample(context(1), (100, 100), 0, (0, 0));
        let mut refocus = context(1).unwrap();
        refocus.epoch = 1;
        let state = mouse.sample(Some(refocus), (300, 300), 1, (0, 0));
        assert_eq!(state.buttons, 0);
        assert_eq!((state.position_x, state.position_y), (0, 0));
    }

    #[test]
    fn wheel_preserves_partial_detents_and_has_bounded_pending_events() {
        let now = Instant::now();
        let mut input = WindowInput::default();
        input.poll_menu(1, true, 0, now);
        input.wheel(false, 60, true);
        assert_eq!(input.menu.step(now), 0);
        input.wheel(false, 60, true);
        assert_eq!(input.menu.step(now), UP);
        assert_eq!(input.wheel_y, 120);
        input.wheel(false, 120, false);
        assert_eq!(input.wheel_y, 120);
        input.wheel(true, -120, true);
        assert_eq!(input.wheel_x, -120);
        for _ in 0..100 {
            input.wheel(false, -120, true);
        }
        assert_eq!(input.menu.pending.len(), MenuQueue::MAX_PENDING);
        input.clear_menu();
        assert_eq!(input.menu.step(now), 0);
    }
}

#[cfg(test)]
mod host_motion_tests {
    use super::*;
    fn context() -> MouseContext {
        MouseContext {
            window: 40,
            rect: [10, 20, 1010, 520],
            epoch: 3,
        }
    }
    #[test]
    fn only_continuous_real_position_changes_stamp_activity() {
        let t = Instant::now();
        let mut m = HostMotion::default();
        assert!(m.sample(Some(context()), (100, 100), 4, t));
        assert!(m.latest.is_none());
        assert!(!m.sample(Some(context()), (100, 100), 4, t));
        assert!(m.latest.is_none());
        assert!(!m.sample(Some(context()), (101, 100), 4, t));
        assert_eq!((m.latest.unwrap().serial, m.latest.unwrap().axes), (1, 1));
        m.sample(Some(context()), (101, 101), 4, t);
        assert_eq!((m.latest.unwrap().serial, m.latest.unwrap().axes), (2, 2));
        // A button/wheel-only poll has the same position and cannot restamp.
        m.sample(Some(context()), (101, 101), 4, t + Duration::from_millis(8));
        assert_eq!(m.latest.unwrap().serial, 2);
    }
    #[test]
    fn window_move_resize_focus_and_recapture_are_baselines() {
        let t = Instant::now();
        let mut m = HostMotion::default();
        m.sample(Some(context()), (100, 100), 4, t);
        m.sample(Some(context()), (101, 100), 4, t);
        let mut c = context();
        c.rect = [20, 30, 1020, 530];
        assert!(m.sample(Some(c), (101, 100), 4, t));
        assert!(m.latest.is_none());
        c.rect[2] += 1;
        assert!(m.sample(Some(c), (102, 100), 4, t));
        assert!(m.latest.is_none());
        c.epoch += 1;
        assert!(m.sample(Some(c), (103, 100), 4, t));
        assert!(m.latest.is_none());
        assert!(m.sample(Some(c), (104, 100), 5, t));
        assert!(m.latest.is_none());
        c.window += 1;
        assert!(m.sample(Some(c), (105, 100), 5, t));
        assert!(m.latest.is_none());
        m.sample(Some(c), (106, 100), 5, t);
        assert_eq!(m.latest.unwrap().serial, 2);
    }
    #[test]
    fn invalid_pointer_and_poll_stalls_cannot_revive_motion() {
        let t = Instant::now();
        let mut m = HostMotion::default();
        m.sample(Some(context()), (100, 100), 4, t);
        m.sample(Some(context()), (101, 100), 4, t);
        assert!(m.sample(None, (300, 300), 4, t));
        assert!(m.latest.is_none());
        assert!(m.sample(Some(context()), (300, 300), 4, t));
        assert!(m.latest.is_none());
        let later = t + HOST_MOTION_FRESHNESS + Duration::from_millis(1);
        assert!(m.sample(Some(context()), (301, 300), 4, later));
        assert!(m.latest.is_none());
        m.sample(Some(context()), (302, 300), 4, later);
        assert_eq!(m.latest.unwrap().serial, 2);
    }
}
