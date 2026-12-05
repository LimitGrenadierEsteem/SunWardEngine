//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

#[cfg(windows)]
mod native_frontend_probe;
#[cfg(windows)]
pub mod native_input;
mod pc;
#[cfg(windows)]
pub mod prompts;
#[cfg(windows)]
pub mod scaleform;

/// Install the requested native frontend pointer bridge and diagnostics for PC.
/// The caller must install this before any guest thread starts.
#[cfg(windows)]
pub unsafe fn install_native_frontend_probe(base: usize, size: usize) -> bool {
    if pc::profile() != pc::Profile::Pc {
        return false;
    }
    match unsafe { native_frontend_probe::install(base, size) } {
        Ok(installed) => installed,
        Err(reason) => {
            tracing::warn!(reason, "native frontend installation failed");
            false
        }
    }
}
#[cfg(windows)]
pub(crate) use pc::{
    begin_text_entry, handle_window_message, should_show_pointer, unicode_message_result,
};

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const MOUSE: usize = PADS + 2;
const DEVICES: usize = PADS + 3;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// Opt-in PC-style keyboard and mouse bindings for the stand-in gamepad
/// (`SCARLETT_KBM=1`). Left stick stays W/A/S/D; right stick is driven by
/// mouse look (toggled with F2 or `` ` `` / `~`) plus I/J/K/L fallback;
/// triggers come from LMB (RT) and RMB (LT). `Host::keys()` reports specific
/// left/right modifiers (`0xA0..=0xA5`) rather than generic `0x10..=0x12`.
const KBM_BUTTONS: [(u8, u32); 26] = [
    (0x1B, MENU),           // Esc (also unlocks mouse look)
    (b'P', MENU),           // Pause / Map
    (b'V', VIEW),           // Change camera perspective
    (0xA0, A),              // Left Shift: Sprint
    (0xA1, A),              // Right Shift: Sprint
    (0x0D, A),              // Enter: Confirm (menus)
    (0x20, X),              // Space: Jump / Climb / Vault
    (b'X', X),              // X fallback
    (b'R', B),              // Reload / Melee
    (0x08, B),              // Backspace: Back / Cancel (menus)
    (b'F', Y),              // Enter / Exit vehicle
    (0x09, LEFT_SHOULDER),  // Tab: Weapon wheel (LB)
    (b'Q', RIGHT_SHOULDER), // Q: Take cover / Handbrake (RB)
    (0xA2, LEFT_STICK),     // Left Ctrl: Crouch / Stealth / Horn (L3)
    (0xA3, LEFT_STICK),     // Right Ctrl: Crouch / Stealth / Horn (L3)
    (b'C', RIGHT_STICK),    // C: Look behind / Special (R3)
    (0x14, RIGHT_STICK),    // Caps Lock: Special (R3)
    (b'H', RIGHT_STICK),    // H fallback (R3)
    (b'E', RIGHT),          // E: Interact / Talk (D-pad Right)
    (0x27, RIGHT),          // Right arrow (D-pad Right)
    (0x26, UP),             // Up arrow: Phone (D-pad Up)
    (b'M', UP),             // M: Phone / Menu (D-pad Up)
    (0x28, DOWN),           // Down arrow: Character wheel / Minimap (D-pad Down)
    (b'Z', DOWN),           // Z: Expand minimap / Character wheel (D-pad Down)
    (0x25, LEFT),           // Left arrow (D-pad Left)
    (b'G', LEFT),           // G: Throw / Context left (D-pad Left)
];

/// Whether the keyboard-and-mouse mouse-look lock (`~` / `F2`) is currently active; read by
/// `lifecycle` on `WM_SETCURSOR` to auto-hide the Windows cursor inside the
/// game window's client area while locked.
#[cfg(windows)]
static CURSOR_LOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns true while the mouse-look lock (`~` / `F2`) is active and the
/// cursor should be hidden inside the client area.
#[cfg(windows)]
pub(crate) fn cursor_locked() -> bool {
    CURSOR_LOCKED.load(Ordering::Relaxed) || LOOK_ACTIVE.load(Ordering::Relaxed)
}

/// Set while the plain mouse look (`SCARLETT_MOUSE_LOOK`) pins the pointer to
/// the game area's middle each poll (`LookCapture`); the pointer is hidden then too.
#[cfg(windows)]
static LOOK_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Parses an opt-in boolean environment variable (`1`, `true`, `yes`, `on`,
/// ignoring surrounding whitespace and ASCII case).
fn parse_env_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// PC-style keyboard and mouse stand-in pad (`SCARLETT_KBM=1`).
/// Off by default so the existing keyboard table and tests stay unchanged.
fn kbm() -> bool {
    match pc::profile() {
        pc::Profile::Pc => true,
        pc::Profile::Xbox | pc::Profile::PlayStation => false,
        pc::Profile::Auto => {
            static ENABLED: LazyLock<bool> =
                LazyLock::new(|| std::env::var("SCARLETT_KBM").is_ok_and(|v| parse_env_flag(&v)));
            *ENABLED
        }
    }
}

/// Mouse-look sensitivity multiplier for `SCARLETT_KBM=1`
/// (`SCARLETT_MOUSE_SENS`, default `1.0`).
#[cfg(windows)]
fn mouse_sens() -> f32 {
    static SENS: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("SCARLETT_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    });
    *SENS
}

/// Invert mouse Y axis for `SCARLETT_KBM=1` (`SCARLETT_MOUSE_INVERT_Y=1`).
#[cfg(windows)]
fn mouse_invert_y() -> bool {
    static INVERT: LazyLock<bool> = LazyLock::new(|| {
        std::env::var("SCARLETT_MOUSE_INVERT_Y").is_ok_and(|v| parse_env_flag(&v))
    });
    *INVERT
}

/// Exponentially smoothed mouse-delta to right-stick velocity converter.
///
/// The poll loop runs at 125 Hz (8 ms) while 3D gameplay may render at low
/// framerates (~5 FPS). A 45 ms half-life keeps flicks alive long enough for
/// the next rendered frame to sample them while settling cleanly to zero.
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseLook {
    vx: f32,
    vy: f32,
}

#[cfg(any(windows, test))]
impl MouseLook {
    const BASE_SENS: f32 = 0.022;
    const HALF_LIFE_SECS: f32 = 0.045;
    const DEADZONE: f32 = 0.015;

    fn reset(&mut self) {
        self.vx = 0.0;
        self.vy = 0.0;
    }

    fn step(&mut self, dx: i32, dy: i32, dt: Duration, sens: f32, invert_y: bool) -> (f32, f32) {
        let dt_secs = dt.as_secs_f32().clamp(0.001, 0.25);
        let decay = 0.5_f32.powf(dt_secs / Self::HALF_LIFE_SECS);
        let scale = Self::BASE_SENS * sens;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        self.vx = (self.vx * decay + dx as f32 * scale).clamp(-1.0, 1.0);
        self.vy = (self.vy * decay + dy as f32 * scale * y_sign).clamp(-1.0, 1.0);
        // Only snap tiny residual decay to zero at rest so low-sensitivity
        // 1-pixel movements are never dropped.
        if dx == 0 && self.vx.abs() < Self::DEADZONE {
            self.vx = 0.0;
        }
        if dy == 0 && self.vy.abs() < Self::DEADZONE {
            self.vy = 0.0;
        }
        (self.vx, self.vy)
    }
}

/// Edge-captured state for `[LMB, RMB, MMB]` so holding a button on window
/// chrome or in another app and dragging into the client area never fires
/// triggers or buttons.
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseButtons {
    seeded: bool,
    prev: [bool; 3],
    captured: [bool; 3],
}

#[cfg(any(windows, test))]
impl MouseButtons {
    fn reset(&mut self) {
        self.seeded = false;
        self.prev = [false; 3];
        self.captured = [false; 3];
    }

    fn update(&mut self, down: [bool; 3], eligible: bool) -> [bool; 3] {
        if !self.seeded {
            self.seeded = true;
            self.prev = down;
            self.captured = [false; 3];
            return self.captured;
        }
        for ((&is_down, prev), captured) in down.iter().zip(&mut self.prev).zip(&mut self.captured)
        {
            if !is_down {
                *captured = false;
            } else if !*prev && eligible {
                *captured = true;
            }
            *prev = is_down;
        }
        self.captured
    }
}

/// When the plain mouse look (`SCARLETT_MOUSE_LOOK`) holds the pointer: from a
/// left click inside the game's client area (not the title bar or the frame)
/// until the window loses focus, Windows moves or resizes it or opens a menu,
/// or the pointer leaves the client area.
#[cfg(any(windows, test))]
#[derive(Default)]
struct LookCapture {
    captured: bool,
    lmb_was_down: bool,
}

#[cfg(any(windows, test))]
impl LookCapture {
    /// Whether the pointer is held after this poll.
    fn update(&mut self, focused: bool, busy: bool, in_client: bool, lmb_down: bool) -> bool {
        let pressed = lmb_down && !self.lmb_was_down;
        self.lmb_was_down = lmb_down;
        if !focused || busy || !in_client {
            self.captured = false;
        } else if pressed {
            self.captured = true;
        }
        self.captured
    }
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

/// Stable host-side input snapshot for the Script Hook bridge. Values are
/// copied from the same XInput/keyboard source used by the guest GameInput HLE.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputPadV1 {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputKeyV1 {
    pub scan_code: u32,
    pub code_point: u32,
    pub virtual_key: u32,
    pub flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InputSnapshotV1 {
    pub size: u32,
    pub version: u32,
    pub available: u32,
    pub connected_pads: u32,
    pub key_count: u32,
    pub reserved: u32,
    pub timestamp_us: u64,
    pub pads: [InputPadV1; PADS],
    pub keys: [InputKeyV1; 64],
}
impl Default for InputSnapshotV1 {
    fn default() -> Self {
        Self {
            size: std::mem::size_of::<Self>() as u32,
            version: 1,
            available: 0,
            connected_pads: 0,
            key_count: 0,
            reserved: 0,
            timestamp_us: 0,
            pads: [InputPadV1::default(); PADS],
            keys: [InputKeyV1::default(); 64],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<InputPadV1>() == 28);
    assert!(std::mem::size_of::<InputKeyV1>() == 16);
    assert!(std::mem::size_of::<InputSnapshotV1>() == 1168);
};

static INPUT_SNAPSHOT: LazyLock<Mutex<InputSnapshotV1>> =
    LazyLock::new(|| Mutex::new(InputSnapshotV1::default()));

/// Copy the most recent HLE keyboard/controller sample. Before the GameInput
/// poller starts, available remains zero.
pub fn input_snapshot() -> InputSnapshotV1 {
    *lock(&INPUT_SNAPSHOT)
}

fn make_input_snapshot(pads: &[Option<PadState>; PADS], keys: &[KeyState]) -> InputSnapshotV1 {
    let mut snapshot = InputSnapshotV1::default();
    snapshot.available = 1;
    snapshot.connected_pads = pads.iter().filter(|pad| pad.is_some()).count() as u32;
    snapshot.key_count = keys.len().min(snapshot.keys.len()) as u32;
    snapshot.timestamp_us = now();
    for (out, input) in snapshot.pads.iter_mut().zip(pads.iter().flatten()) {
        *out = InputPadV1 {
            buttons: input.buttons,
            left_trigger: input.left_trigger,
            right_trigger: input.right_trigger,
            left_x: input.left_x,
            left_y: input.left_y,
            right_x: input.right_x,
            right_y: input.right_y,
        };
    }
    for (out, input) in snapshot.keys.iter_mut().zip(keys.iter()) {
        *out = InputKeyV1 {
            scan_code: input.scan_code,
            code_point: input.code_point,
            virtual_key: u32::from(input.virtual_key),
            flags: u32::from(input.dead_key),
        };
    }
    snapshot
}

fn publish_input(pads: &[Option<PadState>; PADS], keys: &[KeyState]) {
    *lock(&INPUT_SNAPSHOT) = make_input_snapshot(pads, keys);
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
/// The original GameInput v0 mouse ABI used by this guest. Newer GameInput
/// versions add flags/absolute positions and must not be written into this
/// 40-byte output buffer.
struct MouseState {
    buttons: u32,
    position_x: i64,
    position_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}

const _: () = {
    assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);
    assert!(size_of::<MouseState>() == 40);
    assert!(std::mem::offset_of!(MouseState, position_x) == 8);
    assert!(std::mem::offset_of!(MouseState, wheel_y) == 32);
};

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// The mouse as a right stick (mouse look), `None` when off or unfocused.
    fn look(&mut self) -> Option<PadState> {
        None
    }
    /// Extra stand-in pad input from the mouse when `SCARLETT_KBM=1`.
    /// When `active` is false (a physical controller owns input), any active
    /// mouse-look capture must be released without warping the cursor.
    fn mouse_pad(&mut self, _active: bool) -> PadState {
        PadState::default()
    }
    /// A native GameInput v0 mouse, separate from the stand-in gamepad.
    fn mouse(&mut self) -> Option<MouseState> {
        None
    }
}

/// Mouse look sensitivity: `SCARLETT_MOUSE_LOOK` (0 turns it off; default 1).
fn mouse_look_sensitivity() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("SCARLETT_MOUSE_LOOK")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.0, 10.0)
    })
}

/// A mouse movement of `dx`, `dy` pixels since the last poll as a right
/// stick (up positive), eased with the last reading so it does not flicker.
fn look_stick(dx: i32, dy: i32, sensitivity: f32, last: (f32, f32)) -> (f32, f32) {
    let to = |d: i32| (d as f32 * sensitivity / 24.0).clamp(-1.0, 1.0);
    let (x, y) = (to(dx), -to(dy));
    ((x + last.0) / 2.0, (y + last.1) / 2.0)
}

/// `GUITHREADINFO` flags: Windows' own modal loop (moving or resizing the
/// window, a menu) has the pointer.
const GUI_INMOVESIZE: u32 = 0x2;
const GUI_INMENUMODE: u32 = 0x4;
const GUI_SYSTEMMENUMODE: u32 = 0x8;
const GUI_POPUPMENUMODE: u32 = 0x10;

/// Mouse look leaves the pointer alone while the window's thread has these
/// flags: warping it to the window's middle during a title bar drag made the
/// window jump so the grabbed point landed where the middle had been.
fn windows_has_pointer(gui_flags: u32) -> bool {
    gui_flags & (GUI_INMOVESIZE | GUI_INMENUMODE | GUI_SYSTEMMENUMODE | GUI_POPUPMENUMODE) != 0
}

fn fallback(keys: &[KeyState]) -> PadState {
    if pc::ui_text_focused() || pc::text_entry_active() {
        PadState::default()
    } else {
        fallback_for(keys, kbm())
    }
}

fn fallback_for(keys: &[KeyState], kbm: bool) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let table: &[(u8, u32)] = if kbm { &KBM_BUTTONS } else { &FALLBACK_BUTTONS };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: if kbm { 0.0 } else { on(b'Z') },
        right_trigger: if kbm { 0.0 } else { on(b'C') },
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `SCARLETT_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("SCARLETT_ONE_PAD").is_none_or(|v| v != "0")
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    match index {
        KEYBOARD => KEYBOARD_KIND,
        MOUSE => MOUSE_KIND,
        _ => GAMEPAD_KIND,
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..8].copy_from_slice(b"scarlett");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
    Mouse(MouseState),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
            Value::Mouse(_) => MOUSE_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        tracing::info!(profile = ?pc::profile(), keyboard_mouse = kbm(), "PC input profile");
        let hub = Hub::new(source, one_pad());
        hub.poll();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, mut keys, mouse, native_mouse) = {
            let mut source = lock(&self.source);
            let mut pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            // `SCARLETT_KBM=1` owns the mouse (`mouse_pad`); the plain
            // mouse look stays off then so the two never fight over it.
            if self.one_pad
                && !kbm()
                && let Some(look) = source.look()
            {
                pads[0] = Some(pads[0].map_or(look, |p| merged(p, look)));
            }
            let keys = source.keys();
            let stand_in_active = self.one_pad || pads.iter().all(Option::is_none);
            let mouse = source.mouse_pad(stand_in_active);
            let native_mouse = source.mouse();
            (pads, keys, mouse, native_mouse)
        };
        scripted_input(&mut keys);
        publish_input(&pads, &keys);
        let events =
            self.state()
                .poll(&self.devices, self.one_pad, pads, keys, mouse, native_mouse);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: PadState,
        native_mouse: Option<MouseState>,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        let stand_in = merged(fallback(&keys), mouse);
        self.update(
            devices,
            MOUSE,
            native_mouse.map(Value::Mouse),
            now,
            &mut events,
        );
        if one_pad {
            let pad = pads.into_iter().flatten().fold(stand_in, merged);
            self.update(devices, FALLBACK, Some(Value::Pad(pad)), now, &mut events);
            self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        let fallback = (!any_pad).then_some(Value::Pad(stand_in));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

mod scripted_keys;
use scripted_keys::*;
#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

mod abi;
pub use abi::GameInputCreate;
use abi::*;
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// PlayStation pads read as HID devices (`SCARLETT_PAD_PS`).
#[cfg(windows)]
mod playstation;

/// Host input: XInput pads, a PlayStation pad as pad 0 when XInput has
/// none there, the keyboard while our process has focus.
#[cfg(windows)]
mod host;

#[cfg(test)]
mod tests;
