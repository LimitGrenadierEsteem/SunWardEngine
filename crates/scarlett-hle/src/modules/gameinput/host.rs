use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, POINT};
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetKeyboardLayout, GetKeyboardState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyExW,
    ToUnicodeEx,
};
use windows_sys::Win32::UI::Input::XboxController::{
    XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
    XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
    XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
    XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
    XInputSetState,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GUITHREADINFO, GetCursorPos, GetForegroundWindow, GetGUIThreadInfo, GetWindowInfo,
    GetWindowThreadProcessId, HTCLIENT, PostMessageW, SetCursorPos, WINDOWINFO, WM_MOUSEMOVE,
    WM_SETCURSOR,
};

use super::*;

/// Asking XInput about an empty slot is slow; look again this often.
const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

const BUTTONS: [(u16, u32); 14] = [
    (XINPUT_GAMEPAD_START, MENU),
    (XINPUT_GAMEPAD_BACK, VIEW),
    (XINPUT_GAMEPAD_A, A),
    (XINPUT_GAMEPAD_B, B),
    (XINPUT_GAMEPAD_X, X),
    (XINPUT_GAMEPAD_Y, Y),
    (XINPUT_GAMEPAD_DPAD_UP, UP),
    (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
    (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
    (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
    (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
    (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
    (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
    (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
];

/// Raw values, no dead zone: titles apply their own.
pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
    let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|(host, _)| pad.wButtons & host != 0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
        right_trigger: f32::from(pad.bRightTrigger) / 255.0,
        left_x: stick(pad.sThumbLX),
        left_y: stick(pad.sThumbLY),
        right_x: stick(pad.sThumbRX),
        right_y: stick(pad.sThumbRY),
    }
}

#[derive(Default)]
pub(super) struct Host {
    empty_until: [Option<Instant>; PADS],
    /// The last mouse look stick, for easing.
    look: (f32, f32),
    look_capture: LookCapture,
    mouse_locked: bool,
    just_locked: bool,
    toggle_was_down: bool,
    anchor: (i32, i32),
    mouse_last_poll: Option<Instant>,
    mouse_look: MouseLook,
    mouse_buttons: MouseButtons,
    native_mouse: pc::NativeMouse,
    capture_epoch: u64,
}

impl Host {
    fn sync_capture_epoch(&mut self) {
        let epoch = pc::capture_epoch();
        if self.capture_epoch != epoch {
            self.capture_epoch = epoch;
            self.disarm_mouse(None, "native text entry");
            self.look_capture = LookCapture::default();
            self.look = (0.0, 0.0);
            LOOK_ACTIVE.store(false, Ordering::Release);
        }
    }

    fn set_mouse_locked(&mut self, locked: bool, hwnd: Option<HWND>) {
        if self.mouse_locked == locked {
            return;
        }
        self.mouse_locked = locked;
        CURSOR_LOCKED.store(locked, Ordering::Release);
        if let Some(hwnd) = hwnd {
            // Prompt the window's UI thread to run WM_SETCURSOR right away
            // so the cursor hides/reappears the instant `~`/`F2`/`Esc`/`P`
            // is pressed, even before moving the mouse.
            let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
            // SAFETY: asynchronous post to our own process's foreground window.
            unsafe {
                let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
            }
        }
    }

    fn disarm_mouse(&mut self, hwnd: Option<HWND>, reason: &'static str) {
        if self.mouse_locked {
            self.set_mouse_locked(false, hwnd);
            tracing::info!(reason, "mouse look unlocked");
        }
        self.just_locked = false;
        self.mouse_look.reset();
        self.mouse_last_poll = None;
        // A key held while focus was elsewhere or a dialog was open is
        // not a new request to capture the pointer after returning.
        self.toggle_was_down = unsafe { GetAsyncKeyState(0x71) < 0 || GetAsyncKeyState(0xC0) < 0 };
        self.mouse_buttons.reset();
        pc::clear_menu();
    }
}

impl Source for Host {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        let profile = pc::profile();
        if profile == pc::Profile::Pc || pc::text_entry_active() {
            return None;
        }
        // Explicit controller profiles select their native backend; auto
        // retains the existing XInput-first hot-plug behavior.
        let instead = |slot: usize| {
            if slot == 0 && profile != pc::Profile::Xbox {
                super::playstation::pad()
            } else {
                None
            }
        };
        if profile == pc::Profile::PlayStation {
            return instead(slot);
        }
        if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
            return instead(slot);
        }
        let mut state = XINPUT_STATE::default();
        // SAFETY: room for the state.
        if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
            self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
            return instead(slot);
        }
        self.empty_until[slot] = None;
        #[allow(unused_mut)]
        let mut pad = convert(&state.Gamepad);
        // The scripted keys (`SCARLETT_KEYS`) also press the first
        // pad's buttons, by the stand-in pad's table: with a real pad
        // connected the stand-in is not there, and a title that listens
        // to the pad (the title's start screen) saw nothing.
        if slot == 0 {
            for vk in scripted() {
                if let Some(&(_, button)) =
                    super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk)
                {
                    pad.buttons |= button;
                }
            }
        }
        Some(pad)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        if pc::text_entry_active() {
            return Vec::new();
        }
        let mut down = scripted();
        let hwnd = foreground_window();
        if hwnd.is_some() {
            // Left/right modifier keys only, as GameInput reports them.
            let held: Vec<u8> = (0x08..=0xFE_u8)
                .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                // SAFETY: read-only async key query.
                .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                .collect();
            down.extend(held);
        }
        let (mut keyboard, layout) = hwnd
            .and_then(|window| pc::keyboard_state(window as usize))
            .unwrap_or_else(|| {
                let mut state = [0u8; 256];
                // SAFETY: output is a full 256-byte keyboard state; layout query is read-only.
                unsafe {
                    GetKeyboardState(state.as_mut_ptr());
                    let thread = hwnd.map_or(0, |window| {
                        GetWindowThreadProcessId(window, std::ptr::null_mut())
                    });
                    (state, GetKeyboardLayout(thread) as usize)
                }
            });
        // Retain UI-thread toggle bits but use freshly sampled modifier/down
        // bits, including the generic modifiers expected by ToUnicodeEx.
        for state in &mut keyboard {
            *state &= 1;
        }
        for &vk in &down {
            keyboard[usize::from(vk)] |= 0x80;
        }
        for (generic, left, right) in [(0x10, 0xA0, 0xA1), (0x11, 0xA2, 0xA3), (0x12, 0xA4, 0xA5)] {
            keyboard[generic] |= (keyboard[left] | keyboard[right]) & 0x80;
        }
        down.into_iter()
            .map(|vk| {
                // SAFETY: active keyboard layout handle obtained from Win32.
                let scan_code =
                    unsafe { MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_VSC_EX, layout as _) };
                let mut text = [0u16; 8];
                // Flag 4 prevents changing the OS dead-key/translation state.
                // TranslateMessage and the guest's text UI keep their own state.
                let count = if hwnd.is_some() {
                    unsafe {
                        ToUnicodeEx(
                            u32::from(vk),
                            scan_code,
                            keyboard.as_ptr(),
                            text.as_mut_ptr(),
                            text.len() as i32,
                            4,
                            layout as _,
                        )
                    }
                } else {
                    0
                };
                let (code_point, dead_key) = pc::unicode_scalar(count, &text);
                KeyState {
                    scan_code,
                    code_point,
                    virtual_key: vk,
                    dead_key,
                }
            })
            .collect()
    }

    fn look(&mut self) -> Option<PadState> {
        self.sync_capture_epoch();
        let sensitivity = mouse_look_sensitivity();
        let hwnd = foreground_window();
        let mut at = POINT { x: 0, y: 0 };
        // SAFETY: plain query into a local.
        let client = hwnd
            .and_then(client_rect_screen)
            .filter(|_| unsafe { GetCursorPos(&mut at) } != 0);
        let in_client =
            client.is_some_and(|(l, t, r, b)| (l..r).contains(&at.x) && (t..b).contains(&at.y));
        // SAFETY: plain async key state query.
        let lmb_down = unsafe { GetAsyncKeyState(0x01) } < 0;
        let held = self.look_capture.update(
            hwnd.is_some(),
            hwnd.is_some_and(window_busy),
            in_client,
            lmb_down,
        );
        let Some((left, top, right, bottom)) = client.filter(|_| held && sensitivity > 0.0) else {
            // Not clicked into the game yet, or the title bar / frame / a
            // drag / a menu / another window has the pointer: no warp.
            self.look = (0.0, 0.0);
            LOOK_ACTIVE.store(false, Ordering::Relaxed);
            return None;
        };
        // The warp below moves the pointer, so the window gets a
        // WM_SETCURSOR and `lifecycle` hides it.
        LOOK_ACTIVE.store(true, Ordering::Relaxed);
        let (cx, cy) = ((left + right) / 2, (top + bottom) / 2);
        // The pointer goes back to the game area's middle each poll, so it never reaches an edge.
        // SAFETY: plain call.
        unsafe { SetCursorPos(cx, cy) };
        self.look = look_stick(at.x - cx, at.y - cy, sensitivity, self.look);
        Some(PadState {
            right_x: self.look.0,
            right_y: self.look.1,
            ..Default::default()
        })
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        let speeds = XINPUT_VIBRATION {
            wLeftMotorSpeed: low,
            wRightMotorSpeed: high,
        };
        // SAFETY: a valid vibration; an empty slot just fails.
        unsafe { XInputSetState(slot as u32, &speeds) };
    }

    fn mouse_pad(&mut self, active: bool) -> PadState {
        self.sync_capture_epoch();
        if !kbm() || !active {
            self.disarm_mouse(foreground_window(), "stand-in inactive");
            return PadState::default();
        }
        let Some(hwnd) = foreground_window() else {
            self.disarm_mouse(None, "focus lost");
            return PadState::default();
        };

        let key_down = |vk: i32| {
            // SAFETY: plain async key state query.
            unsafe { GetAsyncKeyState(vk) < 0 }
        };

        // Toggle mouse-look lock with F2 (0x71, layout-independent) or
        // VK_OEM_3 (0xC0, `` ` `` / `~` on US layouts).
        let toggle_down = key_down(0x71) || key_down(0xC0);
        if toggle_down
            && !self.toggle_was_down
            && mouse_look_sensitivity() > 0.0
            && !pc::ui_text_focused()
        {
            let next = !self.mouse_locked;
            self.set_mouse_locked(next, Some(hwnd));
            self.just_locked = next;
            self.mouse_look.reset();
            tracing::info!(locked = next, "mouse look toggled");
        }
        self.toggle_was_down = toggle_down;
        if self.mouse_locked && (mouse_look_sensitivity() <= 0.0 || pc::ui_text_focused()) {
            self.set_mouse_locked(false, Some(hwnd));
            self.just_locked = false;
            self.mouse_look.reset();
        }

        // Esc (0x1B) or P opens the pause menu and frees the mouse so the
        // user is never trapped in mouse-look mode.
        if self.mouse_locked && (key_down(0x1B) || key_down(i32::from(b'P'))) {
            self.set_mouse_locked(false, Some(hwnd));
            self.just_locked = false;
            self.mouse_look.reset();
            tracing::info!("mouse look unlocked (menu key)");
        }

        let Some((c_left, c_top, c_right, c_bottom)) = client_rect_screen(hwnd) else {
            self.disarm_mouse(Some(hwnd), "client unavailable");
            return PadState::default();
        };
        let mut pos = POINT::default();
        // SAFETY: valid pointer to our initialized POINT.
        if unsafe { GetCursorPos(&mut pos) } == 0 {
            self.disarm_mouse(Some(hwnd), "cursor query failed");
            return PadState::default();
        }

        let now = Instant::now();
        let dt = self
            .mouse_last_poll
            .replace(now)
            .map_or(POLL, |prev| now.saturating_duration_since(prev));

        let in_client = (c_left..c_right).contains(&pos.x) && (c_top..c_bottom).contains(&pos.y);
        let (right_x, right_y) = if self.mouse_locked && (!in_client || window_busy(hwnd)) {
            // The pointer is on the title bar or the frame, Windows is
            // moving or resizing the window, or a menu is open: no warp
            // (a click on the title bar snapped the window before the
            // drag began); take a fresh anchor once it is back.
            self.just_locked = true;
            self.mouse_look.reset();
            (0.0, 0.0)
        } else if self.mouse_locked {
            let cx = c_left + (c_right - c_left) / 2;
            let cy = c_top + (c_bottom - c_top) / 2;
            let (dx, dy) = if self.just_locked {
                self.just_locked = false;
                if let Some(anchor) = recenter_cursor(cx, cy) {
                    self.anchor = anchor;
                } else {
                    self.set_mouse_locked(false, Some(hwnd));
                    self.mouse_look.reset();
                    tracing::warn!("mouse look unlocked (cursor warp failed)");
                }
                (0, 0)
            } else {
                let dx = pos.x - self.anchor.0;
                let dy = pos.y - self.anchor.1;
                if dx != 0 || dy != 0 {
                    if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                        (dx, dy)
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        self.mouse_look.reset();
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                        (0, 0)
                    }
                } else {
                    (0, 0)
                }
            };
            if self.mouse_locked {
                self.mouse_look
                    .step(dx, dy, dt, mouse_sens(), mouse_invert_y())
            } else {
                (0.0, 0.0)
            }
        } else {
            self.mouse_look.reset();
            (0.0, 0.0)
        };

        let [lmb, rmb, mmb] = self.mouse_buttons.update(
            [key_down(0x01), key_down(0x02), key_down(0x04)],
            in_client && !window_busy(hwnd),
        );
        let mut pad = PadState {
            right_x,
            right_y,
            ..Default::default()
        };
        if self.mouse_locked {
            pc::clear_menu();
            if lmb {
                pad.right_trigger = 1.0; // LMB: Shoot / Attack / Gas (RT)
            }
            if rmb {
                pad.left_trigger = 1.0; // RMB: Aim / Brake-Reverse (LT)
            }
            if mmb {
                pad.buttons |= RIGHT_STICK; // MMB: Look behind / Special (R3)
            }
        } else {
            let down = u32::from(key_down(0x01)) | (u32::from(key_down(0x02)) << 1);
            pad.buttons =
                pc::menu_buttons(hwnd as usize, in_client && !window_busy(hwnd), down, now);
        }
        pad
    }

    fn mouse(&mut self) -> Option<MouseState> {
        if !matches!(pc::profile(), pc::Profile::Auto | pc::Profile::Pc) {
            return None;
        }
        let mut point = POINT::default();
        // SAFETY: initialized writable POINT.
        let position_valid = unsafe { GetCursorPos(&mut point) } != 0;
        let context = foreground_window().and_then(|hwnd| {
            let (left, top, right, bottom) = client_rect_screen(hwnd)?;
            (position_valid
                && !cursor_locked()
                && !window_busy(hwnd)
                && (left..right).contains(&point.x)
                && (top..bottom).contains(&point.y))
            .then_some(pc::MouseContext {
                window: hwnd as usize,
                rect: [left, top, right, bottom],
                epoch: pc::focus_epoch(),
            })
        });
        let down =
            [0x01, 0x02, 0x04, 0x05, 0x06]
                .into_iter()
                .enumerate()
                .fold(0, |bits, (index, vk)| {
                    // SAFETY: read-only button state query.
                    bits | (u32::from(unsafe { GetAsyncKeyState(vk) } < 0) << index)
                });
        let state = self
            .native_mouse
            .sample(context, (point.x, point.y), down, pc::wheels());
        pc::publish_pointer(context, (point.x, point.y), state.buttons, down);
        Some(state)
    }
}

/// Debugging aid: `SCARLETT_KEYS=<seconds>:<key>,...` holds each key for
/// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
/// time), with or without focus. A key is a
/// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Up`, `Down`,
/// `Left`, `Right` (the stand-in pad's table maps them to buttons).
/// With `SCARLETT_KEYS_FROM_WORLD=1` the times count from when fast boot
/// reached the world (`fastboot::world_at`), and none play before it:
/// a scripted walk starts at the same point of every unattended run
/// however long the boot took.
fn scripted() -> Vec<u8> {
    static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
        let list = std::env::var("SCARLETT_KEYS").unwrap_or_default();
        let keys = list.split(',').filter_map(|entry| {
            let (at, key) = entry.split_once(':')?;
            let vk = match key.trim() {
                "Enter" => 0x0D,
                "Esc" => 0x1B,
                "Tab" => 0x09,
                "Back" => 0x08,
                "Up" => 0x26,
                "Down" => 0x28,
                "Left" => 0x25,
                "Right" => 0x27,
                k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                    k.as_bytes()[0].to_ascii_uppercase()
                }
                _ => return None,
            };
            let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
            let (from, to) = match at.split_once('-') {
                Some((from, to)) => (time(from)?, time(to)?),
                None => (time(at)?, time(at)? + Duration::from_millis(200)),
            };
            Some((from, to, vk))
        });
        (Instant::now(), keys.collect())
    });
    static FROM_WORLD: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("SCARLETT_KEYS_FROM_WORLD").is_some_and(|v| v != "0"));
    let (start, keys) = &*SCRIPT;
    let start = if *FROM_WORLD {
        scarlett_gpu::fastboot::world_at()
    } else {
        Some(*start)
    };
    // Before the world (with `SCARLETT_KEYS_FROM_WORLD`): no scripted keys.
    let now = start.map_or(Duration::ZERO, |s| s.elapsed());
    let keys: &[(Duration, Duration, u8)] = if start.is_some() { keys } else { &[] };
    let mut down: Vec<u8> = keys
        .iter()
        .filter(|&&(from, to, _)| (from..to).contains(&now))
        .map(|&(_, _, vk)| vk)
        .collect();
    // SCARLETT_PRESS_FILE presses reach the first host pad too: with a real pad
    // connected the title listens to that pad, not to the keyboard stand-in.
    let mut pressed = Vec::new();
    super::live_press(&mut pressed);
    down.extend(pressed.iter().map(|k| k.virtual_key));
    down
}

/// The foreground window if it belongs to our process.
fn foreground_window() -> Option<HWND> {
    if pc::text_entry_active() {
        return None;
    }
    let mut process = 0;
    // SAFETY: plain queries; a null window gives process 0.
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        GetWindowThreadProcessId(hwnd, &mut process);
        (process == GetCurrentProcessId()).then_some(hwnd)
    }
}

/// The foreground window is one of ours (the title's or our fallback).
fn focused() -> bool {
    foreground_window().is_some()
}

/// Windows is moving or resizing `hwnd`, or one of its menus is open.
fn window_busy(hwnd: HWND) -> bool {
    let mut info = GUITHREADINFO {
        cbSize: size_of::<GUITHREADINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: plain queries; `info` is initialized with cbSize set.
    unsafe {
        let thread = GetWindowThreadProcessId(hwnd, std::ptr::null_mut());
        thread != 0 && GetGUIThreadInfo(thread, &mut info) != 0 && windows_has_pointer(info.flags)
    }
}

/// Recenters the cursor at `(cx, cy)` and reads back its actual screen
/// position so fractional DPI scaling never introduces phantom drift.
/// Returns `None` if either Win32 call fails.
fn recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
    // SAFETY: recenters the cursor inside our own foreground window.
    if unsafe { SetCursorPos(cx, cy) } == 0 {
        return None;
    }
    let mut settled = POINT::default();
    // SAFETY: valid pointer to our initialized POINT.
    if unsafe { GetCursorPos(&mut settled) } == 0 {
        return None;
    }
    Some((settled.x, settled.y))
}

/// Client area in screen coordinates directly from Win32 `GetWindowInfo`.
fn client_rect_screen(hwnd: HWND) -> Option<(i32, i32, i32, i32)> {
    let mut info = WINDOWINFO {
        cbSize: size_of::<WINDOWINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: valid initialized WINDOWINFO with cbSize set.
    if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
        return None;
    }
    let rc = info.rcClient;
    if rc.right - rc.left < 64 || rc.bottom - rc.top < 64 {
        return None;
    }
    Some((rc.left, rc.top, rc.right, rc.bottom))
}

#[test]
fn host_pads_convert_to_console_pads() {
    let pad = XINPUT_GAMEPAD {
        wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
        bLeftTrigger: 255,
        sThumbLX: -32768,
        sThumbLY: 32767,
        ..Default::default()
    };
    let state = convert(&pad);
    assert_eq!(state.buttons, A | MENU | LEFT);
    assert_eq!(
        (
            state.left_trigger,
            state.left_x,
            state.left_y,
            state.right_x
        ),
        (1.0, -1.0, 1.0, 0.0)
    );
}
