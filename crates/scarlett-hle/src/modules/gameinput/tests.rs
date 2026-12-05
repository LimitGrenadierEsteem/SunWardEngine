/// Pulse length is independent of the number of GPU presents or input polls.
#[test]
fn fast_boot_presses_esc_only_when_asked() {
    for tick in [1,4,16,33,100] {
        let with:Vec<_>=(0..3000).step_by(tick).filter_map(|ms|boot_key(ms,true)).collect();
        let without:Vec<_>=(0..3000).step_by(tick).filter_map(|ms|boot_key(ms,false)).collect();
        assert!(with.iter().any(|k|k.1==0x1B));
        assert!(with.iter().any(|k|k.1==0x0D));
        assert!(without.iter().all(|k|k.1==0x0D));
    }
    for (ms,expected) in [(0,Some(0x0D)),(249,Some(0x0D)),(250,None),
        (749,None),(750,Some(0x1B)),(999,Some(0x1B)),(1000,None),(1499,None),(1500,Some(0x0D))] {
        assert_eq!(boot_key(ms,true).map(|k|k.1),expected);
        assert_eq!(boot_key(ms,false).map(|k|k.1),expected.filter(|&k|k!=0x1B));
    }
}

use std::sync::Arc;

use super::*;

#[test]
fn script_hook_input_snapshot_is_fixed_size_and_copies_host_state() {
    let pads = [
        Some(PadState {
            buttons: 0x1234,
            left_trigger: 0.25,
            right_trigger: 0.75,
            left_x: -0.5,
            left_y: 0.5,
            right_x: 0.0,
            right_y: 1.0,
        }),
        None,
        None,
        None,
    ];
    let keys = [KeyState {
        scan_code: 0x1E,
        code_point: u32::from('a'),
        virtual_key: b'A',
        dead_key: false,
    }];
    let snapshot = make_input_snapshot(&pads, &keys);
    assert_eq!(
        snapshot.size as usize,
        std::mem::size_of::<InputSnapshotV1>()
    );
    assert_eq!(snapshot.version, 1);
    assert_eq!(snapshot.available, 1);
    assert_eq!(snapshot.connected_pads, 1);
    assert_eq!(snapshot.key_count, 1);
    assert_eq!(snapshot.pads[0].buttons, 0x1234);
    assert_eq!(snapshot.pads[0].left_x, -0.5);
    assert_eq!(snapshot.keys[0].scan_code, 0x1E);
    assert_eq!(snapshot.keys[0].virtual_key, u32::from(b'A'));
}

use crate::HleResolver;
use crate::HostPolicy;
use scarlett_loader::Provenance;
use scarlett_pe::ImportSymbol;

#[derive(Default)]
struct FakeHost {
    pads: [Option<PadState>; PADS],
    keys: Vec<KeyState>,
    mouse: PadState,
    native_mouse: Option<MouseState>,
    mouse_active_log: Vec<bool>,
    rumble: Vec<(usize, u16, u16)>,
}

struct Fake(Arc<Mutex<FakeHost>>);

impl Source for Fake {
    fn mouse(&mut self) -> Option<MouseState> {
        self.0.lock().unwrap().native_mouse
    }
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        self.0.lock().unwrap().pads[slot]
    }
    fn keys(&mut self) -> Vec<KeyState> {
        self.0.lock().unwrap().keys.clone()
    }
    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.0.lock().unwrap().rumble.push((slot, low, high));
    }
    fn mouse_pad(&mut self, active: bool) -> PadState {
        let mut host = self.0.lock().unwrap();
        host.mouse_active_log.push(active);
        if active {
            host.mouse
        } else {
            PadState::default()
        }
    }
}

fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
    fake_with(false)
}

fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
    let host = Arc::new(Mutex::new(FakeHost::default()));
    let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
    hub.poll();
    (hub, host)
}

fn key(virtual_key: u8) -> KeyState {
    KeyState {
        scan_code: u32::from(virtual_key) + 0x100,
        virtual_key,
        ..Default::default()
    }
}

fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
    // SAFETY: our objects start with their table, which has the slot.
    let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
    // SAFETY: the caller names the slot's signature.
    unsafe { std::mem::transmute_copy(&f) }
}

/// Device callbacks seen: device index, current and previous status.
type Log = Mutex<Vec<(usize, u32, u32)>>;

extern "system" fn record(
    _token: u64,
    context: *mut c_void,
    device: *const Device,
    _timestamp: u64,
    current: u32,
    previous: u32,
) {
    // SAFETY: the test passes its log and one of the hub's devices.
    let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
    log.lock().unwrap().push((index, current, previous));
}

fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
    type Register = extern "system" fn(
        This,
        *const Device,
        u32,
        u32,
        u32,
        *mut c_void,
        Option<DeviceCallback>,
        *mut u64,
    ) -> HRESULT;
    let mut token = 0;
    let context = log as *const Log as *mut c_void;
    let register = slot::<Register, _>(&hub.object, 0x48);
    let hr = register(
        &hub.object,
        std::ptr::null(),
        kind,
        1,
        enumeration,
        context,
        Some(record),
        &mut token,
    );
    assert_eq!(hr, S_OK);
    assert_ne!(token, 0);
    token
}

fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
    if hr == S_OK {
        Ok(out.cast())
    } else {
        assert!(out.is_null());
        Err(hr)
    }
}

fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
    type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
    let mut out = std::ptr::null();
    let hr =
        slot::<Current, _>(&hub.object, 0x20)(&hub.object, kind, &hub.devices[device], &mut out);
    result(hr, out)
}

fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
    type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
    let mut out = std::ptr::null();
    let device = reading(from).device;
    let hr =
        slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
    result(hr, out)
}

fn pad(reading: *const Reading) -> PadState {
    let mut state = PadState::default();
    let get = slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
    assert!(get(reading, &mut state));
    state
}

fn stamp(reading: *const Reading) -> (u64, u64) {
    let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
    let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
    (time(reading), sequence(reading, GAMEPAD_KIND))
}

fn release(reading: *const Reading) {
    slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
}

#[test]
fn native_mouse_v0_layout_and_vtable_preserve_the_callers_buffer() {
    assert_eq!(size_of::<MouseState>(), 40);
    assert_eq!(std::mem::align_of::<MouseState>(), 8);
    assert_eq!(std::mem::offset_of!(MouseState, buttons), 0);
    assert_eq!(std::mem::offset_of!(MouseState, position_x), 8);
    assert_eq!(std::mem::offset_of!(MouseState, position_y), 16);
    assert_eq!(std::mem::offset_of!(MouseState, wheel_x), 24);
    assert_eq!(std::mem::offset_of!(MouseState, wheel_y), 32);
    let (hub, host) = fake();
    let expected = MouseState {
        buttons: 0x15,
        position_x: -32,
        position_y: 17,
        wheel_x: -120,
        wheel_y: 240,
    };
    host.lock().unwrap().native_mouse = Some(expected);
    hub.poll();
    let r = current(hub, MOUSE_KIND, MOUSE).unwrap();
    let get = slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(r, 0x80);
    #[repr(C)]
    struct Buffer {
        state: MouseState,
        sentinel: [u8; 16],
    }
    let mut buffer = Buffer {
        state: MouseState::default(),
        sentinel: [0xa5; 16],
    };
    assert!(get(r, &mut buffer.state));
    assert_eq!(buffer.state, expected);
    assert_eq!(buffer.sentinel, [0xa5; 16]);
    assert!(!get(r, std::ptr::null_mut()));
    assert_eq!(key_count(r), 0);
    assert_eq!(key_state(r, 0, std::ptr::null_mut()), 0);
    let mut pad_output = PadState::default();
    assert!(!gamepad_state(r, &mut pad_output));
    assert_eq!(reading(r).kind(), MOUSE_KIND);
    assert_eq!(hub.devices[MOUSE].info.supported_input, MOUSE_KIND);
    release(r);

    let keyboard = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
    buffer.state = expected;
    assert!(!get(keyboard, &mut buffer.state));
    assert_eq!(buffer.state, MouseState::default());
    assert_eq!(buffer.sentinel, [0xa5; 16]);
    release(keyboard);
}

#[test]
fn native_mouse_connects_reports_changes_and_walks_its_own_history() {
    let (hub, host) = fake();
    let log = Log::default();
    register(hub, MOUSE_KIND, 2, &log);
    assert!(log.lock().unwrap().is_empty());
    host.lock().unwrap().native_mouse = Some(MouseState::default());
    hub.poll();
    assert_eq!(*log.lock().unwrap(), [(MOUSE, STATUS_CONNECTED, 0)]);
    let first = current(hub, MOUSE_KIND, MOUSE).unwrap();
    host.lock().unwrap().native_mouse = Some(MouseState {
        position_x: 320,
        position_y: -120,
        wheel_y: -240,
        buttons: 1,
        ..Default::default()
    });
    hub.poll();
    let next = current(hub, MOUSE_KIND, MOUSE).unwrap();
    assert!(reading(next).sequence > reading(first).sequence);
    type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
    let mut out = std::ptr::null();
    assert_eq!(
        slot::<Walk, _>(&hub.object, 0x28)(
            &hub.object,
            first,
            MOUSE_KIND,
            &hub.devices[MOUSE],
            &mut out
        ),
        S_OK
    );
    assert_eq!(out.cast::<Reading>(), next);
    release(out.cast());
    assert_eq!(current(hub, GAMEPAD_KIND, MOUSE), Err(READING_NOT_FOUND));
    host.lock().unwrap().native_mouse = None;
    hub.poll();
    assert_eq!(
        log.lock().unwrap().last(),
        Some(&(MOUSE, 0, STATUS_CONNECTED))
    );
    assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
    release(first);
    release(next);
}

#[test]
fn ordinal_one_resolves_to_create() {
    let r = HleResolver::new(HostPolicy::none());
    assert_eq!(
        r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
        Some(Provenance::Hle)
    );
    assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
}

#[test]
fn pads_connect_report_and_disconnect() {
    let (hub, host) = fake();
    let log = Log::default();
    register(hub, GAMEPAD_KIND, 2, &log);
    // Blocking enumeration ran before registration returned: with no
    // host pad the keyboard's stand-in is the only one.
    assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

    host.lock().unwrap().pads[1] = Some(PadState {
        buttons: A,
        left_x: 0.5,
        ..Default::default()
    });
    hub.poll();
    assert_eq!(
        log.lock().unwrap()[1..],
        [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
    );

    let first = current(hub, GAMEPAD_KIND, 1).unwrap();
    assert_eq!(pad(first).buttons, A);
    assert_eq!(pad(first).left_x, 0.5);
    // No change, no new reading.
    hub.poll();
    let again = current(hub, GAMEPAD_KIND, 1).unwrap();
    assert_eq!(again, first);
    release(again);

    std::thread::sleep(Duration::from_millis(2));
    host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
    hub.poll();
    let second = current(hub, GAMEPAD_KIND, 1).unwrap();
    assert_eq!(pad(second).buttons, B);
    let (t1, s1) = stamp(first);
    let (t2, s2) = stamp(second);
    assert!(t2 > t1 && s2 == s1 + 1);
    assert!(t2 <= now());

    // The title's edge check: previous of current, and back again.
    assert_eq!(walk(hub, 0x30, second), Ok(first));
    assert_eq!(walk(hub, 0x28, first), Ok(second));
    assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
    assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
    for r in [first, first, second, second] {
        release(r);
    }

    host.lock().unwrap().pads[1] = None;
    hub.poll();
    assert_eq!(
        log.lock().unwrap()[3..],
        [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
    );
    assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
    // The stand-in is back, at rest.
    let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
    assert_eq!(pad(rest), PadState::default());
    release(rest);
}

#[test]
fn mouse_look_leaves_the_pointer_to_window_drags_and_menus() {
    assert!(!windows_has_pointer(0));
    // GUI_CARETBLINKING (0x1) and GUI_16BITTASK (0x20) are not Windows holding the pointer
    assert!(!windows_has_pointer(0x1 | 0x20));
    for flag in [
        GUI_INMOVESIZE,
        GUI_INMENUMODE,
        GUI_SYSTEMMENUMODE,
        GUI_POPUPMENUMODE,
    ] {
        assert!(windows_has_pointer(flag), "{flag:#x}");
        assert!(windows_has_pointer(flag | 0x1), "{flag:#x} with the caret");
    }
}

#[test]
fn mouse_look_holds_the_pointer_only_after_a_click_in_the_game() {
    let mut c = LookCapture::default();
    // focused, pointer in the game, no click: free
    assert!(!c.update(true, false, true, false));
    // a press on the title bar (outside the client area): free, also while
    // it is dragged into the game with the button still down
    assert!(!c.update(true, false, false, true));
    assert!(!c.update(true, false, true, true));
    assert!(!c.update(true, false, true, false));
    // a click in the game: held, and it stays held after the release
    assert!(c.update(true, false, true, true));
    assert!(c.update(true, false, true, false));
    // the pointer reaching the title bar or the frame frees it
    assert!(!c.update(true, false, false, false));
    assert!(!c.update(true, false, true, false));
    // a drag / a menu frees it, and so does losing the focus
    assert!(c.update(true, false, true, true));
    assert!(!c.update(true, true, true, true));
    assert!(!c.update(true, false, true, false));
    assert!(c.update(true, false, true, true));
    assert!(!c.update(false, false, true, false));
    // the click that brings the window back captures again
    assert!(c.update(true, false, true, true));
}

#[test]
fn mouse_look_turns_into_a_right_stick() {
    let (x, y) = look_stick(48, -12, 1.0, (0.0, 0.0));
    assert!((x - 0.5).abs() < 1e-6 && (y - 0.25).abs() < 1e-6, "{x} {y}");
    let (x, _) = look_stick(0, 0, 1.0, (1.0, 0.0));
    assert!((x - 0.5).abs() < 1e-6);
    assert_eq!(look_stick(1000, 0, 2.0, (0.0, 0.0)).0, 0.5);
}

#[test]
fn keys_feed_the_keyboard_and_the_stand_in_pad() {
    let (hub, host) = fake();
    let log = Log::default();
    register(hub, KEYBOARD_KIND, 2, &log);
    assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

    let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
    host.lock().unwrap().keys = keys.clone();
    hub.poll();
    let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
    let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
    let state = slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
    assert_eq!(count(r), 4);
    let mut got = [KeyState::default(); 8];
    assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
    assert_eq!(got[..4], keys[..]);
    release(r);

    let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
    assert_eq!(
        pad(r),
        PadState {
            buttons: A,
            left_y: 1.0,
            right_x: 1.0,
            right_trigger: 1.0,
            ..Default::default()
        }
    );
    release(r);
    // A keyboard reading is no gamepad reading.
    assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
}

#[test]
fn a_host_pad_feeds_the_one_pad_which_never_goes() {
    let (hub, host) = fake_with(true);
    let log = Log::default();
    register(hub, GAMEPAD_KIND, 2, &log);
    assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
    let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
        Value::Pad(p) => *p,
        Value::Keys(_) | Value::Mouse(_) => unreachable!(),
    };
    host.lock().unwrap().keys = vec![key(b'D')];
    hub.poll();
    assert_eq!(pad(hub).left_x, 1.0);
    // A pad is switched on, in any slot: its input arrives, beside the
    // keyboard's, and no device comes or goes.
    host.lock().unwrap().pads[2] = Some(PadState {
        buttons: A,
        left_y: -0.5,
        ..Default::default()
    });
    hub.poll();
    let p = pad(hub);
    assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
    let device: *const Device = &hub.devices[FALLBACK];
    set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
    assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
    // And off again.
    host.lock().unwrap().pads[2] = None;
    host.lock().unwrap().keys.clear();
    hub.poll();
    assert_eq!(pad(hub), PadState::default());
    assert_eq!(log.lock().unwrap().len(), 1);
    assert!(!hub.state().slots[2].connected);
}

#[test]
fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
    let (hub, host) = fake();
    let log = Log::default();
    let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
    assert!(log.lock().unwrap().is_empty());
    hub.poll();
    assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

    let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
    assert!(unregister(&hub.object, token, 5000));
    host.lock().unwrap().pads[0] = Some(PadState::default());
    hub.poll();
    assert_eq!(log.lock().unwrap().len(), 1);
}

#[test]
fn unregistering_waits_for_a_running_callback() {
    use std::sync::atomic::AtomicBool;
    static INSIDE: AtomicBool = AtomicBool::new(false);
    static LEAVE: AtomicBool = AtomicBool::new(false);
    static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
    extern "system" fn slow(
        token: u64,
        context: *mut c_void,
        _: *const Device,
        _: u64,
        _: u32,
        _: u32,
    ) {
        // From inside its own callback, unregistering fails at once.
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
        if !unregister(context.cast(), token, 0) {
            FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
        }
        INSIDE.store(true, Ordering::SeqCst);
        while !LEAVE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let (hub, host) = fake();
    type Register = extern "system" fn(
        This,
        *const Device,
        u32,
        u32,
        u32,
        *mut c_void,
        Option<DeviceCallback>,
        *mut u64,
    ) -> HRESULT;
    let register = slot::<Register, _>(&hub.object, 0x48);
    let mut token = 0;
    let context = (&raw const hub.object).cast_mut().cast();
    assert_eq!(
        register(
            &hub.object,
            std::ptr::null(),
            GAMEPAD_KIND,
            1,
            0,
            context,
            Some(slow),
            &mut token
        ),
        S_OK
    );
    host.lock().unwrap().pads[1] = Some(PadState::default());
    let poller = std::thread::spawn(|| hub.poll());
    while !INSIDE.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
    assert!(
        !unregister(&hub.object, token, 5000),
        "times out while it runs"
    );
    let leave = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(50));
        LEAVE.store(true, Ordering::SeqCst);
    });
    let start = Instant::now();
    assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
    assert!(start.elapsed() >= Duration::from_millis(40));
    assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
    poller.join().unwrap();
    leave.join().unwrap();
}

#[test]
fn devices_are_found_by_id_and_rumble_reaches_the_host() {
    let (hub, host) = fake();
    host.lock().unwrap().pads[2] = Some(PadState::default());
    hub.poll();
    let device = &hub.devices[2] as *const Device;
    let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
    // SAFETY: the info has the id at +0x20.
    let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
    assert_ne!(id, [0; 32]);

    type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
    let find = slot::<Find, _>(&hub.object, 0x80);
    let mut out = std::ptr::null();
    assert_eq!(find(&hub.object, &id, &mut out), S_OK);
    assert_eq!(out, device.cast());
    assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
    assert!(out.is_null());

    type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
    let rumble = slot::<Rumble, _>(device, 0x50);
    rumble(device, &[0.5, 1.0, 1.0, 1.0]);
    rumble(&hub.devices[FALLBACK], &[1.0; 4]);
    rumble(device, std::ptr::null());
    assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
}

#[test]
fn kbm_maps_pc_style_keys_and_smooths_mouse_look() {
    let keys = vec![
        key(b'W'),
        key(0xA0), // Left Shift -> A (Sprint)
        key(0x20), // Space -> X (Jump)
        key(b'R'), // R -> B (Reload)
        key(b'F'), // F -> Y (Enter/Exit vehicle)
        key(0x09), // Tab -> LB (Weapon wheel)
        key(b'Q'), // Q -> RB (Cover)
        key(0xA2), // Left Ctrl -> L3 (Crouch)
        key(b'C'), // C -> R3 (Look behind), not RT
        key(b'E'), // E -> D-pad Right (Interact)
        key(b'Z'), // Z -> D-pad Down (Minimap), not LT
        key(b'V'), // V -> View (Camera)
        key(0x1B), // Esc -> Menu
    ];
    let mapped = fallback_for(&keys, true);
    assert_eq!(
        mapped.buttons,
        A | X
            | B
            | Y
            | LEFT_SHOULDER
            | RIGHT_SHOULDER
            | LEFT_STICK
            | RIGHT_STICK
            | RIGHT
            | DOWN
            | VIEW
            | MENU
    );
    assert_eq!(mapped.left_y, 1.0);
    assert_eq!(mapped.left_trigger, 0.0);
    assert_eq!(mapped.right_trigger, 0.0);

    // Mouse pad merges cleanly into the stand-in pad.
    let (hub, host) = fake_with(true);
    {
        let mut h = host.lock().unwrap();
        h.keys = vec![key(b'W')];
        h.mouse = PadState {
            buttons: RIGHT_STICK,
            left_trigger: 1.0,
            right_trigger: 1.0,
            right_x: 0.75,
            right_y: -0.25,
            ..Default::default()
        };
    }
    hub.poll();
    let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
    let got = pad(r);
    assert_eq!(got.buttons, RIGHT_STICK);
    assert_eq!(
        (
            got.left_y,
            got.left_trigger,
            got.right_trigger,
            got.right_x,
            got.right_y
        ),
        (1.0, 1.0, 1.0, 0.75, -0.25)
    );
    release(r);

    let mut look = MouseLook::default();
    let (rx, ry) = look.step(20, -10, POLL, 1.0, false);
    assert!(
        (0.3..=1.0).contains(&rx),
        "mouse right should push +right_x, got {rx}"
    );
    assert!(
        (0.15..=1.0).contains(&ry),
        "mouse up (-dy) should push +right_y, got {ry}"
    );
    // Inverted Y flips the vertical axis.
    look.reset();
    let (_, ry_inv) = look.step(0, -10, POLL, 1.0, true);
    assert!(ry_inv < -0.15, "invert_y should flip right_y, got {ry_inv}");
    // Decays back to zero when the mouse stops moving.
    for _ in 0..40 {
        look.step(0, 0, POLL, 1.0, false);
    }
    assert_eq!(look.step(0, 0, POLL, 1.0, false), (0.0, 0.0));
    // Low-sensitivity 1-pixel movement is not swallowed by the rest deadzone.
    let (fine_x, _) = look.step(1, 0, POLL, 0.3, false);
    assert!(
        fine_x > 0.0,
        "1px low-sens motion should stay non-zero, got {fine_x}"
    );

    // Strict boolean env parsing rejects "false", "0", " 0 ", and "".
    assert!(parse_env_flag("1"));
    assert!(parse_env_flag(" true "));
    assert!(parse_env_flag("YES"));
    assert!(!parse_env_flag("0"));
    assert!(!parse_env_flag(" 0 "));
    assert!(!parse_env_flag("false"));
    assert!(!parse_env_flag(""));

    // Dragging a held button from outside (chrome / another app) into the
    // client area must not fire triggers until released and pressed fresh.
    let mut buttons = MouseButtons::default();
    assert_eq!(buttons.update([true, false, false], true), [false; 3]);
    assert_eq!(buttons.update([true, false, false], true), [false; 3]);
    assert_eq!(buttons.update([false, false, false], true), [false; 3]);
    assert_eq!(buttons.update([true, false, false], false), [false; 3]);
    assert_eq!(buttons.update([true, false, false], true), [false; 3]);
    assert_eq!(buttons.update([false, false, false], true), [false; 3]);
    assert_eq!(
        buttons.update([true, false, true], true),
        [true, false, true]
    );
    assert_eq!(
        buttons.update([true, false, true], false),
        [true, false, true]
    );
    assert_eq!(buttons.update([false, false, false], false), [false; 3]);
}

#[test]
fn physical_controller_takeover_disarms_mouse_pad_when_not_one_pad() {
    let (hub, host) = fake_with(false);
    host.lock().unwrap().pads[0] = Some(PadState {
        buttons: A,
        ..Default::default()
    });
    hub.poll();
    assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&false));

    host.lock().unwrap().pads[0] = None;
    hub.poll();
    assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&true));
}
