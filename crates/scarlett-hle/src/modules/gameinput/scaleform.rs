//! Version-checked Scaleform bridge for this title's retained GFx MovieImpl.
//!
//! The console window procedure does not forward host pointer messages. This
//! bridge runs on the title's existing Advance/HandleEvent thread, never from an
//! input worker. Until a loaded menu is verified, SCARLETT_PC_UI=probe only
//! records its file URL, viewport, and title-directed focus/input events.
//!
//! RVAs and field layouts were derived from the installed v1.0.2.1 executable.
//! No executable bytes on disk are modified. A mismatch leaves the table intact.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{MaybeUninit, size_of};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

const MOVIE_VTABLE: usize = 0x0663_6ac0;
const DEFINITION_VTABLE: usize = 0x0663_66f0;
const ADVANCE: usize = 0x0518_89f0;
const HANDLE_EVENT: usize = 0x045b_c360;
const GET_VISIBLE: usize = 0x045b_bdc0;
const GET_FILE_URL: usize = 0x018f_7460;
const SPRITE_VISIBLE: usize = 0x0059_d050;
const ADVANCE_SLOT: usize = 0xb0;
const EVENT_SLOT: usize = 0x110;

type Advance = unsafe extern "win64" fn(usize, f32, u32, bool) -> f32;
type HandleEvent = unsafe extern "win64" fn(usize, usize) -> u32;

struct Bridge {
    base: usize,
    observations: Mutex<Observations>,
    mode: Mode,
    menus: Vec<String>,
    routing: Mutex<Routing>,
    routing_busy: AtomicBool,
}

#[derive(Default)]
struct Observations {
    movies: HashMap<(usize, usize), Observation>,
    events_logged: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Observation {
    url: String,
    viewport: [u32; 13],
    visible: Option<bool>,
    focused: bool,
    mouse_count: u32,
}

static BRIDGE: OnceLock<Bridge> = OnceLock::new();

/// Install before starting any guest thread, while its mapped image is alive.
///
/// # Safety
///
/// The range base..base+size must describe the loaded main PE image. The image
/// must outlive every guest callback. Concurrent installation or unloading is
/// not supported. Only the two verified vtable slots are changed.
pub unsafe fn install(base: usize, size: usize) -> bool {
    if super::pc::profile() != super::pc::Profile::Pc {
        return false;
    }
    if base < 0x10000 || base.checked_add(size).is_none() {
        return false;
    }
    let mode = match std::env::var("SCARLETT_PC_UI").unwrap_or_default().as_str() {
        "off" | "0" => return false,
        "probe" => Mode::Probe,
        "" | "on" | "1" => Mode::On,
        _ => {
            tracing::warn!("PC UI bridge skipped: unknown SCARLETT_PC_UI mode");
            return false;
        }
    };
    let mut menus: Vec<String> = VERIFIED_MENUS.iter().map(|url| (*url).to_owned()).collect();
    // Exact, bounded URLs for a developer-controlled live verification run.
    // A substring, basename, wildcard, or an empty value never matches.
    if let Ok(value) = std::env::var("SCARLETT_PC_UI_MOVIES") {
        for url in value
            .split(';')
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .take(16)
        {
            if url.len() <= 512 && !menus.iter().any(|known| known == url) {
                menus.push(url.to_owned());
            }
        }
    }
    if let Some(bridge) = BRIDGE.get() {
        return bridge.base == base
            && read_copy::<usize>(base + MOVIE_VTABLE + ADVANCE_SLOT)
                == Some(advance_hook as *const () as usize)
            && read_copy::<usize>(base + MOVIE_VTABLE + EVENT_SLOT)
                == Some(handle_event_hook as *const () as usize);
    }
    let slots = [
        (MOVIE_VTABLE + 0x08, 0x0552_d230),
        (MOVIE_VTABLE + 0x50, GET_VISIBLE),
        (MOVIE_VTABLE + 0x68, 0x045b_bef0),
        (MOVIE_VTABLE + ADVANCE_SLOT, ADVANCE),
        (MOVIE_VTABLE + EVENT_SLOT, HANDLE_EVENT),
        (MOVIE_VTABLE + 0x120, 0x045b_cb40),
        (MOVIE_VTABLE + 0x128, 0x045b_cc60),
        (MOVIE_VTABLE + 0x140, 0x045b_cf30),
        (MOVIE_VTABLE + 0x150, 0x045b_cf80),
        (MOVIE_VTABLE + 0x158, 0x045b_cfa0),
        (DEFINITION_VTABLE + 0x60, GET_FILE_URL),
        (0x0663_da30 + 0x1e0, SPRITE_VISIBLE),
        (TEXT_FIELD_VTABLE + 0x1e0, SPRITE_VISIBLE),
        (AVM_TEXT_FIELD_VTABLE + 8, 0x00d0_52f0),
        (EDITOR_VTABLE + 0x10, 0x00eb_4bb0),
    ];
    for (slot, expected) in slots {
        if !inside(size, slot, size_of::<usize>())
            || read_copy::<usize>(base.saturating_add(slot)) != base.checked_add(expected)
        {
            tracing::warn!(slot, "PC UI bridge skipped: guest vtable mismatch");
            return false;
        }
    }
    let signatures: &[(usize, &[u8])] = &[
        (
            ADVANCE,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0xd8, 0, 0, 0,
            ],
        ),
        (
            HANDLE_EVENT,
            &[
                0x55, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x10, 0x01, 0, 0, 0x48, 0x8d,
                0xac, 0x24, 0x80, 0, 0, 0,
            ],
        ),
        (
            GET_VISIBLE,
            &[
                0x48, 0x8b, 0x49, 0x58, 0x48, 0x85, 0xc9, 0x74, 0x0a, 0x48, 0x8b, 0x01, 0x48, 0xff,
                0xa0, 0xe0, 0x01, 0, 0, 0x31, 0xc0, 0xc3,
            ],
        ),
        (0x0552_d230, &[0x48, 0x8b, 0x41, 0x50, 0xc3]),
        (
            SPRITE_VISIBLE,
            &[0x8a, 0x41, 0x6b, 0x24, 0x40, 0xc0, 0xe8, 0x06, 0xc3],
        ),
        (
            GET_FILE_URL,
            &[
                0x48, 0x8b, 0x41, 0x60, 0x48, 0x8b, 0x40, 0x18, 0x48, 0x8b, 0x40, 0x40, 0x48, 0x8b,
                0x40, 0x48, 0x48, 0x83, 0xe0, 0xfc, 0x48, 0x83, 0xc0, 0x0c, 0xc3,
            ],
        ),
        (
            0x045b_bef0,
            &[
                0xc5, 0xfc, 0x10, 0x81, 0xa8, 0, 0, 0, 0xc5, 0xfc, 0x10, 0x89, 0xbc, 0, 0, 0, 0xc5,
                0xfc, 0x11, 0x4a, 0x14, 0xc5, 0xfc, 0x11, 0x02, 0xc5, 0xf8, 0x77, 0xc3,
            ],
        ),
        (
            0x045b_cf30,
            &[
                0x8a, 0x81, 0xd2, 0x52, 0, 0, 0x24, 0x04, 0xc0, 0xe8, 0x02, 0xc3,
            ],
        ),
        (
            0x045b_cf80,
            &[
                0x83, 0xfa, 0x06, 0xb8, 0x06, 0, 0, 0, 0x0f, 0x42, 0xc2, 0x89, 0x81, 0xd8, 0x23, 0,
                0, 0xc3,
            ],
        ),
        (0x045b_cfa0, &[0x8b, 0x81, 0xd8, 0x23, 0, 0, 0xc3]),
    ];
    for (rva, expected) in signatures.iter().chain(ROUTING_SIGNATURES.iter()) {
        if !inside(size, *rva, expected.len())
            || !read_bytes(base.saturating_add(*rva), expected.len())
                .is_some_and(|actual| actual == *expected)
        {
            tracing::warn!(rva, "PC UI bridge skipped: guest function mismatch");
            return false;
        }
    }
    let first = base + MOVIE_VTABLE + ADVANCE_SLOT;
    let length = EVENT_SLOT - ADVANCE_SLOT + size_of::<usize>();
    let mut old_protection = 0;
    // SAFETY: all addresses and expected slot contents were checked above.
    if unsafe {
        VirtualProtect(
            first as *const c_void,
            length,
            PAGE_READWRITE,
            &mut old_protection,
        )
    } == 0
    {
        tracing::warn!("PC UI bridge skipped: could not protect guest vtable");
        return false;
    }
    let bridge = Bridge {
        base,
        observations: Mutex::new(Observations::default()),
        mode,
        menus,
        routing: Mutex::new(Routing::default()),
        routing_busy: AtomicBool::new(false),
    };
    if BRIDGE.set(bridge).is_err() {
        let mut ignored = 0;
        // SAFETY: restore the exact original protection on the same range.
        unsafe { VirtualProtect(first as *const c_void, length, old_protection, &mut ignored) };
        return false;
    }
    // SAFETY: loader calls this before guest threads start, and these slots are
    // writable, pointer-aligned, and have known Win64-compatible signatures.
    unsafe {
        (first as *mut usize).write(advance_hook as *const () as usize);
        ((base + MOVIE_VTABLE + EVENT_SLOT) as *mut usize)
            .write(handle_event_hook as *const () as usize);
    }
    let mut ignored = 0;
    // SAFETY: restore the exact protection returned by VirtualProtect.
    let restored =
        unsafe { VirtualProtect(first as *const c_void, length, old_protection, &mut ignored) }
            != 0;
    if !restored {
        // Do not leave an active bridge installed if protection could not be
        // restored. The mapped image is still writable at this point.
        let restored_after_rollback = unsafe {
            (first as *mut usize).write(base + ADVANCE);
            ((base + MOVIE_VTABLE + EVENT_SLOT) as *mut usize).write(base + HANDLE_EVENT);
            VirtualProtect(first as *const c_void, length, old_protection, &mut ignored)
        } != 0;
        if !restored_after_rollback {
            tracing::error!(
                "PC UI bridge original slots restored, but vtable page remains writable"
            );
        }
        tracing::error!("PC UI bridge rolled back: vtable protection restore failed");
        return false;
    }
    tracing::info!(
        ?mode,
        "PC UI bridge installed; only exact verified menu URLs may own pointer input"
    );
    true
}

fn inside(size: usize, offset: usize, length: usize) -> bool {
    offset.checked_add(length).is_some_and(|end| end <= size)
}

fn read_copy<T: Copy>(address: usize) -> Option<T> {
    if address < 0x10000 || address.checked_add(size_of::<T>()).is_none() {
        return None;
    }
    let mut value = MaybeUninit::<T>::uninit();
    let mut bytes_read = 0;
    // SAFETY: ReadProcessMemory validates source accessibility and fills a
    // complete, properly aligned output. Call sites use only plain integer data.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            value.as_mut_ptr().cast(),
            size_of::<T>(),
            &mut bytes_read,
        )
    };
    if ok != 0 && bytes_read == size_of::<T>() {
        // SAFETY: all bytes of the plain-data value have been initialized.
        Some(unsafe { value.assume_init() })
    } else {
        None
    }
}

fn read_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut bytes_read = 0;
    // SAFETY: the source is checked by ReadProcessMemory, output has length bytes.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            length,
            &mut bytes_read,
        )
    };
    (ok != 0 && bytes_read == length).then_some(bytes)
}

fn file_url(definition: usize) -> Option<String> {
    // Exact pointer chain from the validated GetFileURL body. Reading instead
    // of calling lets an unexpected/partially initialized definition fail closed.
    let a = read_copy::<usize>(definition.checked_add(0x60)?)?;
    let b = read_copy::<usize>(a.checked_add(0x18)?)?;
    let c = read_copy::<usize>(b.checked_add(0x40)?)?;
    let string = read_copy::<usize>(c.checked_add(0x48)?)? & !3;
    let start = string.checked_add(12)?;
    let mut bytes = Vec::new();
    for offset in (0..512).step_by(32) {
        let block = read_copy::<[u8; 32]>(start.checked_add(offset)?)?;
        for byte in block {
            if byte == 0 {
                return String::from_utf8(bytes).ok();
            }
            if byte < 0x20 {
                return None;
            }
            bytes.push(byte);
        }
    }
    None
}

fn sprite_visible(movie: usize, base: usize) -> Option<bool> {
    let sprite = read_copy::<usize>(movie.checked_add(0x58)?)?;
    if sprite == 0 {
        return Some(false);
    }
    let vtable = read_copy::<usize>(sprite)?;
    if read_copy::<usize>(vtable.checked_add(0x1e0)?)? != base + SPRITE_VISIBLE {
        return None;
    }
    Some(read_copy::<u8>(sprite.checked_add(0x6b)?)? & 0x40 != 0)
}

fn observe(movie: usize) -> Option<(usize, Observation)> {
    let bridge = BRIDGE.get()?;
    if read_copy::<usize>(movie)? != bridge.base + MOVIE_VTABLE {
        return None;
    }
    let definition = read_copy::<usize>(movie.checked_add(0x50)?)?;
    if read_copy::<usize>(definition)? != bridge.base + DEFINITION_VTABLE {
        return None;
    }
    let url = file_url(definition)?;
    let viewport = read_copy::<[u32; 13]>(movie.checked_add(0xa8)?)?;
    let focused = read_copy::<u8>(movie.checked_add(0x52d2)?)? & 4 != 0;
    let mouse_count = read_copy::<u32>(movie.checked_add(0x23d8)?)?;
    // Exact concrete accessor at Sprite vslot 0x1e0 is the validated nine-byte
    // read of flags+0x6b. No guest getter or virtual function is called.
    let visible = sprite_visible(movie, bridge.base);
    Some((
        definition,
        Observation {
            url,
            viewport,
            visible,
            focused,
            mouse_count,
        },
    ))
}

fn probe(movie: usize) {
    let Some(bridge) = BRIDGE.get() else { return };
    let definition = read_copy::<usize>(movie.saturating_add(0x50)).unwrap_or(0);
    {
        let observations = bridge
            .observations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if observations.movies.len() >= 128
            && !observations.movies.contains_key(&(movie, definition))
        {
            return;
        }
    }
    let Some((definition, value)) = observe(movie) else {
        return;
    };
    let should_log = {
        let mut observations = bridge
            .observations
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let key = (movie, definition);
        if observations.movies.get(&key) == Some(&value)
            || observations.movies.len() >= 128 && !observations.movies.contains_key(&key)
        {
            false
        } else {
            observations.movies.insert(key, value.clone());
            true
        }
    };
    if should_log {
        tracing::info!(
            movie = format_args!("{movie:#x}"),
            definition = format_args!("{definition:#x}"),
            url = %value.url,
            viewport = ?value.viewport,
            visible = ?value.visible,
            focused = value.focused,
            mouse_count = value.mouse_count,
            thread = unsafe { GetCurrentThreadId() },
            "PC UI movie probe"
        );
    }
}

unsafe extern "win64" fn advance_hook(
    movie: usize,
    delta: f32,
    catch_up: u32,
    capture: bool,
) -> f32 {
    let Some(bridge) = BRIDGE.get() else {
        return 0.0;
    };
    let _ = std::panic::catch_unwind(|| probe(movie));
    let gate = (bridge.mode == Mode::On)
        .then(|| RoutingGate::acquire(bridge))
        .flatten();
    let work = if gate.is_some() {
        std::panic::catch_unwind(|| prepare_frame(bridge, movie))
            .ok()
            .flatten()
    } else {
        None
    };
    // No Rust mutex is held while any guest function or script executes.
    let original: Advance = unsafe { std::mem::transmute(bridge.base + ADVANCE) };
    let result = unsafe { original(movie, delta, catch_up, capture) };
    if let Some(work) = work {
        let _ = std::panic::catch_unwind(|| finish_frame(bridge, movie, work));
    }
    drop(gate);
    result
}

unsafe extern "win64" fn handle_event_hook(movie: usize, event: usize) -> u32 {
    let Some(bridge) = BRIDGE.get() else { return 0 };
    let _ = std::panic::catch_unwind(|| {
        let Some(kind) = read_copy::<u32>(event) else {
            return;
        };
        note_title_event(bridge, movie, kind);
        let log = {
            let mut observations = bridge
                .observations
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if observations.events_logged < 64 {
                observations.events_logged += 1;
                true
            } else {
                false
            }
        };
        if log {
            let url = observe(movie)
                .map(|(_, value)| value.url)
                .unwrap_or_default();
            tracing::info!(
                movie = format_args!("{movie:#x}"),
                kind,
                url,
                "PC UI title event probe"
            );
        }
    });
    // SAFETY: original target and ABI validated; event is forwarded unchanged.
    let original: HandleEvent = unsafe { std::mem::transmute(bridge.base + HANDLE_EVENT) };
    unsafe { original(movie, event) }
}

// Filled only with URLs that passed live hover, miss, distinct-button and text
// tests. The test environment allowlist is exact and is not persisted here.
const VERIFIED_MENUS: &[&str] = &[];
const TEXT_FIELD_VTABLE: usize = 0x0663_79a0;
const AVM_TEXT_FIELD_VTABLE: usize = 0x0663_def0;
const AS3_TEXT_FIELD_VTABLE: usize = 0x0672_ad10;
const EDITOR_VTABLE: usize = 0x0663_9240;
const SET_MOUSE_COUNT: usize = 0x045b_cf80;
const HIT_TEST: usize = 0x045b_cc60;
const EVENT_LIMIT: usize = 32;
const QUEUE_RESERVE: usize = 32;
const CANDIDATE_LIFETIME: Duration = Duration::from_millis(900);
const TRANSITION_GUARD: Duration = Duration::from_millis(600);

// The guards cover the exact retained data layouts, in addition to the Movie
// accessors checked above. These are guest bytes, not assumptions from an SDK.
const ROUTING_SIGNATURES: &[(usize, &[u8])] = &[
    (
        0x045b_c7d7,
        &[
            0x8b, 0x5f, 0x18, 0x3b, 0x9e, 0xd8, 0x23, 0, 0, 0x0f, 0x83, 0xa4, 2, 0, 0,
        ],
    ),
    (
        0x045b_c819,
        &[
            0x8a, 0x47, 0x14, 0xb9, 1, 0, 0, 0, 0x48, 0x81, 0xc6, 0x68, 2, 0, 0,
        ],
    ),
    (
        0x045b_c7ae,
        &[
            0x8a, 0x47, 0x0c, 0x44, 0x8b, 0x4f, 8, 0x48, 0x81, 0xc6, 0x68, 2, 0, 0,
        ],
    ),
    (
        0x045b_db20,
        &[
            0x48, 0x8b, 0x81, 0x40, 0x1f, 0, 0, 0x48, 0x8b, 0x91, 0x48, 0x1f, 0, 0, 0x48, 0x83,
            0xfa, 0x64,
        ],
    ),
    (
        0x04d7_4ca7,
        &[
            0x0f, 0xb6, 0x81, 0xa4, 0x52, 0, 0, 0x48, 0x89, 0xd6, 0xb3, 1, 0x48, 0x8d, 4, 0x40,
            0xc1, 0xe0, 5, 0x48, 0x8b, 0x94, 1, 0xc8, 0x4c, 0, 0,
        ],
    ),
    (0x00eb_4bb0, &[0x8a, 0x81, 0xa0, 0, 0, 0, 0x24, 1, 0xc3]),
    (0x00d0_52f0, &[0x48, 0x8d, 0x41, 0x38, 0xc3]),
    (
        0x013c_c740,
        &[
            0xc5, 0xfb, 0x10, 0xa1, 0xb8, 0, 0, 0, 0xc5, 0xfb, 0x10, 0x81, 0, 1, 0, 0,
        ],
    ),
    (
        HIT_TEST,
        &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81,
            0xec, 0xd8, 0, 0, 0,
        ],
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Probe,
    On,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Identity {
    movie: usize,
    definition: usize,
    root: usize,
    url: String,
}

#[derive(Clone)]
struct Candidate {
    identity: Identity,
    seen: Instant,
    eligible: bool,
    guarded: bool,
    blocked: bool,
    hint: u64,
}

#[derive(Default)]
struct Routing {
    candidates: HashMap<Identity, Candidate>,
    hints: HashMap<(usize, usize), u64>,
    next_hint: u64,
    owner: Option<Session>,
    retired: Vec<Session>,
    last_known_menu: Option<Instant>,
    click_logs: usize,
    last_window: usize,
}

#[derive(Clone)]
struct Session {
    identity: Identity,
    original_mouse_count: u32,
    last_sequence: u64,
    epoch: u64,
    capture_epoch: u64,
    window: usize,
    physical_buttons: u32,
    sent_buttons: u32,
    neutral_pending: bool,
    pointer_outside: bool,
    wheel_y: i64,
    last_point: (f32, f32),
    text_field: Option<usize>,
    last_char_sequence: u64,
    observed_at: Instant,
    thread: u32,
}

struct Frame {
    session: Session,
    retiring: bool,
    restore_after_advance: bool,
    click_sequence: Option<u64>,
    remaining_budget: usize,
}

struct RoutingGate<'a>(&'a AtomicBool);
impl<'a> RoutingGate<'a> {
    fn acquire(bridge: &'a Bridge) -> Option<Self> {
        bridge
            .routing_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self(&bridge.routing_busy))
    }
}
impl Drop for RoutingGate<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

// Guest HandleEvent at 45bc6ff/45bc7e6 loads x,y from +8,+12.
// At45bc819 it loads button from+20 and mouse index from+24. Wheel45bc881
// reads scroll at+16. Char45bc7ae reads scalar+8 and keyboard index+12.
// All inherit Type:u32 at0 and Modifiers:u8 at4, with three padding bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MouseEvent {
    kind: u32,
    modifiers: u8,
    pad: [u8; 3],
    x: f32,
    y: f32,
    scroll: f32,
    button: u32,
    mouse_index: u32,
}
impl MouseEvent {
    fn new(kind: u32, point: (f32, f32), button: u32) -> Self {
        Self {
            kind,
            modifiers: 0,
            pad: [0; 3],
            x: point.0,
            y: point.1,
            scroll: 0.0,
            button,
            mouse_index: 0,
        }
    }
}
#[repr(C)]
struct CharacterEvent {
    kind: u32,
    modifiers: u8,
    pad: [u8; 3],
    scalar: u32,
    keyboard_index: u8,
    trailing: [u8; 3],
}
const _: () = assert!(size_of::<MouseEvent>() == 28);
const _: () = assert!(size_of::<CharacterEvent>() == 16);

#[derive(Clone, Copy, Debug)]
struct Viewport {
    buffer_width: f32,
    buffer_height: f32,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
}
impl Viewport {
    fn decode(words: &[u32; 13]) -> Option<Self> {
        let left = words[2] as i32;
        let top = words[3] as i32;
        if words[0] == 0
            || words[1] == 0
            || words[0] > 32768
            || words[1] > 32768
            || words[4] == 0
            || words[5] == 0
            || left < 0
            || top < 0
            || (left as u64 + words[4] as u64) > words[0] as u64
            || (top as u64 + words[5] as u64) > words[1] as u64
        {
            return None;
        }
        // Flags must be reviewed from the live menu probe before broadening.
        // Rotated or render-texture viewports cannot use host client coordinates.
        if words[10] != 0 {
            return None;
        }
        Some(Self {
            buffer_width: words[0] as f32,
            buffer_height: words[1] as f32,
            left: left as f32,
            top: top as f32,
            width: words[4] as f32,
            height: words[5] as f32,
        })
    }
    fn map(self, x: f32, y: f32) -> Option<((f32, f32), bool)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        // Guest13cc740 constructs its matrix from viewport Width/Height and
        // movie ViewRect, excluding Left/Top. HandleEvent inverts this matrix.
        let point = (
            x * self.buffer_width - self.left,
            y * self.buffer_height - self.top,
        );
        let inside =
            point.0 >= 0.0 && point.1 >= 0.0 && point.0 < self.width && point.1 < self.height;
        Some((point, inside))
    }
}

fn identity(movie: usize, definition: usize, observation: &Observation) -> Option<Identity> {
    Some(Identity {
        movie,
        definition,
        root: read_copy::<usize>(movie.checked_add(0x58)?)?,
        url: observation.url.clone(),
    })
}

fn note_title_event(bridge: &Bridge, movie: usize, kind: u32) {
    if bridge.mode != Mode::On || !matches!(kind, 5 | 6 | 8 | 9) {
        return;
    }
    let Some(definition) = read_copy::<usize>(movie.saturating_add(0x50)) else {
        return;
    };
    let Some(url) = file_url(definition) else {
        return;
    };
    if !bridge.menus.iter().any(|known| known == &url) {
        return;
    }
    let mut routing = bridge
        .routing
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if routing.hints.len() >= 128 && !routing.hints.contains_key(&(movie, definition)) {
        return;
    }
    routing.next_hint = routing.next_hint.saturating_add(1);
    let hint = if kind == 9 { 0 } else { routing.next_hint };
    routing.hints.insert((movie, definition), hint);
}

fn choose_candidate<'a>(
    candidates: impl Iterator<Item = &'a Candidate>,
    now: Instant,
) -> (Option<Identity>, bool) {
    let recent: Vec<_> = candidates
        .filter(|candidate| now.saturating_duration_since(candidate.seen) <= CANDIDATE_LIFETIME)
        .collect();
    let known = recent.iter().any(|candidate| candidate.guarded);
    if recent.iter().any(|candidate| candidate.blocked) {
        return (None, known);
    }
    let eligible: Vec<_> = recent
        .into_iter()
        .filter(|candidate| candidate.eligible)
        .collect();
    if eligible.len() == 1 {
        return (Some(eligible[0].identity.clone()), true);
    }
    // A native title focus/key event resolves overlap; pointer position alone
    // cannot prove which of two overlapping movies owns a modal.
    if eligible.len() > 1 {
        if let Some(best) = eligible.iter().max_by_key(|candidate| candidate.hint) {
            if best.hint != 0
                && eligible
                    .iter()
                    .filter(|candidate| candidate.hint == best.hint)
                    .count()
                    == 1
            {
                return (Some(best.identity.clone()), true);
            }
        }
        return (None, true);
    }
    (None, known)
}

fn keyboard_eligible(session: &Session) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    session.window != 0
        && session.epoch == super::pc::focus_epoch()
        && session.capture_epoch == super::pc::capture_epoch()
        && !super::pc::text_entry_active()
        && !super::CURSOR_LOCKED.load(Ordering::Acquire)
        && unsafe { GetForegroundWindow() as usize } == session.window
}

fn available_events(movie: usize, reserve: usize) -> usize {
    // InputQueue is movie+268; ringCount is queue+1f48, capacity100.
    // Push45bdb20 otherwise overwrites the oldest record. Reserve room for the
    // title's native key/controller events instead of filling that ring.
    read_copy::<u64>(movie.saturating_add(0x21b0))
        .filter(|count| *count <= 100)
        .map(|count| {
            100usize
                .saturating_sub(count as usize)
                .saturating_sub(reserve)
        })
        .unwrap_or(0)
        .min(EVENT_LIMIT)
}

fn set_mouse_count(bridge: &Bridge, movie: usize, count: u32) {
    type SetMouseCount = unsafe extern "win64" fn(usize, u32);
    // Only a current, observed Movie passed by the guest is used here.
    let function: SetMouseCount = unsafe { std::mem::transmute(bridge.base + SET_MOUSE_COUNT) };
    unsafe { function(movie, count) };
}

fn dispatch_mouse(bridge: &Bridge, movie: usize, events: &[MouseEvent]) {
    let original: HandleEvent = unsafe { std::mem::transmute(bridge.base + HANDLE_EVENT) };
    for event in events {
        unsafe { original(movie, event as *const MouseEvent as usize) };
    }
}

fn neutralize(bridge: &Bridge, session: &mut Session) -> bool {
    let count = session.sent_buttons.count_ones() as usize;
    if count > available_events(session.identity.movie, 0) {
        session.neutral_pending = true;
        return false;
    }
    let point = (-10000.0, -10000.0);
    let events: Vec<_> = (0..5)
        .filter(|button| session.sent_buttons & (1 << button) != 0)
        .map(|button| MouseEvent::new(3, point, button))
        .collect();
    dispatch_mouse(bridge, session.identity.movie, &events);
    session.sent_buttons = 0;
    session.neutral_pending = false;
    session.last_point = point;
    true
}

fn fresh_session(
    key: Identity,
    value: &Observation,
    pointer: super::pc::PointerSnapshot,
    now: Instant,
) -> Session {
    Session {
        identity: key,
        original_mouse_count: value.mouse_count,
        last_sequence: pointer.sequence,
        epoch: pointer.epoch,
        capture_epoch: super::pc::capture_epoch(),
        window: pointer.window,
        physical_buttons: pointer.buttons & 31,
        sent_buttons: 0,
        neutral_pending: false,
        pointer_outside: false,
        wheel_y: pointer.wheel_y,
        last_point: (-10000.0, -10000.0),
        text_field: None,
        last_char_sequence: super::pc::latest_char_sequence(),
        observed_at: now,
        thread: unsafe { GetCurrentThreadId() },
    }
}

fn editable_focus(bridge: &Bridge, movie: usize) -> Option<usize> {
    let group = read_copy::<u8>(movie.checked_add(0x52a4)?)? as usize;
    let groups = read_copy::<u32>(movie.checked_add(0x52a0)?)? as usize;
    if group >= groups || groups > 16 {
        return None;
    }
    let weak = read_copy::<usize>(movie.checked_add(0x4cc8 + group * 0x60)?)?;
    let character = read_copy::<usize>(weak.checked_add(8)?)?;
    if read_copy::<u32>(character.checked_add(8)?)? == 0
        || read_copy::<usize>(character)? != bridge.base + TEXT_FIELD_VTABLE
        || read_copy::<u8>(character.checked_add(0x6b)?)? & 0x40 == 0
    {
        return None;
    }
    let avm_words = read_copy::<u8>(character.checked_add(0x6d)?)? as usize;
    if avm_words * 4 != 0x138 {
        return None;
    }
    let avm = character.checked_add(0x138)?;
    if read_copy::<usize>(avm)? != bridge.base + AVM_TEXT_FIELD_VTABLE {
        return None;
    }
    // Stage.focus's getter calls vslot8 (validated lea rax,[rcx+38]), subtracts
    //38, then uses +10 or +8, clearing the tagged pointer's lowest bit.
    let mut as3 = read_copy::<usize>(avm.checked_add(0x10)?)?;
    if as3 == 0 {
        as3 = read_copy::<usize>(avm.checked_add(8)?)?;
    }
    as3 &= !1;
    if read_copy::<usize>(as3)? != bridge.base + AS3_TEXT_FIELD_VTABLE
        || read_copy::<usize>(as3.checked_add(0x88)?)? != character
    {
        return None;
    }
    let document = read_copy::<usize>(character.checked_add(0xe0)?)?;
    let editor = read_copy::<usize>(document.checked_add(0xd0)?)?;
    if read_copy::<usize>(editor)? != bridge.base + EDITOR_VTABLE
        || read_copy::<u8>(editor.checked_add(0xa0)?)? & 1 != 0
    {
        return None;
    }
    Some(character)
}

fn send_characters(
    bridge: &Bridge,
    session: &mut Session,
    minimum_pointer: Option<u64>,
    maximum_pointer: u64,
    limit: usize,
) -> usize {
    if session.text_field.is_none() || session.neutral_pending || !keyboard_eligible(session) {
        return 0;
    }
    let events = super::pc::char_events(session.last_char_sequence);
    if events
        .first()
        .is_some_and(|event| event.sequence != session.last_char_sequence.saturating_add(1))
    {
        session.last_char_sequence = super::pc::latest_char_sequence();
        return 0;
    }
    let mut budget = available_events(session.identity.movie, QUEUE_RESERVE)
        .min(16)
        .min(limit);
    let initial_budget = budget;
    let original: HandleEvent = unsafe { std::mem::transmute(bridge.base + HANDLE_EVENT) };
    for value in events {
        // Characters after an unprocessed pointer edge wait for its Advance.
        if value.pointer_sequence > maximum_pointer {
            break;
        }
        if value.epoch != session.epoch
            || minimum_pointer.is_some_and(|minimum| value.pointer_sequence < minimum)
            || char::from_u32(value.scalar).is_none()
        {
            session.last_char_sequence = value.sequence;
            continue;
        }
        if budget == 0 {
            break;
        }
        let event = CharacterEvent {
            kind: 29,
            modifiers: 0,
            pad: [0; 3],
            scalar: value.scalar,
            keyboard_index: 0,
            trailing: [0; 3],
        };
        unsafe {
            original(
                session.identity.movie,
                &event as *const CharacterEvent as usize,
            )
        };
        session.last_char_sequence = value.sequence;
        budget -= 1;
    }
    initial_budget - budget
}

struct PointerPlan {
    events: Vec<MouseEvent>,
    click: Option<u64>,
}
fn compact_moves(
    session: &Session,
    snapshots: &[super::pc::PointerSnapshot],
) -> Vec<super::pc::PointerSnapshot> {
    let mut output: Vec<super::pc::PointerSnapshot> = Vec::new();
    let mut pending_move = false;
    let mut buttons = session.physical_buttons;
    let mut wheel = session.wheel_y;
    for snapshot in snapshots {
        if snapshot.epoch != session.epoch || snapshot.window != session.window {
            output.push(*snapshot);
            break;
        }
        let edge = snapshot.buttons & 31 != buttons || snapshot.wheel_y != wheel;
        if !edge && pending_move {
            *output.last_mut().unwrap() = *snapshot;
        } else {
            output.push(*snapshot);
        }
        pending_move = !edge;
        buttons = snapshot.buttons & 31;
        wheel = snapshot.wheel_y;
    }
    output
}

fn plan_pointer(
    session: &mut Session,
    viewport: Viewport,
    snapshots: &[super::pc::PointerSnapshot],
    budget: usize,
) -> PointerPlan {
    let snapshots = compact_moves(session, snapshots);
    let mut output = PointerPlan {
        events: Vec::new(),
        click: None,
    };
    for snapshot in &snapshots {
        if snapshot.epoch != session.epoch || snapshot.window != session.window {
            break;
        }
        let Some((point, inside)) = viewport.map(snapshot.x, snapshot.y) else {
            break;
        };
        let physical = snapshot.buttons & 31;
        let releases = if inside {
            session.sent_buttons & !physical
        } else {
            session.sent_buttons
        };
        let presses = if inside {
            physical & !session.physical_buttons
        } else {
            0
        };
        // At most one activating left press per Advance. This puts a script/
        // focus boundary between two rapid clicks and lets post-click Unicode
        // reach the field established by the first click in the right order.
        if presses & 1 != 0 && output.click.is_some() {
            break;
        }
        let wheel = (snapshot.wheel_y - session.wheel_y) / 120;
        let movement = point != session.last_point;
        let required = releases.count_ones() as usize
            + presses.count_ones() as usize
            + usize::from(wheel != 0)
            + usize::from(movement);
        if output.events.len() + required > budget {
            break;
        }
        if movement {
            output.events.push(MouseEvent::new(1, point, 0));
        }
        for button in 0..5 {
            if releases & (1 << button) != 0 {
                output.events.push(MouseEvent::new(3, point, button));
            }
        }
        for button in 0..5 {
            if presses & (1 << button) != 0 {
                output.events.push(MouseEvent::new(2, point, button));
                if button == 0 {
                    output.click = Some(snapshot.sequence);
                }
            }
        }
        if wheel != 0 && inside {
            let mut event = MouseEvent::new(4, point, 0);
            event.scroll = wheel.clamp(-16, 16) as f32;
            output.events.push(event);
        }
        session.physical_buttons = physical;
        session.sent_buttons = (session.sent_buttons & !releases) | presses;
        session.last_point = point;
        if inside {
            session.wheel_y += wheel.clamp(-16, 16) * 120;
        } else {
            session.wheel_y = snapshot.wheel_y;
        }
        session.last_sequence = snapshot.sequence;
    }
    output
}

fn rebase_pointer(session: &mut Session, pointer: Option<super::pc::PointerSnapshot>) {
    if let Some(pointer) = pointer {
        session.last_sequence = pointer.sequence;
        session.physical_buttons = pointer.buttons & 31;
        session.wheel_y = pointer.wheel_y;
    }
}

fn rebase(session: &mut Session, pointer: Option<super::pc::PointerSnapshot>) {
    rebase_pointer(session, pointer);
    session.last_char_sequence = super::pc::latest_char_sequence();
}

fn characters_pending_through(
    events: &[super::pc::CharSnapshot],
    after: u64,
    epoch: u64,
    boundary: u64,
) -> bool {
    events.iter().any(|event| {
        event.sequence > after && event.epoch == epoch && event.pointer_sequence <= boundary
    })
}

fn character_boundary(session: &Session, snapshots: &[super::pc::PointerSnapshot]) -> u64 {
    let mut last = session.last_sequence;
    for snapshot in snapshots {
        if snapshot.epoch != session.epoch || snapshot.window != session.window {
            break;
        }
        if snapshot.buttons & 31 != session.physical_buttons || snapshot.wheel_y != session.wheel_y
        {
            return snapshot.sequence.saturating_sub(1);
        }
        last = snapshot.sequence;
    }
    last
}

fn prepare_frame(bridge: &Bridge, movie: usize) -> Option<Frame> {
    let now = Instant::now();
    let (definition, value) = observe(movie)?;
    let key = identity(movie, definition, &value)?;
    let viewport = Viewport::decode(&value.viewport);
    let known = bridge.menus.iter().any(|url| url == &value.url);
    let guarded = known && value.visible != Some(false);
    let eligible = guarded
        && value.visible == Some(true)
        && value.focused
        && value.mouse_count <= 1
        && viewport.is_some();
    let blocked = guarded && value.focused && !eligible;
    let pointer = super::pc::pointer_snapshot();
    let (mut session, retiring, created) = {
        let mut routing = bridge
            .routing
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        routing.candidates.retain(|_, candidate| {
            now.saturating_duration_since(candidate.seen) < Duration::from_secs(3)
        });
        // A newly visible known popup invalidates a stale focus/key hint from
        // its background movie. A hint already sent to this popup is retained.
        let newly_eligible = eligible
            && !routing
                .candidates
                .get(&key)
                .is_some_and(|candidate| candidate.eligible);
        if newly_eligible {
            routing
                .hints
                .retain(|identity, _| *identity == (movie, definition));
            for candidate in routing.candidates.values_mut() {
                candidate.hint = 0;
            }
        }
        let hint = routing
            .hints
            .get(&(movie, definition))
            .copied()
            .unwrap_or(0);
        if known && (routing.candidates.len() < 128 || routing.candidates.contains_key(&key)) {
            routing.candidates.insert(
                key.clone(),
                Candidate {
                    identity: key.clone(),
                    seen: now,
                    eligible,
                    guarded,
                    blocked,
                    hint,
                },
            );
        }
        let (selected, any_known) = choose_candidate(routing.candidates.values(), now);
        if any_known {
            routing.last_known_menu = Some(now);
        }
        let protect = any_known
            || routing
                .last_known_menu
                .is_some_and(|time| now.saturating_duration_since(time) < TRANSITION_GUARD);
        if let Some(pointer) = pointer {
            routing.last_window = pointer.window;
        }
        let foreground = pointer.is_some()
            || routing.owner.as_ref().is_some_and(keyboard_eligible)
            || routing.last_window != 0
                && unsafe {
                    windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow() as usize
                } == routing.last_window
                && !super::pc::text_entry_active()
                && !super::CURSOR_LOCKED.load(Ordering::Acquire);
        // Known overlapping menus and their transition interval own all clicks.
        // Ambiguity must never become LMB->padA on a highlighted background item.
        super::pc::set_pointer_owner(protect && foreground);
        if routing
            .owner
            .as_ref()
            .is_some_and(|owner| Some(&owner.identity) != selected.as_ref())
        {
            let owner = routing.owner.take().unwrap();
            if routing.retired.len() < 16 {
                routing.retired.push(owner);
            }
            super::pc::set_ui_text_focus(false);
        }
        if let Some(index) = routing
            .retired
            .iter()
            .position(|session| session.identity == key)
        {
            (routing.retired.swap_remove(index), true, false)
        } else if selected.as_ref() == Some(&key) {
            if let Some(owner) = routing.owner.take() {
                (owner, false, false)
            } else {
                let pointer = pointer?;
                (
                    fresh_session(key.clone(), &value, pointer, now),
                    false,
                    true,
                )
            }
        } else {
            return None;
        }
    };
    if session.thread != unsafe { GetCurrentThreadId() } {
        // Never transfer guest input calls across UI threads. The known-menu
        // click guard remains active even when native dispatch must be refused.
        super::pc::set_ui_text_focus(false);
        return None;
    }
    if now.saturating_duration_since(session.observed_at) > Duration::from_secs(3) {
        // This is the current validated instance, so offscreen release is safe;
        // fresh presses/characters accumulated through a stall are discarded.
        if neutralize(bridge, &mut session) {
            rebase(&mut session, pointer);
        }
    }
    session.observed_at = now;
    if retiring {
        let released = neutralize(bridge, &mut session);
        return Some(Frame {
            session,
            retiring: true,
            restore_after_advance: released,
            click_sequence: None,
            remaining_budget: 0,
        });
    }
    if created {
        set_mouse_count(bridge, movie, 1);
        // Initial state is a baseline: a held click which opened this movie is
        // not replayed into it. Existing native pressed state is neutralized.
        session.sent_buttons = read_copy::<u32>(movie + 0x2228).unwrap_or(0) & 31;
        neutralize(bridge, &mut session);
    }
    if !keyboard_eligible(&session) {
        super::pc::set_pointer_owner(false);
        super::pc::set_ui_text_focus(false);
        let released = neutralize(bridge, &mut session);
        return Some(Frame {
            session,
            retiring: true,
            restore_after_advance: released,
            click_sequence: None,
            remaining_budget: 0,
        });
    }
    if session.neutral_pending {
        if neutralize(bridge, &mut session) {
            if session.pointer_outside {
                rebase_pointer(&mut session, pointer);
            } else {
                rebase(&mut session, pointer);
            }
        }
        return Some(Frame {
            session,
            retiring: false,
            restore_after_advance: false,
            click_sequence: None,
            remaining_budget: 0,
        });
    }
    let before_field = editable_focus(bridge, movie);
    if before_field != session.text_field {
        session.text_field = before_field;
        session.last_char_sequence = super::pc::latest_char_sequence();
    }
    super::pc::set_ui_text_focus(before_field.is_some());
    let Some(pointer) = pointer else {
        // Leaving the client releases mouse buttons, but committed Unicode and
        // text focus remain usable while this same window retains keyboard focus.
        let releases = session.sent_buttons.count_ones() as usize;
        session.pointer_outside = true;
        neutralize(bridge, &mut session);
        // The backend discards pointer history outside the client but retains
        // character order. There is no pending pointer action to wait behind.
        let maximum = u64::MAX;
        let sent = send_characters(
            bridge,
            &mut session,
            None,
            maximum,
            EVENT_LIMIT.saturating_sub(releases),
        );
        return Some(Frame {
            session,
            retiring: false,
            restore_after_advance: false,
            click_sequence: None,
            remaining_budget: EVENT_LIMIT.saturating_sub(releases + sent),
        });
    };
    if session.pointer_outside {
        if neutralize(bridge, &mut session) {
            rebase_pointer(&mut session, Some(pointer));
            session.pointer_outside = false;
        }
        // Preserve already committed text from outside the client. Reentry is
        // a pointer baseline, so no discarded button edge can precede it.
        return Some(Frame {
            session,
            retiring: false,
            restore_after_advance: false,
            click_sequence: None,
            remaining_budget: EVENT_LIMIT,
        });
    }
    let snapshots = super::pc::pointer_events(session.last_sequence);
    let lost = snapshots
        .first()
        .is_some_and(|event| event.sequence != session.last_sequence.saturating_add(1))
        || pointer.epoch != session.epoch
        || pointer.window != session.window;
    if lost {
        if neutralize(bridge, &mut session) {
            rebase(&mut session, Some(pointer));
        }
        return Some(Frame {
            session,
            retiring: false,
            restore_after_advance: false,
            click_sequence: None,
            remaining_budget: 0,
        });
    }
    let maximum = character_boundary(&session, &snapshots);
    // A character after pure motion but before the next button/wheel action
    // belongs to the already verified field. Queue it before that action,
    // retaining post-action characters until the new focus is verified.
    let chars = send_characters(bridge, &mut session, None, maximum, EVENT_LIMIT);
    let pending = super::pc::char_events(session.last_char_sequence);
    if session.text_field.is_some()
        && characters_pending_through(&pending, session.last_char_sequence, session.epoch, maximum)
    {
        // A paste or a full native queue can span several Advances. Keep the
        // later click pending until all of the old field's earlier characters
        // have been queued, rather than dropping them at the focus boundary.
        return Some(Frame {
            session,
            retiring: false,
            restore_after_advance: false,
            click_sequence: None,
            remaining_budget: EVENT_LIMIT - chars,
        });
    }
    let budget = available_events(movie, QUEUE_RESERVE).min(EVENT_LIMIT - chars);
    let plan = plan_pointer(&mut session, viewport?, &snapshots, budget);
    if plan.click.is_some() {
        type HitTest = unsafe extern "win64" fn(usize, f32, f32, u32, u32) -> bool;
        let hit: HitTest = unsafe { std::mem::transmute(bridge.base + HIT_TEST) };
        if let Some(event) = plan
            .events
            .iter()
            .find(|event| event.kind == 2 && event.button == 0)
        {
            let has_button = unsafe { hit(movie, event.x, event.y, 2, 0) };
            let log = {
                let mut routing = bridge
                    .routing
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let log = routing.click_logs < 64;
                routing.click_logs += usize::from(log);
                log
            };
            if log {
                tracing::info!(url=%key.url,x=event.x,y=event.y,has_button,sequence=?plan.click,"PC UI direct pointer press");
            }
        }
    }
    dispatch_mouse(bridge, movie, &plan.events);
    Some(Frame {
        session,
        retiring: false,
        restore_after_advance: false,
        click_sequence: plan.click,
        remaining_budget: EVENT_LIMIT.saturating_sub(chars + plan.events.len()),
    })
}

fn finish_frame(bridge: &Bridge, movie: usize, mut frame: Frame) {
    let Some((definition, value)) = observe(movie) else {
        super::pc::set_ui_text_focus(false);
        return;
    };
    if identity(movie, definition, &value).as_ref() != Some(&frame.session.identity) {
        super::pc::set_ui_text_focus(false);
        return;
    }
    if frame.retiring {
        if frame.restore_after_advance {
            set_mouse_count(bridge, movie, frame.session.original_mouse_count);
        } else {
            let mut routing = bridge
                .routing
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if routing.retired.len() < 16 {
                routing.retired.push(frame.session);
            }
        }
        return;
    }
    let field = if value.visible == Some(true) && value.focused && keyboard_eligible(&frame.session)
    {
        editable_focus(bridge, movie)
    } else {
        None
    };
    let changed = field != frame.session.text_field;
    frame.session.text_field = field;
    if changed {
        tracing::info!(url=%frame.session.identity.url,editable=field.is_some(),"PC UI editable focus changed");
        if field.is_none() || frame.click_sequence.is_none() {
            frame.session.last_char_sequence = super::pc::latest_char_sequence();
        }
    }
    super::pc::set_ui_text_focus(field.is_some());
    let maximum = frame.session.last_sequence;
    send_characters(
        bridge,
        &mut frame.session,
        if changed { frame.click_sequence } else { None },
        maximum,
        frame.remaining_budget,
    );
    let mut routing = bridge
        .routing
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    routing.owner = Some(frame.session);
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    fn viewport() -> Viewport {
        Viewport::decode(&[1920, 1080, 0, 0, 1920, 1080, 0, 0, 0, 0, 0, 0, 0]).unwrap()
    }
    fn key() -> Identity {
        Identity {
            movie: 0x10000,
            definition: 0x20000,
            root: 0x30000,
            url: "verified.swf".into(),
        }
    }
    fn session() -> Session {
        Session {
            identity: key(),
            original_mouse_count: 0,
            last_sequence: 10,
            epoch: 7,
            capture_epoch: 1,
            window: 4,
            physical_buttons: 0,
            sent_buttons: 0,
            neutral_pending: false,
            pointer_outside: false,
            wheel_y: 0,
            last_point: (960.0, 540.0),
            text_field: None,
            last_char_sequence: 0,
            observed_at: Instant::now(),
            thread: 1,
        }
    }
    fn sample(sequence: u64, buttons: u32) -> super::super::pc::PointerSnapshot {
        super::super::pc::PointerSnapshot {
            sequence,
            epoch: 7,
            window: 4,
            x: 0.5,
            y: 0.5,
            width: 1920,
            height: 1080,
            buttons,
            wheel_x: 0,
            wheel_y: 0,
        }
    }
    #[test]
    fn short_click_preserves_both_edges_before_one_advance() {
        let mut state = session();
        let plan = plan_pointer(&mut state, viewport(), &[sample(11, 1), sample(12, 0)], 32);
        assert_eq!(
            plan.events
                .iter()
                .map(|event| event.kind)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(state.sent_buttons, 0);
        assert_eq!(state.last_sequence, 12);
    }
    #[test]
    fn second_click_waits_for_first_scripts_and_focus() {
        let mut state = session();
        let plan = plan_pointer(
            &mut state,
            viewport(),
            &[sample(11, 1), sample(12, 0), sample(13, 1), sample(14, 0)],
            32,
        );
        assert_eq!(plan.events.len(), 2);
        assert_eq!(state.last_sequence, 12);
    }
    #[test]
    fn budget_never_discards_an_unprocessed_release() {
        let mut state = session();
        let first = plan_pointer(&mut state, viewport(), &[sample(11, 1), sample(12, 0)], 1);
        assert_eq!(first.events.len(), 1);
        assert_eq!(state.last_sequence, 11);
        assert_eq!(state.sent_buttons, 1);
        let second = plan_pointer(&mut state, viewport(), &[sample(12, 0)], 1);
        assert_eq!(second.events[0].kind, 3);
        assert_eq!(state.sent_buttons, 0);
    }
    #[test]
    fn client_to_viewport_removes_origin_once_and_never_clamps_release() {
        let view =
            Viewport::decode(&[3840, 2160, 320, 180, 3200, 1800, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(view.map(0.5, 0.5), Some(((1600.0, 900.0), true)));
        assert_eq!(view.map(0.0, 0.0), Some(((-320.0, -180.0), false)));
        assert!(view.map(f32::NAN, 0.5).is_none());
    }
    #[test]
    fn ambiguous_menus_block_pointer_activation_but_remain_known() {
        let now = Instant::now();
        let a = Candidate {
            identity: key(),
            seen: now,
            eligible: true,
            guarded: true,
            blocked: false,
            hint: 0,
        };
        let mut b = a.clone();
        b.identity.movie += 0x100;
        assert_eq!(choose_candidate([&a, &b].into_iter(), now), (None, true));
    }
    #[test]
    fn movement_backlog_is_coalesced_before_click_edges() {
        let mut state = session();
        let mut input: Vec<_> = (11..111)
            .map(|sequence| {
                let mut event = sample(sequence, 0);
                event.x = 0.6;
                event
            })
            .collect();
        let mut down = sample(111, 1);
        down.x = 0.6;
        let mut up = sample(112, 0);
        up.x = 0.6;
        input.extend([down, up]);
        let plan = plan_pointer(&mut state, viewport(), &input, 4);
        assert_eq!(
            plan.events
                .iter()
                .map(|event| event.kind)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(state.last_sequence, 112);
        assert_eq!(state.sent_buttons, 0);
    }
    #[test]
    fn motion_does_not_move_a_preclick_character_into_the_next_field() {
        let state = session();
        let movement = sample(11, 0);
        let press = sample(12, 1);
        let release = sample(13, 0);
        let boundary = character_boundary(&state, &[movement, press, release]);
        assert_eq!(boundary, 11);
        assert!(11 <= boundary); // A's committed character after motion is queued now.
        assert!(12 > boundary); // B's character after its press waits for new focus.
    }
    #[test]
    fn a_character_budget_cannot_move_the_click_ahead_of_the_remaining_text() {
        let events: Vec<_> = (1..=17)
            .map(|sequence| super::super::pc::CharSnapshot {
                sequence,
                epoch: 7,
                scalar: 'a' as u32,
                pointer_sequence: 11,
            })
            .collect();
        // Sixteen characters were queued into A. The seventeenth still precedes
        // the click on B at pointer sequence12, so that click must wait.
        assert!(characters_pending_through(&events, 16, 7, 11));
        assert!(!characters_pending_through(&events, 17, 7, 11));
        assert!(!characters_pending_through(&events, 16, 7, 10));
    }

    #[test]
    fn fractional_wheel_deltas_accumulate_to_a_notch() {
        let mut state = session();
        let mut first = sample(11, 0);
        first.wheel_y = 60;
        let mut second = sample(12, 0);
        second.wheel_y = 120;
        let plan = plan_pointer(&mut state, viewport(), &[first, second], 32);
        let wheels: Vec<_> = plan.events.iter().filter(|event| event.kind == 4).collect();
        assert_eq!(wheels.len(), 1);
        assert_eq!(wheels[0].scroll, 1.0);
        assert_eq!(state.wheel_y, 120);
    }
    #[test]
    fn unreviewed_visible_menu_blocks_activation_and_controller_fallback() {
        let now = Instant::now();
        let candidate = Candidate {
            identity: key(),
            seen: now,
            eligible: false,
            guarded: true,
            blocked: true,
            hint: 0,
        };
        assert_eq!(
            choose_candidate([&candidate].into_iter(), now),
            (None, true)
        );
    }
    #[test]
    fn old_epoch_cannot_emit_a_new_press() {
        let mut state = session();
        let mut event = sample(11, 1);
        event.epoch = 8;
        assert!(
            plan_pointer(&mut state, viewport(), &[event], 32)
                .events
                .is_empty()
        );
        assert_eq!(state.last_sequence, 10);
    }
}
