//! Guarded PC prompt bridge with explicit off/probe/on modes.
//!
//! Install before guest threads start. Probe mode never paints or owns input.
//! The two exact vtable hooks preserve all arguments, output values, and original
//! calls. Optional painting runs after the validated native generator returns.
//!
//! Evidence from the installed Xbox v1.0.2.1 image:
//! - Resolver constructor 5b3a660 writes vtable62f3370 at object+10. Caller
//!   5b6ca69 passes all nine arguments below; implementation1d87150 uses only
//!   the first six, but the bridge forwards all nine unchanged.
//! - AS3MovieRoot constructor1724fc0 writes vtable663e450 at1725035 and the
//!   MovieImpl backpointer+10 at17253c2. Helper1725520 stores root atMovie+18.
//! - Root vslot170=14c4c60 constructs a class through14c4ec0, converting its
//!   48-byte external GFx arguments to internal32-byte AS3 values. The title's
//!   161bba0 forwards(outValue,className,args,count) through f3ddb0 vslot170.
//!
//! The last resolver on a thread is a diagnostic correlation only. Icon pooling
//! and deferred updates mean it must not authorize semantic glyph replacement.

#[path = "prompt_bindings.rs"]
mod bindings;
#[path = "prompt_hook.rs"]
mod hook;
#[path = "prompt_native.rs"]
mod native;
#[path = "prompt_render.rs"]
mod render;

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::mem::{MaybeUninit, size_of};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

const RESOLVER_VTABLE: usize = 0x062f_3370;
const RESOLVER: usize = 0x01d8_7150;
const ROOT_VTABLE: usize = 0x0663_e450;
const CREATE_SLOT: usize = 0x170;
const CREATE_OBJECT: usize = 0x014c_4c60;
const MOVIE_VTABLE: usize = 0x0663_6ac0;
const DEFINITION_VTABLE: usize = 0x0663_66f0;

type Resolve = unsafe extern "win64" fn(usize, usize, usize, usize, u32, u8, u8, u16, u8) -> i32;
type CreateObject = unsafe extern "win64" fn(usize, usize, usize, usize, u32);

static BRIDGE: OnceLock<Bridge> = OnceLock::new();

struct Bridge {
    base: usize,
    active: AtomicBool,
    trace: Mutex<Trace>,
}

#[derive(Default)]
struct Trace {
    serial: u64,
    resolutions: HashSet<Resolution>,
    threads: HashMap<u32, Hint>,
    creations: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Resolution {
    token: String,
    icons: Vec<u32>,
    kind: i32,
    animation: u32,
    combine: u8,
    device: u8,
    mapping: u16,
    resolve: u8,
    result: i32,
}

#[derive(Clone)]
struct Hint {
    serial: u64,
    at: Instant,
    resolution: Resolution,
    output_address: usize,
    prompt_key: usize,
}

#[derive(Debug)]
struct MovieIdentity {
    movie: usize,
    definition: usize,
    url: String,
}

/// Install the read-only prompt probe before starting any guest thread.
///
/// # Safety
///
/// The mapped main-image range must be valid and outlive all guest callbacks.
/// Installation and unloading must not race with title code. Unknown binary
/// signatures or unsupported modes leave original title behavior intact.
pub unsafe fn install(base: usize, size: usize) -> bool {
    if super::pc::profile() != super::pc::Profile::Pc {
        return false;
    }
    let paint = match std::env::var("SCARLETT_PC_PROMPTS")
        .unwrap_or_default()
        .as_str()
    {
        "" | "off" | "0" => return false,
        "probe" => false,
        "on" | "1" => true,
        _ => {
            tracing::warn!("PC prompt bridge skipped: unknown mode");
            return false;
        }
    };
    if base < 0x10000 || base.checked_add(size).is_none() {
        return false;
    }
    if let Some(bridge) = BRIDGE.get() {
        return bridge.base == base
            && bridge.active.load(Ordering::Acquire)
            && read_copy::<usize>(base + RESOLVER_VTABLE)
                == Some(resolve_hook as *const () as usize)
            && read_copy::<usize>(base + ROOT_VTABLE + CREATE_SLOT)
                == Some(create_hook as *const () as usize);
    }
    for (slot, original) in [
        (RESOLVER_VTABLE, RESOLVER),
        (ROOT_VTABLE + CREATE_SLOT, CREATE_OBJECT),
        (ROOT_VTABLE + 0x88, 0x0172_36a0),
        (DEFINITION_VTABLE + 0x60, 0x018f_7460),
    ] {
        if !inside(size, slot, 8)
            || read_copy::<usize>(base.saturating_add(slot)) != base.checked_add(original)
        {
            tracing::warn!(slot, "PC prompt probe skipped: vtable mismatch");
            return false;
        }
    }
    let signatures: &[(usize, &[u8])] = &[
        (
            RESOLVER,
            &[
                0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x48, 0x31, 0xc0, 0x83, 0x3d, 0x0a,
                0x0a, 0xdf, 0x08, 0x00, 0x0f, 0x85, 0x1d, 0x01, 0x00, 0x00, 0x48, 0x89, 0xd7, 0x48,
                0x89, 0xd1, 0x4c, 0x89,
            ],
        ),
        (
            CREATE_OBJECT,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0x98, 0x02, 0x00, 0x00, 0x8b, 0xac, 0x24, 0x00, 0x03, 0x00, 0x00, 0x4d, 0x89,
                0xc6, 0x48, 0x89, 0xd7,
            ],
        ),
        (0x0172_53c2, &[0x48, 0x89, 0x7e, 0x10]),
        (
            0x0172_5558,
            &[
                0x48, 0x8b, 0x86, 0x28, 0x53, 0x00, 0x00, 0x48, 0x89, 0x46, 0x18,
            ],
        ),
        (
            0x00f3_ddb0,
            &[
                0x48, 0x8b, 0x01, 0x48, 0x8b, 0x80, 0x70, 0x01, 0x00, 0x00, 0x48, 0xff, 0xe0,
            ],
        ),
        (
            0x018f_7460,
            &[
                0x48, 0x8b, 0x41, 0x60, 0x48, 0x8b, 0x40, 0x18, 0x48, 0x8b, 0x40, 0x40, 0x48, 0x8b,
                0x40, 0x48, 0x48, 0x83, 0xe0, 0xfc, 0x48, 0x83, 0xc0, 0x0c, 0xc3,
            ],
        ),
    ];
    for (rva, signature) in signatures {
        if !inside(size, *rva, signature.len())
            || read_bytes(base.saturating_add(*rva), signature.len()).as_deref() != Some(*signature)
        {
            tracing::warn!(rva, "PC prompt probe skipped: function mismatch");
            return false;
        }
    }

    if BRIDGE
        .set(Bridge {
            base,
            active: AtomicBool::new(false),
            trace: Mutex::new(Trace::default()),
        })
        .is_err()
    {
        return false;
    }
    let first = base + RESOLVER_VTABLE;
    let second = base + ROOT_VTABLE + CREATE_SLOT;
    // SAFETY: verified slots, known ABI, installation before all title threads.
    if !unsafe { replace_slot(first, base + RESOLVER, resolve_hook as *const () as usize) } {
        return false;
    }
    if !unsafe {
        replace_slot(
            second,
            base + CREATE_OBJECT,
            create_hook as *const () as usize,
        )
    } {
        let rolled_back =
            unsafe { replace_slot(first, resolve_hook as *const () as usize, base + RESOLVER) };
        if !rolled_back {
            // The dormant hook still calls only the original function. It
            // performs no probe or mutation when active is false.
            tracing::error!(
                "PC prompt probe inactive; resolver rollback failed, forwarding hook remains"
            );
        }
        return false;
    }
    BRIDGE.get().unwrap().active.store(true, Ordering::Release);
    let completed = unsafe { hook::install(base, size, paint) };
    if paint && !completed {
        tracing::warn!("PC prompt painting unavailable: post-generation validation failed");
        return false;
    }
    tracing::info!(paint, completed, "PC prompt bridge installed");
    true
}

/// Replace one verified pointer and restore its exact original page protection.
/// If restoring protection fails, the pointer itself is immediately rolled back.
unsafe fn replace_slot(address: usize, expected: usize, replacement: usize) -> bool {
    if read_copy::<usize>(address) != Some(expected) {
        return false;
    }
    let mut old = 0;
    if unsafe {
        VirtualProtect(
            address as *const c_void,
            size_of::<usize>(),
            PAGE_READWRITE,
            &mut old,
        )
    } == 0
    {
        return false;
    }
    unsafe { (address as *mut usize).write(replacement) };
    let mut ignored = 0;
    if unsafe {
        VirtualProtect(
            address as *const c_void,
            size_of::<usize>(),
            old,
            &mut ignored,
        )
    } == 0
    {
        // A failed restore leaves the previously writable region unchanged.
        unsafe { (address as *mut usize).write(expected) };
        let restored = unsafe {
            VirtualProtect(
                address as *const c_void,
                size_of::<usize>(),
                old,
                &mut ignored,
            )
        } != 0;
        if !restored {
            tracing::error!(
                address,
                "PC prompt slot rolled back, but page protection could not be restored"
            );
        }
        return false;
    }
    true
}

unsafe extern "win64" fn resolve_hook(
    context: usize,
    token: usize,
    length: usize,
    output: usize,
    animation: u32,
    combine: u8,
    device: u8,
    mapping: u16,
    resolve: u8,
) -> i32 {
    let Some(bridge) = BRIDGE.get() else { return 0 };
    let active = bridge.active.load(Ordering::Acquire);
    // Clear even failed/uncopiable resolver results before guest code runs.
    let _ = std::panic::catch_unwind(hook::clear_resolution);
    // The token may be a non-NUL-terminated stack substring; own its bounded
    // bytes while the caller's frame is live.
    let copied = if active {
        std::panic::catch_unwind(|| read_token(token, length))
            .ok()
            .flatten()
    } else {
        None
    };
    let original: Resolve = unsafe { std::mem::transmute(bridge.base + RESOLVER) };
    // Never hold a Rust mutex across guest execution.
    let result = unsafe {
        original(
            context, token, length, output, animation, combine, device, mapping, resolve,
        )
    };
    if let Some(token) = copied {
        let _ = std::panic::catch_unwind(|| {
            let Some(bytes) = read_copy::<[u8; 0x30]>(output) else {
                return;
            };
            let count = i32::from_le_bytes(bytes[0x18..0x1c].try_into().unwrap());
            if !(0..=6).contains(&count) {
                return;
            }
            let icons = bytes[..count as usize * 4]
                .chunks_exact(4)
                .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>();
            let kind = i32::from_le_bytes(bytes[0x1c..0x20].try_into().unwrap());
            let prompt_key = usize::from_le_bytes(bytes[0x20..0x28].try_into().unwrap());
            let resolution = Resolution {
                token,
                icons,
                kind,
                animation,
                combine,
                device,
                mapping,
                resolve,
                result,
            };
            hook::remember_resolution(output, &resolution);
            let thread = unsafe { GetCurrentThreadId() };
            let (serial, should_log) = {
                let mut trace = bridge.trace.lock().unwrap_or_else(|e| e.into_inner());
                trace.serial = trace.serial.wrapping_add(1);
                let serial = trace.serial;
                let should_log =
                    trace.resolutions.len() < 256 && trace.resolutions.insert(resolution.clone());
                if trace.threads.len() < 16 || trace.threads.contains_key(&thread) {
                    trace.threads.insert(
                        thread,
                        Hint {
                            serial,
                            at: Instant::now(),
                            resolution: resolution.clone(),
                            output_address: output,
                            prompt_key,
                        },
                    );
                }
                (serial, should_log)
            };
            if should_log {
                tracing::info!(
                    thread, serial,
                    context = format_args!("{context:#x}"),
                    output = format_args!("{output:#x}"),
                    prompt_key = format_args!("{prompt_key:#x}"),
                    token = %resolution.token,
                    icons = ?resolution.icons,
                    kind, animation, combine, device, mapping, resolve, result,
                    flags = ?&bytes[0x28..0x30],
                    "PC prompt semantic probe"
                );
            }
        });
    }
    result
}

unsafe extern "win64" fn create_hook(
    root: usize,
    output: usize,
    class_name: usize,
    arguments: usize,
    count: u32,
) {
    let Some(bridge) = BRIDGE.get() else { return };
    let copied = if bridge.active.load(Ordering::Acquire) {
        std::panic::catch_unwind(|| {
            let class = read_c_string(class_name, 160)?;
            is_prompt_class(&class).then_some(class)
        })
        .ok()
        .flatten()
    } else {
        None
    };
    let original: CreateObject = unsafe { std::mem::transmute(bridge.base + CREATE_OBJECT) };
    // Preserve original creation. Optional artwork runs only while inside this
    // actual title VM callback, after the created object's initialization.
    unsafe { original(root, output, class_name, arguments, count) };
    if let Some(class) = copied {
        let _ = std::panic::catch_unwind(|| hook::creation_complete(root, output, &class));
        let _ = std::panic::catch_unwind(|| {
            let thread = unsafe { GetCurrentThreadId() };
            let hint = {
                let mut trace = bridge.trace.lock().unwrap_or_else(|e| e.into_inner());
                if trace.creations >= 256 {
                    return;
                }
                trace.creations += 1;
                trace
                    .threads
                    .get(&thread)
                    .filter(|hint| hint.at.elapsed() < Duration::from_secs(2))
                    .cloned()
            };
            let identity = movie_identity(bridge, root);
            let output_type = read_copy::<u32>(output.saturating_add(0x18));
            let object = read_copy::<usize>(output.saturating_add(0x20));
            let hint_serial = hint.as_ref().map(|v| v.serial);
            let hint_age_ms = hint.as_ref().map(|v| v.at.elapsed().as_millis() as u64);
            let hint_token = hint.as_ref().map(|v| v.resolution.token.as_str());
            let hint_icons = hint.as_ref().map(|v| &v.resolution.icons);
            let hint_output = hint.as_ref().map(|v| v.output_address);
            let hint_key = hint.as_ref().map(|v| v.prompt_key);
            tracing::info!(
                thread,
                root = format_args!("{root:#x}"),
                movie = ?identity.as_ref().map(|v| format!("{:#x}", v.movie)),
                definition = ?identity.as_ref().map(|v| format!("{:#x}", v.definition)),
                url = ?identity.as_ref().map(|v| v.url.as_str()),
                class = %class, count,
                output = format_args!("{output:#x}"),
                output_type, object,
                hint_serial, hint_age_ms, hint_token, hint_icons = ?hint_icons, hint_output, hint_key,
                "PC prompt class probe; recent semantic hint is not a verified association"
            );
        });
    }
}

fn is_prompt_class(name: &str) -> bool {
    name.strip_prefix("platform_xbsx.input_icons.Main_Button_")
        .is_some_and(|suffix| !suffix.is_empty() && suffix.bytes().all(|v| v.is_ascii_digit()))
        || matches!(
            name,
            "rockstar.input_icons.InputIconV2"
                | "rockstar.input_icons.InputIconHint"
                | "rockstar.input_icons.InputIconTarget"
        )
}

fn movie_identity(bridge: &Bridge, root: usize) -> Option<MovieIdentity> {
    if read_copy::<usize>(root)? != bridge.base + ROOT_VTABLE {
        return None;
    }
    let movie = read_copy::<usize>(root.checked_add(0x10)?)?;
    if read_copy::<usize>(movie)? != bridge.base + MOVIE_VTABLE
        || read_copy::<usize>(movie.checked_add(0x18)?)? != root
    {
        return None;
    }
    let definition = read_copy::<usize>(movie.checked_add(0x50)?)?;
    if read_copy::<usize>(definition)? != bridge.base + DEFINITION_VTABLE {
        return None;
    }
    let a = read_copy::<usize>(definition.checked_add(0x60)?)?;
    let b = read_copy::<usize>(a.checked_add(0x18)?)?;
    let c = read_copy::<usize>(b.checked_add(0x40)?)?;
    let tagged = read_copy::<usize>(c.checked_add(0x48)?)? & !3;
    Some(MovieIdentity {
        movie,
        definition,
        url: read_c_string(tagged.checked_add(12)?, 512)?,
    })
}

fn read_token(address: usize, length: usize) -> Option<String> {
    if length == 0 || length > 128 {
        return None;
    }
    let bytes = read_bytes(address, length)?;
    let end = bytes.iter().position(|v| *v == 0).unwrap_or(bytes.len());
    let value = String::from_utf8(bytes[..end].to_vec()).ok()?;
    if value.bytes().any(|v| v < 0x20)
        || !(value.starts_with("INPUT") || value.starts_with("ACTION"))
    {
        return None;
    }
    Some(value)
}

fn read_c_string(address: usize, limit: usize) -> Option<String> {
    if address < 0x10000 {
        return None;
    }
    let mut bytes = Vec::new();
    for offset in (0..limit).step_by(32) {
        let length = (limit - offset).min(32);
        let block = read_bytes(address.checked_add(offset)?, length)?;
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

fn inside(size: usize, offset: usize, length: usize) -> bool {
    offset.checked_add(length).is_some_and(|end| end <= size)
}

fn read_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
    if address < 0x10000 || address.checked_add(length).is_none() {
        return None;
    }
    let mut bytes = vec![0; length];
    let mut read = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            length,
            &mut read,
        )
    };
    (ok != 0 && read == length).then_some(bytes)
}

fn read_copy<T: Copy>(address: usize) -> Option<T> {
    if address < 0x10000 || address.checked_add(size_of::<T>()).is_none() {
        return None;
    }
    let mut value = MaybeUninit::<T>::uninit();
    let mut read = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            value.as_mut_ptr().cast(),
            size_of::<T>(),
            &mut read,
        )
    };
    if ok != 0 && read == size_of::<T>() {
        Some(unsafe { value.assume_init() })
    } else {
        None
    }
}
