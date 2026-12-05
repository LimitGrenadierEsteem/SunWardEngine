//! Version-checked prompt bridge. CALL1be3fc7->2a52d80 establishes a scoped
//! semantic context only. Painting happens inside actual native AS3 execution:
//! CreateObject for simple artwork, or CALL ea8daf->ead860 after generic icon
//! initialization. No VM access occurs from the post-generator callback.
//!
//! No on-disk executable bytes are changed. Installation occurs before title
//! threads. A near-image relay is RW during construction and RX afterwards.

use super::bindings::PromptContext;
use super::native::{Native, Object};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
    VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};

const CALLSITE: usize = 0x01be_3fc7;
const GENERATE: usize = 0x02a5_2d80;
const INVOKE_CALLSITE: usize = 0x00ea_8daf;
const INVOKE: usize = 0x00ea_d860;
const ORIGINAL_INVOKE: [u8; 5] = [0xe8, 0xac, 0x4a, 0x00, 0x00];
const ORIGINAL_CALL: [u8; 5] = [0xe8, 0xb4, 0xed, 0xe6, 0x00];
const HANDLE_VTABLE: usize = 0x061a_c380;
const RESOURCE_VTABLE: usize = 0x061a_c360;
const WRAPPER_VTABLE: usize = 0x061b_1ce0;

type Generate =
    unsafe extern "win64" fn(usize, usize, usize, usize, u8, u8, u8, u8, u8, usize, usize);
type Invoke = unsafe extern "win64" fn(usize, usize, usize, usize, usize, usize) -> u32;
static STATE: OnceLock<State> = OnceLock::new();
struct State {
    base: usize,
    enabled: AtomicBool,
    paint: bool,
    callbacks: AtomicUsize,
    painted: AtomicUsize,
}
struct Hint {
    address: usize,
    token: String,
    icons: Vec<u32>,
    at: Instant,
}
thread_local! {
    static HINT:RefCell<Option<Hint>>=const{RefCell::new(None)};
    static IN_CALLBACK:Cell<bool>=const{Cell::new(false)};
    static CONTEXT: Cell<PromptContext> = const { Cell::new(PromptContext::Unknown) };
}

/// Clear on EVERY resolver entry, including failed or uncopiable tokens.
pub(super) fn clear_resolution() {
    HINT.with(|hint| {
        *hint.borrow_mut() = None;
    });
}
pub(super) fn remember_resolution(address: usize, resolution: &super::Resolution) {
    if resolution.kind != 5 || resolution.icons.len() > 6 {
        return;
    }
    HINT.with(|hint| {
        *hint.borrow_mut() = Some(Hint {
            address,
            token: resolution.token.clone(),
            icons: resolution.icons.clone(),
            at: Instant::now(),
        });
    });
}
fn take_resolution(address: usize) -> Option<String> {
    HINT.with(|cell| {
        let hint = cell.borrow_mut().take()?;
        if hint.address != address || hint.at.elapsed() > Duration::from_millis(500) {
            return None;
        }
        let count = super::read_copy::<i32>(address.checked_add(0x18)?)?;
        if count < 0 || count as usize != hint.icons.len() {
            return None;
        }
        let bytes = super::read_bytes(address, hint.icons.len() * 4)?;
        if !bytes
            .chunks_exact(4)
            .zip(&hint.icons)
            .all(|(raw, id)| u32::from_le_bytes(raw.try_into().unwrap()) == *id)
        {
            return None;
        }
        Some(hint.token)
    })
}
fn context_for_token(token: Option<&str>) -> PromptContext {
    // Observed live in the native frontend. Lower-case Jenkins hashes of
    // INPUT_FRONTEND_ACCEPT/CANCEL/Y exactly reproduce these three numbers.
    match token {
        Some("INPUTHC_0xc7b5340a" | "INPUTHC_0x156f7119" | "INPUTHC_0x7c0162c0") => {
            PromptContext::Menu
        }
        _ => PromptContext::Unknown,
    }
}
struct ContextGuard(PromptContext);
impl ContextGuard {
    fn enter(context: PromptContext) -> Self {
        Self(CONTEXT.with(|cell| cell.replace(context)))
    }
}
impl Drop for ContextGuard {
    fn drop(&mut self) {
        CONTEXT.with(|cell| cell.set(self.0));
    }
}

/// The caller validated the main image and must install before title threads.
pub(super) unsafe fn install(base: usize, size: usize, paint: bool) -> bool {
    if let Some(state) = STATE.get() {
        return state.base == base && state.enabled.load(Ordering::Acquire) && state.paint == paint;
    }
    if !super::inside(size, CALLSITE, ORIGINAL_CALL.len())
        || super::read_bytes(base.saturating_add(CALLSITE), 5).as_deref() != Some(&ORIGINAL_CALL)
        || !super::inside(size, INVOKE_CALLSITE, ORIGINAL_INVOKE.len())
        || super::read_bytes(base.saturating_add(INVOKE_CALLSITE), 5).as_deref()
            != Some(&ORIGINAL_INVOKE)
        || !super::native::validate(base, size)
        || !super::render::validate(base, size)
    {
        return false;
    }
    let signatures: &[(usize, &[u8])] = &[
        (
            GENERATE,
            &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81,
                0xec, 0xe8, 0, 0, 0, 0xc5, 0xf8, 0x29, 0xb4, 0x24, 0xd0, 0, 0, 0, 0x48, 0x8b, 0xbc,
                0x24,
            ],
        ),
        (
            0x0052_fcf0,
            &[
                0x48, 0x89, 0xc8, 0x48, 0x8d, 0x15, 0x86, 0xc6, 0xc7, 0x05, 0x48, 0x89, 0x10, 0x48,
                0xc7, 0x40, 0x08, 0, 0, 0, 0, 0xc3,
            ],
        ),
        (
            0x0124_a3d0,
            &[
                0x56, 0x48, 0x83, 0xec, 0x20, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x89, 0xc8, 0x4c, 0x8d,
                0x05, 0x7d, 0x1f, 0xf6, 0x04,
            ],
        ),
        (
            0x0124_a520,
            &[
                0x56, 0x48, 0x83, 0xec, 0x20, 0x89, 0xce, 0xb9, 0x40, 0, 0, 0, 0xe8, 0xff, 0xcb,
                0xd4, 0x03, 0x48, 0x85, 0xc0, 0x74, 0x23, 0xc5, 0xf9, 0xef, 0xc0, 0x48, 0x8d, 0x0d,
                0x9f, 0x77, 0xf6,
            ],
        ),
        (0x0045_9680, &[0x48, 0x89, 0x51, 0x30, 0xc3]),
        // Value interface -> Movie -> AS3 root, used by native SetMember caller.
        (
            0x0161_ba6f,
            &[
                0x48, 0x8b, 0x46, 0x20, 0x48, 0x8b, 0x56, 0x30, 0x48, 0x8b, 0x40, 0x08, 0x48, 0x8b,
                0x48, 0x18,
            ],
        ),
    ];
    if !signatures.iter().all(|(rva, bytes)| {
        super::inside(size, *rva, bytes.len())
            && super::read_bytes(base.saturating_add(*rva), bytes.len()).as_deref() == Some(*bytes)
    }) {
        return false;
    }
    let Some(relay) = (unsafe { make_relay(base, size, generate_hook as *const () as usize) })
    else {
        tracing::warn!("PC prompt generator skipped: no safe near-image relay");
        return false;
    };
    let Some(invoke_relay) = (unsafe { make_relay(base, size, invoke_hook as *const () as usize) })
    else {
        unsafe {
            VirtualFree(relay as *mut c_void, 0, MEM_RELEASE);
        }
        return false;
    };
    if STATE
        .set(State {
            base,
            enabled: AtomicBool::new(false),
            paint,
            callbacks: AtomicUsize::new(0),
            painted: AtomicUsize::new(0),
        })
        .is_err()
    {
        unsafe {
            VirtualFree(relay as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(invoke_relay as *mut c_void, 0, MEM_RELEASE);
        }
        return false;
    }
    let Some(displacement) = rel32(base + CALLSITE, relay) else {
        return false;
    };
    let mut replacement = ORIGINAL_CALL;
    replacement[1..].copy_from_slice(&displacement.to_le_bytes());
    // Keep the tiny relay mapped for the image lifetime even on failure after
    // attempting a write. A dormant hook always forwards to the original.
    if !unsafe { replace_call(base + CALLSITE, &ORIGINAL_CALL, &replacement) } {
        return false;
    }
    let Some(invoke_displacement) = rel32(base + INVOKE_CALLSITE, invoke_relay) else {
        return false;
    };
    let mut invoke_replacement = ORIGINAL_INVOKE;
    invoke_replacement[1..].copy_from_slice(&invoke_displacement.to_le_bytes());
    if !unsafe {
        replace_call(
            base + INVOKE_CALLSITE,
            &ORIGINAL_INVOKE,
            &invoke_replacement,
        )
    } {
        let rolled_back = unsafe { replace_call(base + CALLSITE, &replacement, &ORIGINAL_CALL) };
        if !rolled_back {
            tracing::error!(
                "PC prompt generation scope rollback failed; dormant forwarding hook retained"
            );
        }
        return false;
    }
    STATE.get().unwrap().enabled.store(true, Ordering::Release);
    tracing::info!(paint, "PC prompt post-generation bridge installed");
    true
}

fn rel32(call: usize, destination: usize) -> Option<i32> {
    let after = call.checked_add(5)?;
    let delta = (destination as i128) - (after as i128);
    i32::try_from(delta).ok()
}
unsafe fn make_relay(base: usize, size: usize, target: usize) -> Option<usize> {
    let first = base.checked_add(size)?.checked_add(0xffff)? & !0xffff;
    let mut allocated = std::ptr::null_mut();
    for step in 0..2048usize {
        let offset = step.checked_mul(0x10000)?;
        for candidate in [
            first.checked_add(offset),
            base.checked_sub(offset + 0x10000),
        ]
        .into_iter()
        .flatten()
        {
            if candidate < 0x10000 || rel32(base + CALLSITE, candidate).is_none() {
                continue;
            }
            let pointer = unsafe {
                VirtualAlloc(
                    candidate as *const c_void,
                    4096,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !pointer.is_null() {
                allocated = pointer;
                break;
            }
        }
        if !allocated.is_null() {
            break;
        }
    }
    if allocated.is_null() {
        return None;
    }
    let mut code = [0u8; 14];
    code[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    code[6..].copy_from_slice(&(target as u64).to_le_bytes());
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), allocated.cast::<u8>(), code.len());
    }
    let mut old = 0;
    let flushed = unsafe { FlushInstructionCache(GetCurrentProcess(), allocated, code.len()) } != 0;
    let protected = unsafe { VirtualProtect(allocated, 4096, PAGE_EXECUTE_READ, &mut old) } != 0;
    if !flushed || !protected {
        unsafe {
            VirtualFree(allocated, 0, MEM_RELEASE);
        }
        return None;
    }
    Some(allocated as usize)
}
unsafe fn replace_call(address: usize, expected: &[u8; 5], replacement: &[u8; 5]) -> bool {
    if super::read_bytes(address, 5).as_deref() != Some(expected) {
        return false;
    }
    let mut old = 0;
    if unsafe { VirtualProtect(address as *const c_void, 5, PAGE_READWRITE, &mut old) } == 0 {
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(replacement.as_ptr(), address as *mut u8, 5);
    }
    let flushed =
        unsafe { FlushInstructionCache(GetCurrentProcess(), address as *const c_void, 5) } != 0;
    let mut ignored = 0;
    let restored = unsafe { VirtualProtect(address as *const c_void, 5, old, &mut ignored) } != 0;
    if flushed && restored {
        return true;
    }
    // If the first restore succeeded, reopen the page before rolling bytes back.
    if restored
        && unsafe { VirtualProtect(address as *const c_void, 5, PAGE_READWRITE, &mut ignored) } == 0
    {
        tracing::error!(
            "PC prompt CALL rollback failed; dormant original-forwarding relay retained"
        );
        return false;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(expected.as_ptr(), address as *mut u8, 5);
    }
    let rollback_flush =
        unsafe { FlushInstructionCache(GetCurrentProcess(), address as *const c_void, 5) } != 0;
    let rollback_protect =
        unsafe { VirtualProtect(address as *const c_void, 5, old, &mut ignored) } != 0;
    if !rollback_flush || !rollback_protect {
        tracing::error!(
            rollback_flush,
            rollback_protect,
            "PC prompt CALL bytes rolled back with an OS restoration failure"
        );
    }
    false
}

struct CallbackGuard;
impl Drop for CallbackGuard {
    fn drop(&mut self) {
        IN_CALLBACK.with(|cell| cell.set(false));
    }
}

unsafe extern "win64" fn generate_hook(
    context: usize,
    descriptor: usize,
    owner: usize,
    instance: usize,
    flag5: u8,
    flag6: u8,
    flag7: u8,
    flag8: u8,
    flag9: u8,
    metrics: usize,
    output: usize,
) {
    let Some(state) = STATE.get() else {
        return;
    };
    let enabled = state.enabled.load(Ordering::Acquire);
    let token = if enabled {
        std::panic::catch_unwind(|| take_resolution(descriptor))
            .ok()
            .flatten()
    } else {
        None
    };
    let _context = ContextGuard::enter(context_for_token(token.as_deref()));
    let original: Generate = unsafe { std::mem::transmute(state.base + GENERATE) };
    unsafe {
        original(
            context, descriptor, owner, instance, flag5, flag6, flag7, flag8, flag9, metrics,
            output,
        );
    }
    if !enabled {
        return;
    }
    if IN_CALLBACK.with(|cell| cell.replace(true)) {
        return;
    }
    let _guard = CallbackGuard;
    let _ = std::panic::catch_unwind(|| {
        let Some(count) = super::read_copy::<i32>(output.saturating_add(0x60)) else {
            return;
        };
        if !(0..=6).contains(&count) {
            return;
        }
        let context = context_for_token(token.as_deref());
        let sequence = state.callbacks.fetch_add(1, Ordering::Relaxed);
        for index in 0..count as usize {
            let Some((native, object, movie)) = icon(state.base, output + index * 16) else {
                continue;
            };
            if sequence < 128 {
                tracing::info!(
                    thread = unsafe { GetCurrentThreadId() },
                    movie,
                    object = object.address,
                    index,
                    count,
                    token = token.as_deref().unwrap_or(""),
                    ?context,
                    paint = state.paint,
                    "PC prompt completed icon"
                );
            }
        }
    });
}

pub(super) fn creation_complete(root: usize, output: usize, class: &str) {
    let Some(state) = STATE.get() else {
        return;
    };
    if !state.enabled.load(Ordering::Acquire) || !state.paint {
        return;
    }
    let Some(id) = class.strip_prefix("platform_xbsx.input_icons.Main_Button_") else {
        return;
    };
    if id.is_empty() || id.len() > 3 || !id.bytes().all(|byte| byte.is_ascii_digit()) {
        return;
    }
    let Some(native) = Native::new(state.base, root) else {
        return;
    };
    let Some(object) =
        Object::from_live_value(output).and_then(|v| Object::from_borrowed_display(v.address))
    else {
        return;
    };
    paint_in_vm(state, native, object);
}

unsafe extern "win64" fn invoke_hook(
    root: usize,
    object: usize,
    output: usize,
    method: usize,
    arguments: usize,
    count: usize,
) -> u32 {
    let Some(state) = STATE.get() else {
        return 0;
    };
    let paint = state.enabled.load(Ordering::Acquire) && state.paint;
    let initialize = paint
        && std::panic::catch_unwind(|| {
            super::read_c_string(method, 64).is_some_and(|name| {
                matches!(
                    name.as_str(),
                    "initializePress"
                        | "initializePressWithGutter"
                        | "initializeHold"
                        | "initializeRotate"
                        | "initializeMash"
                )
            })
        })
        .unwrap_or(false);
    let original: Invoke = unsafe { std::mem::transmute(state.base + INVOKE) };
    let result = unsafe { original(root, object, output, method, arguments, count) };
    if initialize && result & 0xff != 0 {
        let _ = std::panic::catch_unwind(|| {
            let Some(native) = Native::new(state.base, root) else {
                return;
            };
            let Some(object) = super::render::prompt_container(state.base, object) else {
                return;
            };
            paint_in_vm(state, native, object);
        });
    }
    result
}

fn paint_in_vm(state: &State, native: Native, object: Object) {
    if IN_CALLBACK.with(|cell| cell.replace(true)) {
        return;
    }
    let _guard = CallbackGuard;
    let context = CONTEXT.with(Cell::get);
    let mouse_enabled = super::super::mouse_look_sensitivity() > 0.0;
    let changed = super::render::repaint(state.base, native, object, context, mouse_enabled);
    if changed > 0 {
        let total = state.painted.fetch_add(changed, Ordering::Relaxed);
        if total < 256 {
            tracing::info!(
                root = native.root,
                object = object.address,
                changed,
                ?context,
                "PC prompt artwork replaced in native VM callback"
            );
        }
    }
}

fn icon(base: usize, handle: usize) -> Option<(Native, Object, usize)> {
    if super::read_copy::<usize>(handle)? != base + HANDLE_VTABLE {
        return None;
    }
    let resource = super::read_copy::<usize>(handle.checked_add(8)?)?;
    if super::read_copy::<usize>(resource)? != base + RESOURCE_VTABLE {
        return None;
    }
    if super::read_copy::<u32>(resource.checked_add(8)?)? == 0 {
        return None;
    }
    let wrapper = super::read_copy::<usize>(resource.checked_add(0x30)?)?;
    if super::read_copy::<usize>(wrapper)? != base + WRAPPER_VTABLE {
        return None;
    }
    let value = wrapper.checked_add(0x10)?;
    let kind = super::read_copy::<u32>(value.checked_add(0x18)?)?;
    if kind & 0x8f != 10 || kind & 0x40 == 0 {
        return None;
    }
    let interface = super::read_copy::<usize>(value.checked_add(0x10)?)?;
    let movie = super::read_copy::<usize>(interface.checked_add(8)?)?;
    if super::read_copy::<usize>(movie)? != base + super::MOVIE_VTABLE {
        return None;
    }
    let root = super::read_copy::<usize>(movie.checked_add(0x18)?)?;
    if super::read_copy::<usize>(root.checked_add(0x10)?)? != movie {
        return None;
    }
    Some((
        Native::new(base, root)?,
        Object::from_live_value(value)?,
        movie,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_generation_context_restores_its_caller() {
        assert_eq!(CONTEXT.with(Cell::get), PromptContext::Unknown);
        {
            let _menu = ContextGuard::enter(PromptContext::Menu);
            assert_eq!(CONTEXT.with(Cell::get), PromptContext::Menu);
            {
                let _game = ContextGuard::enter(PromptContext::Gameplay);
                assert_eq!(CONTEXT.with(Cell::get), PromptContext::Gameplay);
            }
            assert_eq!(CONTEXT.with(Cell::get), PromptContext::Menu);
        }
        assert_eq!(CONTEXT.with(Cell::get), PromptContext::Unknown);
    }

    #[test]
    fn relay_displacement_preserves_signed_call_range() {
        assert_eq!(rel32(0x1000, 0x2000), Some(0xffb));
        assert_eq!(rel32(0x2000, 0x1000), Some(-0x1005));
        assert_eq!(
            rel32(0x1000, 0x1005usize + i32::MAX as usize),
            Some(i32::MAX)
        );
        assert_eq!(rel32(0x1000, 0x1006usize + i32::MAX as usize), None);
        assert_eq!(rel32(usize::MAX, 1), None);
    }
}
